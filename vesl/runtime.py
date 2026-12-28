"""Frozen Qwen3.5-9B backbone with a switchable verifier. One device per process."""

import random
from pathlib import Path

import numpy as np
import torch

from . import lora
from .benchmarks import frame_ids
from .utils import require


def load_backbone(model_path, device, seed, checkpoint=None):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        attn_implementation="sdpa",
    ).eval()
    lora.install(model)
    if checkpoint is not None:
        contents = torch.load(checkpoint, map_location="cpu", weights_only=True)
        lora.load(model, contents["weights"])
    tokens = [processor.tokenizer.encode(s, add_special_tokens=False) for s in "ABCDEU"]
    require(
        all(len(t) == 1 for t in tokens) and len({t[0] for t in tokens}) == len(tokens),
        "Expected distinct single-token choices and U",
    )
    ids = torch.tensor([t[0] for t in tokens], device=device)
    return model, processor, ids[[0, 1, 5]], ids[:5]


def decode(row, spec=None):
    """Training uses source metadata; target tasks keep their original sampling clocks."""
    from decord import VideoReader, cpu

    path = Path(row["video"])
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=1, fault_tol=0)
    total, fps = len(reader), float(reader.get_avg_fps())
    if spec is not None:
        require(
            total == spec["total_frames"] and abs(fps - spec["fps"]) < 1e-6, "Source media changed"
        )
    task = row.get("task")
    if task is None:
        require(total >= 32, "Source views need 32 distinct frames")
        indices = row.get("frame_ids", [int((i + 0.5) * total / 32) for i in range(32)])
        require(len(indices) == 32 and indices == sorted(set(indices)), "Invalid source view")
    else:
        indices = frame_ids(total, task)
    require(0 <= indices[0] and indices[-1] < total, "Frame outside video")
    times = np.asarray(reader.get_frame_timestamp(indices), dtype=np.float64)
    require(np.isfinite(times).all() and np.all(np.diff(times[:, 0]) >= 0), "Invalid timestamps")
    frames = reader.get_batch(indices).asnumpy()
    if spec is not None:
        duration = spec["duration"]
    elif task in {"MH-C", "MH-P"}:
        duration = float(reader.get_frame_timestamp([total - 1])[0][1])
    else:
        duration = float(times[-1, 1])
    metadata = dict(
        total_num_frames=total,
        fps=fps,
        duration=duration,
        width=frames.shape[2],
        height=frames.shape[1],
        frames_indices=indices,
        video_backend="decord-selective",
    )
    return frames, metadata, indices


def inputs(processor, frames, metadata, prompt, device):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": frames},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={
            "do_sample_frames": False,
            "video_metadata": [{**metadata, "frames_indices": list(metadata["frames_indices"])}],
        },
    ).to(device)


@torch.no_grad()
def context(model, processor, row, spec, prompt, device):
    frames, metadata, indices = decode(row, spec)
    value = inputs(processor, frames, metadata, prompt, device)
    raw = torch.cat(
        model.model.get_video_features(
            value["pixel_values_videos"], value["video_grid_thw"], return_dict=True
        ).pooler_output
    )
    return {
        "frames": frames,
        "metadata": metadata,
        "frame_ids": indices,
        "reference": value,
        "raw": raw,
        "first": prepare(model, value, raw),
    }


@torch.no_grad()
def add_prompt(model, processor, value, prompt, device):
    current = inputs(processor, value["frames"], value["metadata"], prompt, device)
    torch.testing.assert_close(
        current["pixel_values_videos"], value["reference"]["pixel_values_videos"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        current["video_grid_thw"], value["reference"]["video_grid_thw"], rtol=0, atol=0
    )
    return prepare(model, current, value["raw"])


@torch.no_grad()
def prepare(model, value, raw):
    mask = value["input_ids"] == model.config.video_token_id
    require(int(mask.sum()) == len(raw), "Visual-token count changed across prompts")
    embeddings = model.get_input_embeddings()(value["input_ids"])
    embeddings = embeddings.masked_scatter(mask.unsqueeze(-1), raw.to(embeddings.dtype))
    positions, _ = model.model.get_rope_index(
        value["input_ids"],
        value["mm_token_type_ids"],
        video_grid_thw=value["video_grid_thw"],
        attention_mask=value["attention_mask"],
    )
    return {
        "embeddings": embeddings,
        "positions": positions,
        "attention_mask": value["attention_mask"],
        "tokens": int(value["input_ids"].shape[-1]),
        "visual_tokens": int(mask.sum()),
    }


def hidden_logits(model, prepared):
    hidden = model.model.language_model(
        inputs_embeds=prepared["embeddings"],
        position_ids=prepared["positions"],
        attention_mask=prepared["attention_mask"],
        use_cache=False,
    ).last_hidden_state[:, -1:]
    return hidden[0, -1].float(), model.lm_head(hidden)[0, -1].float()


def logits(model, prepared):
    return hidden_logits(model, prepared)[1]


@torch.inference_mode()
def describe_image(model, processor, image, prompt, prefix, budget):
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }
    ]
    device = model.get_input_embeddings().weight.device
    values = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    require("pixel_values" in values and "pixel_values_videos" not in values, "Expected an image")
    eos = model.generation_config.eos_token_id
    stop = [eos] if isinstance(eos, int) else list(eos)
    stop = sorted(set(stop + [processor.tokenizer.eos_token_id]))
    with lora.enabled(model, False):
        output = model.generate(
            **values,
            do_sample=False,
            use_cache=True,
            max_new_tokens=budget,
            eos_token_id=stop,
            prefix_allowed_tokens_fn=prefix(processor.tokenizer),
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    tokens = output[0, values["input_ids"].shape[1] :].tolist()
    text = processor.tokenizer.decode(tokens, skip_special_tokens=True)
    return text, len(tokens) == budget and tokens[-1] not in stop
