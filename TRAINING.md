# Rebuilding the verifier and calibration artifacts

The source training entry points operate on **prepared source manifests**,
not the benchmark inputs in the evaluation guide. The original source split,
stable IDs, temporal annotations, router examples, videos and pretrained
weights must be supplied separately. This repository does not recreate
a private split from raw public downloads.

## Source input contract

All indices are zero-based. Keep video paths in each manifest consistent
with the keys of its media index. Resolve relative source paths from the
working directory. Each media index is a JSON object mapping video path
to an object with `total_frames` (integer), `fps` and `duration` in seconds.

| File | Format and required fields |
|---|---|
| `qa.json` | Array with `uid`, `role`, `video`, `question`, `choices`, `answer_index`, `isolation_component` and `evidence_seconds` (list of start/end pairs). The eligible roles are `expert_train` and `reader_train`. Preserve the `nextqa:` namespace for NExT-GQA. |
| `qa_media.json` | Media index for the QA pool. |
| `episodes_train.jsonl` | Source episodes with `uid`, `video`, `dataset`, `structure`, `context`, two `assignments`, `gold` (0 or 1) and `isolation_group`. Eligible structures: `binary_claim` and `complementary_pair`. |
| `train_media.json` | Media index for all training videos, including donor videos. |
| `utility_inputs.jsonl` | Source questions with `uid`, `video`, `question`, `choices`, `split`. Use the 1,795 `train` examples for the readout. |
| `utility_labels.json` | Object keyed by training UID. Each value has `source_state`: 0 = native first, 1 = runner-up, 2 = neither candidate supported. |
| `utility_media.json` | Media index for the readout split. |
| `routing.json` | Object with `rows`: 64 source examples, each with `regime` (`action` or `temporal`) and either a precomputed four-value `profile` or a `video` path and `caption`. |

Keep source video groups disjoint from evaluation videos. IDs are part of
the protocol: the hash of an ID affects stable source selection and the
first display order.

## 1. Pairwise warm start

```bash
# SRC holds the source manifests. MODEL and DEVICE are as in the evaluation guide.
: "${SRC:?Set SRC}" "${MODEL:?Set MODEL}" "${DEVICE:?Set DEVICE}"

python -m vesl.train warmup --model "$MODEL" --device "$DEVICE" \
  --rows "$SRC/qa.json" --media "$SRC/qa_media.json" --out runs/weights
```

The warm start uses 2,048 source instances. It pairs the correct answer
with the highest-scoring incorrect alternative and writes `warmup.pt`
and a UID-keyed `native.json`. Native logits come from the unadapted
backbone. The seed is 260910 and the learning rate is 1e-5.

## 2. Construct the source views and learn A/B/U support

```bash
python -m vesl.views --qa "$SRC/qa.json" --media "$SRC/qa_media.json" \
  --episodes "$SRC/episodes_train.jsonl" --native runs/weights/native.json \
  --out runs/train.jsonl
python -m vesl.train verifier --model "$MODEL" --device "$DEVICE" \
  --rows runs/train.jsonl --media "$SRC/train_media.json" \
  --init runs/weights/warmup.pt --out runs/weights
```

The 6,144 views consist of 2,048 direct QA views, 2,048 structured
episodes (683 HowToChange, 683 NExT-GQA, 682 STAR), 1,024 evidence-deleted
QA views and 1,024 video-mismatched episodes. The latter two sets receive
U supervision. Direct QA also receives U when the gold answer is absent
from the native top two. The original run had 3,966 A/B and 2,178 U views.
The measured local record is **not** a training input.

Both stages freeze the original model and vision encoder. LoRA targets
q/k/v/o in eight full-attention blocks (rank 16, alpha 32; 3,932,160
trainable parameters). AdamW uses weight decay 0.01, gradient clipping
at 1 and four examples per update. There are 512 warm-start and 1,536
three-state updates. The latter use seed 261008, a constant learning
rate of 5e-6 and both display orders. The loss combines mean state
classification, vocabulary and margin terms with an order-aligned
symmetric KL penalty. The first distribution is detached for the KL
term. See [train.py](vesl/train.py) for the exact weights.

## 3. Fit the source readout and attention offsets

```bash
python -m vesl.calibrate utility --model "$MODEL" --device "$DEVICE" \
  --verifier runs/weights/verifier.pt --rows "$SRC/utility_inputs.jsonl" \
  --labels "$SRC/utility_labels.json" --media "$SRC/utility_media.json" \
  --out runs/weights/baseline_utility.json

python -m vesl.calibrate bank --model "$MODEL" --device "$DEVICE" \
  --verifier runs/weights/verifier.pt --rows runs/train.jsonl \
  --media "$SRC/train_media.json" --routing "$SRC/routing.json" \
  --out runs/weights/activation_bank.json
```

The three-class readout fits L2-normalized hidden states from both orders.
The minimum runner-up probability across orders is compared with the fixed
threshold 0.47 in the reference pass. The bank uses 128 NExT-GQA examples
with normal and evidence-deleted frame plans. Each regime selects 32
heads; the offset scale at verification is 8. The readout is not used in
the final challenger comparisons.

Set `WEIGHTS` to `runs/weights` for [evaluation](README.md#evaluate).
Use the last update; do not pick a checkpoint on evaluation accuracy.
