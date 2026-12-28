# VESL

**When is visual evidence strong enough to change a verdict?** VESL compares a
reference answer with each alternative, using both the video and a local
spatiotemporal observation. A revision requires one alternative to win in
both presentation orders.

This is the **Qwen3.5-9B primary configuration** (Agreement / Full). It
contains the training, source calibration, observation, inference and
evaluation code. It does not contain videos, benchmark labels, checkpoints,
model outputs, or development variants.

## Pipeline

1. **Learn evidence sufficiency.** A verifier trained on source videos
   predicts support for candidate A, support for B, or insufficient
   evidence (U). At inference, the top two native answers are compared in
   both orders. A source-fitted readout can also recover the runner-up.
   This produces the reference answer `a0`. Source-derived attention
   offsets are active in both verification passes, not in native decoding.
2. **Measure a local observation.** A question-guided planner identifies
   up to two regions. Tracking uses consecutive frames around the middle
   global sample (up to two seconds on each side, capped at 129 frames).
   Background motion correction, trajectory geometry, timestamps and
   question-blind crop descriptions form the record `e`.
3. **Verify a proposed change.** Each challenger is compared with `a0`
   in both orders using the original global video and `e`. A tie, a
   missing record, no winner or multiple winners leaves `a0` unchanged.
   U is a verifier state; it is distinct from a benchmark answer such as
   "neither action happened".

See [inference](vesl/infer.py), [observation](vesl/evidence.py),
[decision rules](vesl/decision.py), and [source training](TRAINING.md).

## Installation

The reference environment used Linux, Python 3.10, PyTorch 2.5.1 with
CUDA 12.1 and Transformers 5.12.1. Use a fresh environment. Install compatible CUDA builds
of the pinned PyTorch and torchvision versions in that environment.
The model loader is local-only. Use a compatible GPU with bfloat16 support
for inference and training.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
# Install the matching CUDA builds of torch and torchvision first.
python -m pip install -e .
python -m unittest discover -s tests -v
```

The standalone protocol tests and scorer work without loading PyTorch:

```bash
python -m unittest discover -s tests -p test_protocol.py -v
```

## Inputs

Point `MODEL` at a local Qwen3.5-9B Transformers snapshot, including the
processor and tokenizer. Point `WEIGHTS` at a separate directory with the
three compatible artifacts below. The optional checksum command checks
the original artifacts **only**; it is not a test of retrained weights.

```text
WEIGHTS/
  verifier.pt                # trained LoRA parameters
  baseline_utility.json      # top-two utility readout
  activation_bank.json       # source routing profiles and head offsets
DATA/
  VidHal/vidhal/
    annotations.json
    options.json
    videos/
  VideoHallucer/videohallucer_datasets/
    <category>/<category>.json
    <category>/videos/
  MHBench/
    classification.json
    discrimination.json
    videos/
```

The five VideoHallucer categories are `object_relation`, `temporal`,
`semantic_detail`, `external_factual` and `external_nonfactual`. Keep
the original option order, filenames and annotation order. Source training
requires additional prepared manifests, described in [TRAINING.md](TRAINING.md).

## Evaluate

Use fresh output paths. Preparing the benchmark separates answer keys from
model inputs. The inference command accepts only questions, choices,
relative video paths, task names and identifiers. It cannot take a gold
file. The batch below uses one device; set it to an available device.

```bash
# Set these variables in your own environment before running.
: "${MODEL:?Set MODEL}" "${WEIGHTS:?Set WEIGHTS}" "${DATA:?Set DATA}" "${DEVICE:?Set DEVICE}"

# Optional, for the original release artifacts only:
python -m vesl.check_weights --weights "$WEIGHTS"

python -m vesl.benchmarks --data "$DATA" --out runs/bench
python -m vesl.infer --model "$MODEL" --weights "$WEIGHTS" \
  --data "$DATA" --inputs runs/bench/inputs.jsonl \
  --device "$DEVICE" --out runs/predictions.jsonl
python -m vesl.score --predictions runs/predictions.jsonl \
  --gold runs/bench/gold.json --replay --out runs/metrics.json
```

`predictions.jsonl` contains the global frame indices, native logits,
the two top-two readings and utility probabilities, `a0`, record `e`,
all challenger comparisons, and the final zero-based option index.
`--replay` reconstructs both decisions from stored scores and rejects
inconsistent predictions. The scorer requires complete UID coverage and
outputs proportions in [0, 1]. No replacement answers are generated for
missing rows.

## Reference evaluation

These are frozen primary-run percentages, not expected values hard-coded
into the scorer. The global sampling plan is task-specific. The four tasks
contain 6,552 questions; the observation is usable on 4,053, with 5,514
challenger comparisons and 155 changes relative to `a0`.

| Decision | VidHal | VideoHallucer | MH-C | MH-P | MH-C macro-F1 |
|:--|--:|--:|--:|--:|--:|
| Native | 84.30 | 59.10 | 62.83 | 56.25 | 57.96 |
| Reference `a0` | 86.60 | 64.29 | 67.25 | 58.25 | 61.82 |
| VESL (Full) | 87.40 | 63.68 | 70.33 | 60.08 | 67.14 |

VidHal uses 1,000 caption choices. VideoHallucer requires both questions
of a pair to be correct and averages the five category accuracies over
976 pairs. MH-C reports 1,200 classifications; MH-P requires both answers
to be correct on each of 1,200 pairs.

This portable entry point computes observations from the videos rather
than depending on a particular machine's tracking cache. Network weights,
video decodes and numerical precision matter for reproducing individual
decisions. Third-party software is installed from the pinned requirements.
Model and dataset files must be obtained under their respective terms.
