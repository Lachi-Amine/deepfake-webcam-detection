# Deepfake Detection — Train-Ready Consolidated Project

This private project consolidates the strongest compatible parts of every
branch from `AAAQB/deepfake_detection`. It is ready for preprocessing and
training but contains no trained model.

Classes:

1. `real`
2. `filter`
3. `deepfake`

## What was fixed

- One model definition is used for training, evaluation, inference, and export.
- Checkpoints contain architecture metadata and load with `strict=True`.
- Splits are made by source image/video, preventing adjacent frames from leaking
  across train, validation, and test sets.
- Evaluation uses only the persisted held-out test split.
- Temporal training uses real video sequences.
- Preprocessing, training, evaluation, image inference, Grad-CAM, and robustness
  checks are exposed through one CLI.
- Tests and GitHub Actions CI are included.
- OpenCV provides a stable face detector without global process state.

See [BRANCH_REVIEW.md](BRANCH_REVIEW.md) for branch-by-branch findings.

## Setup

Python 3.10–3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

For a CUDA build, install the matching PyTorch wheels first using the official
PyTorch installation command, then install this project.

## Dataset layout

```text
data_raw/
├── image/
│   ├── real/
│   ├── filter/
│   └── deepfake/
└── video/
    ├── real/
    ├── filter/
    └── deepfake/
```

The original project’s full dataset reference is retained in
`dataset_info.md`. A small branch-provided corpus is included under
`sample_data/`.

To use it:

```bash
cp -R sample_data data_raw
```

## Prepare the data

```bash
deepfake-detect --config configs/default.yaml preprocess
deepfake-detect --config configs/default.yaml split
```

Preprocessing writes face crops and manifests under `data_processed/`. The
split manifest is deterministic and reusable.

## Train

Frame model:

```bash
deepfake-detect --config configs/default.yaml train-frame
```

Temporal CNN-LSTM model:

```bash
deepfake-detect --config configs/default.yaml train-temporal
```

The default model is pretrained EfficientNet-B4. Change
`model.pretrained: false` to avoid downloading ImageNet weights.

## Evaluate a checkpoint

```bash
deepfake-detect --config configs/default.yaml evaluate \
  checkpoints/frame_efficientnet_b4/best.pt
```

## Image inference

```bash
deepfake-detect --config configs/default.yaml predict-image \
  checkpoints/frame_efficientnet_b4/best.pt input.jpg \
  --output outputs/prediction.jpg
```

## Grad-CAM and robustness

```bash
deepfake-detect --config configs/default.yaml gradcam \
  checkpoints/frame_efficientnet_b4/best.pt input.jpg

deepfake-detect --config configs/default.yaml robustness \
  checkpoints/frame_efficientnet_b4/best.pt
```

## Verification

```bash
ruff check .
pytest -q
python -m deepfake_detection.cli --help
```

No model training is performed by the test suite.

