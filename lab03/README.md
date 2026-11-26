# Lab 3: Multi-class CXR classification

Four-class chest X-ray classification (normal, bacterial pneumonia, viral pneumonia, COVID-19),
evaluated with macro-F1. Only 46 of the 4,707 labelled images are COVID-19, so every comparison uses
5-fold out-of-fold (OOF) predictions on the pooled, de-duplicated training and validation images
instead of the official validation split (7 COVID-19 images).

## Results

OOF macro-F1 on 4,707 images (5 folds, shared by every model). 3-class F1 is the macro-F1 over
normal, bacteria and virus, which is less noisy than the 46-image COVID-19 class.

| Model | Pretraining | Input | macro-F1 | 3-class F1 |
| --- | --- | ---: | ---: | ---: |
| ResNet18 (reference recipe) | ImageNet-1k | 256 | 0.8208 | 0.8126 |
| ResNet18, best recipe change (512 px) | ImageNet-1k | 512 | 0.8326 | 0.8138 |
| DINOv2 ViT-B/14, frozen + logistic regression | natural images (LVD-142M) | 518 | 0.8454 | 0.8179 |
| RAD-DINO ViT-B/14, frozen + logistic regression | chest X-rays (882k) | 518 | 0.8578 | 0.8474 |
| RAD-DINO ViT-B/14, fine-tuned | chest X-rays (882k) | 224 | 0.8587 | 0.8563 |
| RAD-DINO ViT-B/14, fine-tuned | chest X-rays (882k) | 518 | 0.8645 | 0.8548 |
| Final system: greedy ensemble + prior-matched assignment (members chosen without the scored fold) | | | 0.8775 | 0.8627 |

- Seventeen single-factor changes of the ResNet18 preprocessing, augmentation and loss (aspect-ratio handling,
  histogram equalization, CLAHE, resolution, augmentation strength, class weights, label smoothing, focal loss,
  balanced sampling) all stay within run-to-run noise (6 seeds, SD 0.0045 macro-F1 and 0.0022 3-class F1).
  Two changes fall outside it, both drops: a short training budget (6 epochs, or backbone LR 1e-4: 3-class F1
  −0.013 and −0.014, z ≈ −3) and training from scratch (macro-F1 −0.068).
- Chest-X-ray pretraining is the largest effect: with the same ViT-B/14 (86.3M parameters) and the same
  starting point, RAD-DINO beats natural-image DINOv2 by +0.029 3-class F1 [0.019, 0.040] as a frozen
  feature extractor.
- The final ensemble (RAD-DINO fine-tuned at 518 and 224 px, frozen DINOv2 + logistic regression) is +0.013
  macro-F1 above the best single model, but the 95% CI [−0.005, +0.032] includes 0; its 3-class F1 gain is
  +0.011 [+0.004, +0.018]. An unselected average of all six candidates with the same post-processing also
  scores 0.8775, so the gain comes from model diversity rather than member selection.
- Queued runs not listed here (DINOv2 fine-tuning, ResNet50, DenseNet121, ConvNeXt-S, 24 epochs, backbone LR 5e-4)
  could not be retrieved before the report deadline because the shared workstation became unreachable.
- The leaderboard was closed when the final system was built. The only scored submission is the
  Phase-1 pilot (late submission, macro-F1 0.79376).

## Setup

Python 3.11, PyTorch 2.x. `--device auto` picks CUDA, then Apple MPS, then CPU.

```bash
pip install -r requirements.txt
```

The course data is not included. Extract the competition archive into `../_env/data/`
(or pass `--data-root`): `train_images/`, `val_images/`, `test_images/`, `train_data.csv`, `val_data.csv`.
RAD-DINO weights (Microsoft, MIT licence): download `backbone_compatible.safetensors` from
`microsoft/rad-dino` on Hugging Face and pass `--raddino-weights`; timm loads it into
`vit_base_patch14_dinov2`.

```bash
python prepare_data.py          # removes the 19 training images that are exact copies of val/test images
```

## Workflow

```bash
# One 5-fold run (images decoded once, kept on the GPU, augmented there)
python cv_train.py --run-name abl-base --model resnet18.a1_in1k --image-size 256 --epochs 12 \
  --lr 2e-4 --ema 0.995 --label-smoothing 0.1 --class-weight-power 0.5 --folds-file splits/folds_k5_seed0.csv
# Every experiment with its exact arguments
python queue/make_queues.py && cat queue/experiments_gpu.tsv
# Frozen ViT features + logistic regression (C chosen by inner CV)
python raddino_probe.py extract --backbone raddino --size 518
python raddino_probe.py probe --backbone raddino --size 518 --nested --folds-from results/cv/abl-base --run-name raddino518-frozen-lr
# Tables and figures
python analyze_results.py && python report_tables.py && python shortcut_checks.py
python error_analysis.py --runs results/cv/abl-base results/cv/vit-raddino-518 --names ResNet18 RAD-DINO
python explain.py --runs results/cv/abl-base results/cv/vit-raddino-518 --names ResNet18 RAD-DINO --auto-from results/cv/vit-raddino-518
```

| File | Purpose |
| --- | --- |
| `cv_train.py` | 5-fold training: GPU augmentation, class-weighted CE + label smoothing, EMA, flip TTA, layer-wise LR decay, gradient accumulation, `--resume` from finished folds |
| `cache_images.py` | grayscale decoding, stretch / centre-crop / letterbox resize, histogram equalization, CLAHE |
| `raddino_probe.py` | frozen RAD-DINO or DINOv2 features + logistic regression |
| `ensemble.py` | ensembles, class-bias tuning, prior-matched assignment (Hungarian) |
| `analyze_results.py`, `report_tables.py` | all tables: paired bootstrap CIs, seed-noise verdicts, honest ensemble selection, noise and selection-bias budget |
| `shortcut_checks.py`, `metadata_baseline.py`, `data_overview.py` | near-duplicate / same-patient check, aspect-ratio and metadata shortcuts, dataset statistics |
| `error_analysis.py`, `explain.py` | confident errors, calibration, Grad-CAM with the fold model that never saw the image |
| `queue/` | experiment list and a runner for a shared GPU (two lanes, waits for free memory) |
| `main.py`, `engine.py`, `experiments.py` | Phase 1: the official train/validation split with TorchVision ResNet18 |
| `tests/` | `python -m pytest tests -q` |
