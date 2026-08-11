# CSP-Seg

CSP-Seg (Codec-derived Structural Prior-guided Segmentation) is the framework
introduced in **Compression-Informed Whole-Slide Image Segmentation with Coding
Tree Unit Guidance**. It uses Coding Tree Unit (CTU) depth as an explicit
texture-complexity prior for renal whole-slide image segmentation. This
repository contains the CSP-Seg network and the modified nnU-Net v1 training,
preprocessing, sliding-window inference, and evaluation pipeline.

## Method overview

CSP-Seg builds on a frozen UNI ViT-L/16 pathology foundation model. A
CTU-Adapter injects multi-scale CTU-aware features into the visual tokens, while
CTU Prior-Guided Attention (CTU-PGA) modulates patch-wise attention using
CTU-derived structural similarity. A multi-scale decoder combines features from
the 6th, 12th, 18th, and 24th Transformer blocks to produce the segmentation.
These layers appear as `[5, 11, 17, 23]` in the zero-indexed implementation.

The adapter injects features at six four-block stages and carries prompts
between adjacent stages with a fixed coefficient of `0.5`. CTU-PGA uses
`alpha=2` and `beta=4`. The UNI encoder is frozen except for its positional
embedding; the CTU modules and decoder are trainable.

## Dataset overview

The study uses 235 periodic acid-Schiff (PAS)-stained renal WSIs from patients
with primary IgA nephropathy, containing 33,732 annotated instances. CSP-Seg
predicts nine classes:

1. Background
2. Cortex
3. Medulla
4. Glomeruli
5. Tubular Atrophy / Interstitial Fibrosis
6. Interstitial Inflammatory Cell Aggregation
7. Medium-Small Sized Arteries
8. Arterioles
9. Veins

## Environment

The reference environment uses Python 3.7, PyTorch 1.13.1, torchvision 0.14.1,
timm 0.9.8, and nnU-Net v1-compatible dependencies pinned in
`requirements.txt`.

```bash
conda env create -f environment.yml
conda activate CSP-Seg
pip install -e .
```

Do not install a separate `nnunet` package into this environment: the modified
package is included directly in this repository.

Configure the standard nnU-Net v1 paths before preprocessing, training, or
inference:

```bash
export nnUNet_raw_data_base=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export RESULTS_FOLDER=/path/to/nnUNet_results
```

## Input format

Each case uses four aligned NIfTI modalities:

```text
case_id_0000.nii.gz  B channel
case_id_0001.nii.gz  G channel
case_id_0002.nii.gz  R channel
case_id_0003.nii.gz  CTU map
```

The `dataset.json` modalities must be ordered as `B`, `G`, `R`, and `CTU`.
The first three channels are normalized with ImageNet statistics by the UNI
preprocessor, respecting this on-disk B/G/R order. The CTU channel remains as
its original discrete depth values and is not intensity-normalized. See
`configs/dataset.json.example` for the label and modality schema.

The CTU depth maps used by CSP-Seg are derived with VTM-16.0 (VVC/H.266). Each
image is initially divided into 128 x 128 CTUs and recursively partitioned into
coding units (CUs), down to a minimum CU size of 4 x 4. Each CTU-map pixel stores
the non-negative integer recursion depth of its corresponding CU. Input maps
must therefore be finite, single-channel, discrete, non-negative, and spatially
aligned with the reference `_0000.nii.gz` image. This repository converts
already generated CTU depth maps into NIfTI modalities; it does not run VTM or
extract partition depths from a bitstream.

To convert aligned CTU images into modality 0003 files:

```bash
python -m csp_seg.prepare_ctu_channel \
  --ctu-dir /path/to/ctu_maps \
  --images-dir /path/to/TaskXXX/imagesTr
```

The default CTU filename is `{case_id}.png`. Use `--pattern` to change the
mapping or `--no-transpose` when the CTU arrays already use the NIfTI array
orientation.

## Planning and preprocessing

Run the UNI-specific 2D planner:

```bash
python -m nnunet.experiment_planning.nnUNet_plan_and_preprocess \
  -t 509 \
  -pl3d None \
  -pl2d ExperimentPlanner_UNI \
  -data23d 2 \
  --verify_dataset_integrity
```

This produces `nnUNet_UNI_plans_2D.pkl` and the `nnUNet_UNI_stage0`
preprocessed data directory.

## Training

The paper configuration uses fold 1, 512 x 512 tiles, batch size 4, and 400
epochs. Optimization uses soft Dice plus cross-entropy loss, SGD with an initial
learning rate of `5e-4`, momentum `0.99`, weight decay `3e-5`, Nesterov momentum,
and a polynomial learning-rate schedule. The run uses seed 12345 and FP32.

```bash
python -m csp_seg.train \
  --task 509 \
  --fold 1 \
  --uni-weights /path/to/uni_v1.bin \
  --epochs 400 \
  --initial-lr 5e-4 \
  --patch-size 512 512 \
  --batch-size 4 \
  --seed 12345 \
  --fp32 \
  --disable-postprocessing
```

The equivalent shell command is available in `scripts/train_task509.sh`.
Use `--continue-training` to resume the latest checkpoint and
`--validation-only --checkpoint best` to validate an existing fold.

## Inference

The model folder is the directory containing `plans.pkl` and one or more
`fold_N` subdirectories.

```bash
python -m csp_seg.predict \
  --model-folder /path/to/CSPTrainer__nnUNet_UNI \
  --input-folder /path/to/imagesTs \
  --output-folder /path/to/predictions \
  --fold 1 \
  --checkpoint best \
  --overwrite
```

Mirrored test-time augmentation and postprocessing are disabled for the paper
configuration. Add `--tta` to enable mirroring when running a separate
experiment. Each prediction is written as `case_id.nii.gz` in the original
image space.

## Evaluation

```bash
python -m csp_seg.evaluate \
  --pred-dir /path/to/predictions \
  --gt-dir /path/to/ground_truth \
  --output-dir /path/to/metrics
```

The evaluator writes `per_case_metrics.csv` and `summary.json`. By default all
nine classes, including background, are included in the aggregate Dice and
sensitivity. It reports per-case values and cross-case mean, sample standard
deviation, and valid-case counts. Pass `--exclude-background` for
foreground-only aggregation or `--percent` to write all metrics on the 0-100
scale used in the paper.

## Reported results

The paper reports the following test-set performance as mean ± sample
standard deviation in percent. The overall mean includes background.

| Class | Dice (%) | Sensitivity (%) |
| --- | ---: | ---: |
| Mean | 71.28 ± 8.86 | 83.73 ± 4.71 |
| Background | 98.87 ± 0.56 | 99.15 ± 0.54 |
| Cortex | 90.06 ± 5.44 | 88.98 ± 6.63 |
| Medulla | 60.66 ± 41.01 | 85.18 ± 13.90 |
| Glomeruli | 93.69 ± 3.68 | 94.23 ± 2.86 |
| Tubular Atrophy / Interstitial Fibrosis | 75.94 ± 13.73 | 79.16 ± 10.50 |
| Interstitial Inflammatory Cell Aggregation | 36.96 ± 35.64 | 68.99 ± 25.31 |
| Medium-Small Sized Arteries | 80.07 ± 16.95 | 83.95 ± 13.64 |
| Arterioles | 51.54 ± 14.79 | 67.89 ± 15.68 |
| Veins | 53.72 ± 32.92 | 86.02 ± 11.72 |

## License

CSP-Seg-specific code is licensed under the MIT License. The bundled modified
nnU-Net v1 package retains its Apache License 2.0 headers. See `NOTICE` and
`LICENSES/Apache-2.0.txt` for attribution.
