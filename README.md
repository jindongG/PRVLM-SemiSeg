# PRVLM-SemiSeg

Implementation of **Language-Guided Prototype Calibration and Pseudo-Label Reliability Estimation for Semi-Supervised 3D Medical Image Segmentation** by Jindong Gao, Jian Chen, Zuoyong Li, and Xiaogen Zhou.

PRVLM-SemiSeg trains a dual-decoder 3D segmentation network from a small labeled set and additional unlabeled volumes. Medical prompt ensembles guide multiplanar feature learning. Region-level text–visual contrastive learning (RTCL) aligns regional features with fused text–visual class prototypes. Teacher confidence, region–text alignment, and a foreground gate based on anatomically confusable negative prompts determine pseudo-label reliability. Text-guided reliable dynamic refinement (TRDR) uses the same reliability map for bidirectional foreground mixing.

## Installation

Use Python 3.10 and a CUDA-capable GPU. Install the PyTorch build that matches your CUDA environment. For example, on a system with a compatible driver:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

The first model initialization may download the original CLIP ViT-B/32 weights.

## Data preparation

Use the original dataset providers. This repository includes split lists. Prepare one HDF5 file per case with 3D arrays named `image` and `label`, using binary foreground masks. Keep the supplied `train.list` order to preserve the labeled subset.

| Benchmark | Dataset argument | HDF5 directory under `data_3D/` | Labeled settings | Train / val / test |
| --- | --- | --- | --- | --- |
| MSD-Spleen | `/Spleen` | `Spleen/Spleen_h5` | 10% (3), 20% (7) | 33 / 0 / 8 |
| KiTS-Kidney | `/KiTS_Kidney` | `KiTS_Kidney/KiTS_Kidney_h5` | 10% (21), 20% (42) | 209 / 30 / 61 |
| MMWHS-LV500 | `/MMWHS_LV500` | `MMWHS_LV500/MMWHS_h5` | 20% (3), 40% (6) | 15 / 0 / 5 |
| MSD-Lung | `/Lung` | `Lung/lung_h5` | 20% (10), 40% (20) | 48 / 0 / 15 |

```bash
python tools/prepare_msd_spleen.py --raw_name Task09_Spleen/Task09_Spleen
python tools/prepare_mmwhs_lv500.py --raw_name "MM-WHS 2017 Dataset"
python tools/prepare_kits_kidney.py --source_root /path/to/kits-cases
python tools/prepare_repro_data.py --dataset lung
```

The MSD tools expect the corresponding task folder with `dataset.json` and the labeled volumes below `data_3D/`. The MMWHS tool reads the `mr_train` folder and extracts LV label 500. KiTS uses the repository's split lists and expects `imaging.nii.gz` and `aggregated_MAJ_seg.nii.gz` under each case directory. The supplied preprocessing scripts for Spleen, LV500, and Lung use reference-mask bounding boxes with margins. Their evaluation is on preprocessed regions of interest. Full-volume evaluation requires regions defined independently of the reference masks.

## Training and evaluation

From the repository root:

```bash
python train.py --dataset /Spleen --labeled_num 20 --exp_name spleen20
python prediction.py --dataset /Spleen --model_path Results/spleen20/fold_0/Last_Model_iter_30000.pth
```

Training defaults to 30,000 iterations with four 96 × 96 × 96 patches per batch, two labeled and two unlabeled. TRDR is enabled after 10,000 iterations at full weight. In `weak` mode both decoders run on mixed samples, and the loss of the decoder with the higher supervised loss contributes to the mixing objective. The implementation computes this loss on the concatenated batch of both mixing directions.

Training selects the highest validation Dice when a disjoint `val.list` is available. With the supplied splits, this applies to KiTS-Kidney among the four benchmarks. For the other three it saves the final EMA checkpoint. Pass `--save_last` to also save the final checkpoint on a dataset with validation. Testing defaults to averaging the two EMA-decoder probabilities before binarization, with connected-component postprocessing disabled. For historical runs that used the first decoder and connected-component postprocessing, set `--decoder first --nms 1`. The evaluation and checkpoint-selection defaults can change scores relative to older runs. Dice and Jaccard are printed as fractions. HD95 and directed ASD are measured in voxels on the preprocessed grid.

## Ablation and analysis

- `train.py --prompt_mode single` uses one textual description per class. Setting `--rtcl_weight 0` disables the RTCL term. Setting `--tur_weight 0 --tur_dca_weight 0` disables both reliability-weighted consistency and the mixing loss.
- `train_plain_dca.py --tur_reliability_mode` supports `confidence`, `confidence_text`, `confidence_hn`, and `confidence_text_hn` with standard mixing for component analysis.
- Run the retrospective foreground reliability analysis from a full-model Spleen checkpoint using the command below. The script aggregates window-level probabilities, region alignment and semantic margins before applying the volume-level gate.

```bash
python tools/analyze_reliability.py --checkpoint Results/spleen20/fold_0/Last_Model_iter_30000.pth
```

## Acknowledgements

The dual-decoder multiplanar backbone builds on [Text-SemiSeg](https://arxiv.org/abs/2507.12382) and [SSL4MIS](https://github.com/HiLab-git/SSL4MIS). The vendored [OpenAI CLIP](https://github.com/openai/CLIP) code retains its [MIT license](model/CLIP/LICENSE).
