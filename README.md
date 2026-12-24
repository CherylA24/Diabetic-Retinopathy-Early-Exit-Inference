# Confidence-Calibrated Early-Exit Inference for Lightweight Five-Class Diabetic Retinopathy Grading

**Cheryl Angelica (蔡慧琳) · Human Centered Computing final project**

Lightweight CNNs grade diabetic retinopathy (DR) on the five-level ICDR scale (grade 0–4) using two Brazilian fundus datasets:
**BRSET** (tabletop cameras) and **mBRSET** (handheld camera). An extra *exit head* in the middle of the network lets clearly
normal images stop early, which saves computation. Every uncertain or diseased image still runs through the full network.

## Main results (test set, patient-level split)

| Model | Avg. GMAC / image | Test QWK [95 % CI] | Macro-F1 | Notes |
|---|---|---|---|---|
| E1 MobileNetV3-L (static) | 1.11 | 0.844 [0.797–0.881] | 0.583 | baseline |
| **E4** MobileNetV3-L + exit + KD | **0.69** (−38 %) | 0.864 [0.823–0.899] | 0.602 | cheapest accurate model, 75 % of images exit |
| EfficientNet-B0 (static) | 2.01 | 0.882 [0.845–0.911] | 0.625 | strongest baseline |
| **E6** EfficientNet-B0 + exit + ensemble KD | 1.29 (−35 %) | **0.887** [0.847–0.918] | **0.649** | most accurate model |
| ResNet-50 (static) | 21.4 | 0.849 | – | |
| ConvNeXt-T (static, teacher) | 23.3 | 0.856 | – | |

* None of the early-exit variants misclassified a severe (grade 3–4) image *because of* the exit.
* A patient-level split matters: an image-level split (E0) inflated test QWK from 0.844 to 0.878.
* The exit works well on tabletop images but rarely triggers on handheld (mBRSET) images.

## Experiments

| ID | Experiment |
|---|---|
| E0 | MobileNetV3-L with an **image-level** split (leakage diagnostic) |
| E1 | MobileNetV3-L baseline |
| E2 | E1 + knowledge distillation from ConvNeXt-T |
| Baselines | MobileNetV3-S, ShuffleNetV2, MobileNetV2, EfficientNet-B0, ResNet-50, ConvNeXt-T |
| E3a / E3b | E1 + early exit, frozen backbone / joint training |
| E4 | E3b + distillation (starts from E2) |
| E5 | EfficientNet-B0 + early exit |
| E6 | E5 + distillation from an ensemble teacher (EfficientNet-B0 + ConvNeXt-T + ResNet-50) |

**Method in short:**
* **Ordinal head:** 4 cumulative sigmoid outputs, where output *k* is P(grade > k).
* **Exit head:** after about 40–50 % of the backbone MACs (MobileNetV3-L `features[10]`, EfficientNet-B0 `features[4]`).
* **Calibration:** the exit confidence is calibrated with temperature scaling.
* **Exit rule:** only a confident grade 0 may exit.
* **Choosing τ:** the threshold is chosen on validation only. It is the cheapest τ for which, compared with the static model,
  QWK and referable sensitivity drop by at most 0.01 and at most 2 % of grade 3–4 images exit with a wrong grade.
  The test set is used once.

## Repository contents

| File | What it is |
|---|---|
| `Experiment_clean.ipynb` | **Start here.** The cleaned notebook: all experiments in logical order, explained with markdown, runs top to bottom. |
| `Experiment.ipynb` | The original working notebook, in the order the cells were actually run, with outputs. Its early-exit config cell is set to E4. |
| `Experiment(E3a).ipynb` | Working notebook used for the E3a run (early exit, frozen backbone). |
| `Experiment(E3b-2).ipynb` | Working notebook used for the E3b run (early exit, joint training). |
| `.gitignore` | Keeps the data, patient-level files and large checkpoints out of the repository. |

The three working notebooks are kept as a record of the original runs. To reproduce or extend the project, use
`Experiment_clean.ipynb`.

## Data

The datasets are **not** included. Both need a credentialed PhysioNet account and a signed data use agreement:

* BRSET: <https://physionet.org/content/brazilian-ophthalmological/>
* mBRSET: <https://physionet.org/content/mbrset/>

Put them in the project folder like this (the paths can be changed in the configuration cell):

```
project/
├── Experiment_clean.ipynb
├── brset_data/
│   ├── label_brset.csv
│   └── fundus_photos/            # <image_id>.jpg
└── mbrset_data/
    └── mbrset-1.0/
        ├── labels_mbrset.csv
        └── images/
```

## Running `Experiment_clean.ipynb` from scratch

### 1. Environment
Python 3.10 or newer and a CUDA GPU are recommended. Install PyTorch with the CUDA build that matches your driver
(see <https://pytorch.org/get-started/locally/>), then the other packages:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # pick your CUDA version
pip install scikit-learn pandas matplotlib pillow tqdm scipy jupyter
```

Select this Python environment as the notebook kernel.

### 2. Check the configuration cell (section 1.3)
All settings live in one cell. The most important ones:

| Setting | Default | Meaning |
|---|---|---|
| `BRSET_CSV`, `MBRSET_CSV`, `*_IMG_DIR` | see above | where the data is |
| `RES`, `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE` | 512, 16, 20, 3e-4 | shared training recipe |
| `NUM_WORKERS` | 4 | DataLoader workers; set 0 if loading fails |
| `DEBUG_FRAC` | 0.0 | e.g. `0.05` = quick test run on 5 % of every split |
| `FORCE_RETRAIN` | False | False = load a model if `runs/<name>/best.pt` exists, otherwise train it |
| `REUSE_LOGITS` | True | re-use saved logits instead of predicting again |

### 3. Run all cells, top to bottom
Each section only needs the sections above it:

1. **Setup:** imports, configuration, device and seed.
2. **Data:** explores the label files, makes the patient-level split (`splits_patient_level.csv`), crops and resizes every
   image once to `cache_512/` (`splits_cached.csv`), and writes `dr_data.py` (the Dataset class, in a separate file so
   DataLoader workers also work on Windows).
3. **Shared building blocks:** models, metrics, training loops, early-exit model, calibration, τ selection and plots.
4. **E1** → 5. **E0** → 6. **Teacher + E2** → 7. **Baselines** → 8. **E3a / E3b / E4** → 9. **E5** →
   10. **Teacher selection** → 11. **E6** → 12. **Results** (final table, CPU latency, figures).

The order matters: E4 starts from E2 and uses the ConvNeXt-T teacher, E5 and E6 start from the EfficientNet-B0 baseline,
and E6's ensemble teacher needs the EfficientNet-B0, ConvNeXt-T and ResNet-50 checkpoints.

**Tips:**
* Do a quick test first with `DEBUG_FRAC = 0.05` and a few epochs. This checks the paths and the whole pipeline.
  Then delete the `runs/` folder it created before the real run.
* Training everything from scratch takes many GPU hours; ResNet-50 and ConvNeXt-T are the slowest models.
* If the kernel restarts, simply run the notebook again from the top. Finished models are loaded and not retrained.
* Close other programs before the CPU latency cells (12.1 and 12.6): background load changes the numbers.

### 4. Outputs
Everything is written to `runs/`:

```
runs/
├── e1/, e2/, teacher_convnext_t/, bl_<backbone>/, e0_image_split/     # static models
│   └── best.pt, history.csv, val_logits.npy, test_logits.npy, *_metrics.csv, cost.json
├── e3/, e3b_joint/, e4/, e5_effb0_joint/, e6_effb0_joint_ensKD/        # early-exit models
│   └── best.pt, history.csv, *_exit_logits.npy, *_final_logits.npy, val_tau_sweep.csv,
│       exit_config.json (T, τ, MACs), test_summary.csv, tau_selection.png
├── final_comparison.csv                                               # all models in one table
└── figures/                                                           # figures for the report
```

### Using the trained checkpoints from this repository
The small checkpoints (`best.pt` of every model except ConvNeXt-T and ResNet-50) are in `runs/`. With them, the
notebook skips training and only re-evaluates those models. ConvNeXt-T (~110 MB) and ResNet-50 (~95 MB) are too large for
GitHub and are not included. Without them, the notebook trains these two again. They are needed for E2 and E4
(ConvNeXt-T teacher) and for E6 (ensemble teacher), but only when those models are trained again.

## Data privacy
BRSET and mBRSET are credentialed data.

## References
* Nakayama LF, et al. BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. *PLOS Digit Health* 2024;3(7):e0000454.
* Nakayama LF, et al. mBRSET, a Mobile Brazilian Retinal Dataset (v1.0). PhysioNet 2024. doi:10.13026/qxpd-1y65
* Howard A, et al. Searching for MobileNetV3. ICCV 2019.
* Tan M, Le QV. EfficientNet: Rethinking Model Scaling for CNNs. ICML 2019.
* Hinton G, Vinyals O, Dean J. Distilling the Knowledge in a Neural Network. arXiv:1503.02531, 2015.
* Teerapittayanon S, McDanel B, Kung HT. BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks. ICPR 2016.
* Guo C, et al. On Calibration of Modern Neural Networks. ICML 2017.