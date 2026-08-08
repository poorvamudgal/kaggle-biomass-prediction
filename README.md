# Plant Biomass Prediction from Images

A deep-learning pipeline that predicts five plant biomass measurements directly
from RGB photographs of pasture plots. Built for a Kaggle-style regression
competition using **transfer learning** with a pre-trained ResNet50 backbone.

## Problem

Given a photo of a plant plot, predict five continuous biomass targets at once
(multi-output regression):

| Target          | Description                    | Metric weight |
|-----------------|--------------------------------|:-------------:|
| `Dry_Clover_g`  | Dry clover mass                | 0.1           |
| `Dry_Dead_g`    | Dry dead-matter mass           | 0.1           |
| `Dry_Green_g`   | Dry green mass                 | 0.1           |
| `Dry_Total_g`   | Dry total mass                 | 0.2           |
| `GDM_g`         | Green dry matter               | 0.5           |

The competition scores the targets with the weights above, so the model is
trained with a **matching weighted MAE loss** and a **weighted R²** metric to
optimize the leaderboard metric directly.

## Approach

- **Transfer learning:** ResNet50 pre-trained on ImageNet is used as a *frozen*
  feature extractor; only a small custom regression head is trained on top.
- **Log-scaled targets:** targets are strongly right-skewed, so they are
  `log2(x + 1)` transformed for training and inverted (`2^x - 1`) for the final
  predictions.
- **Outlier removal:** implausible extreme values are dropped based on the
  target distributions (visualized with box plots).
- **Data augmentation:** random rotations, shifts, and flips make the model
  robust to how each plant is framed.
- **Regularization:** dropout, `ReduceLROnPlateau`, and `EarlyStopping` with
  best-weight restoration.

## Pipeline

1. Load target metadata and reshape it to one row per image with 5 target columns.
2. Log-transform targets and remove extreme outliers.
3. Load and resize the matching images (224×224) into a single tensor.
4. Split into train/validation sets and build augmenting data generators.
5. Build, train, and evaluate the ResNet50-based model.
6. Predict on the test images and write a submission file.

## Project structure

```
biomass_prediction/
├── biomass_prediction.ipynb   # end-to-end pipeline (with saved outputs & plots)
└── README.md
```

> **Note on data:** the image dataset (~1 GB) and CSV label files are **not**
> included in this repo. Download them from the Kaggle competition page and place
> `train.csv`, `test.csv`, and the `train/` and `test/` image folders next to the
> notebook before running.

## Getting started

### Requirements

- Python 3.10+
- Jupyter, TensorFlow / Keras, scikit-learn, pandas, NumPy, Pillow, matplotlib

```bash
pip install jupyterlab tensorflow scikit-learn pandas numpy pillow matplotlib
```

### Run

```bash
jupyter lab   # then open biomass_prediction.ipynb and run all cells
```

The notebook trains the model and writes:

- `resnet_biomass_model.keras` — the trained model
- `submission_qced.csv` — predictions in the competition submission format
- `training_history.png` — training vs. validation curves

## Results

The notebook plots the training vs. validation curves inline (outputs are saved
in the committed notebook, so you can view them directly on GitHub). The left
panel tracks the loss (weighted MAE, lower is better) and the right panel tracks
the weighted R² (higher is better — the regression analogue of accuracy).
Comparing the two curves is the quickest way to spot overfitting.

## Key configuration

All tunable settings live in the **Configuration** cell near the top of the
notebook:

| Setting          | Default   | Description                          |
|------------------|-----------|--------------------------------------|
| `SEED`           | `9999`    | Global seed for reproducibility      |
| `IMAGE_SIZE`     | `224×224` | Input size expected by ResNet50      |
| `BATCH_SIZE`     | `16`      | Training batch size                  |
| `EPOCHS`         | `100`     | Max epochs (early stopping applies)  |
| `LEARNING_RATE`  | `1e-4`    | Adam learning rate                   |

## Possible improvements

- Fine-tune the top ResNet50 blocks after the head has converged.
- Compare backbones (DenseNet121, EfficientNet).
- Use rescale-only (no augmentation) for validation to get cleaner metrics.
- K-fold cross-validation for a more reliable performance estimate.
# kaggle-biomass-prediction
# kaggle-biomass-prediction
