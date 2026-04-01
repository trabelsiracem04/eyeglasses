# Glasses AI - Facial Landmark Detection (CelebA)

This project trains and evaluates a 5-point facial landmark model (left eye, right eye, nose, left mouth, right mouth) using CelebA.

Current pipeline includes:
- CelebA data loading + filtering (no eyeglasses option)
- ResNet18 landmark regressor
- Training + checkpoint saving
- Model evaluation metrics (MSE, MAE, NME, AUC)
- Single-image inference script
- Colab notebook (`proj.ipynb`)

## Project Structure

- `landmarks/celeba_data_loader.py` - dataset parsing, augmentation, dataloaders
- `landmarks/model.py` - ResNet18 + FC head landmark model
- `landmarks/trainer.py` - training loop + best checkpoint saving
- `landmarks/train_marks.py` - main training pipeline
- `landmarks/test_marks.py` - model evaluation on val/test splits
- `scripts/train_landmarks.py` - CLI entry for training
- `scripts/predict_landmarks.py` - predict landmarks on one photo
- `configs/training_config.yaml` - training/data/model configuration
- `checkpoints/best_model.pth` - trained best checkpoint
- `proj.ipynb` - Colab-ready notebook

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` includes:
- `torch`
- `torchvision`
- `numpy`
- `pandas`
- `scikit-learn`
- `opencv-python`
- `matplotlib`
- `pillow`

## Dataset Setup (CelebA)

Expected layout:

```text
data/celebA_dataset/
  img_align_celeba/
    img_align_celeba/
      000001.jpg
      ...
  list_landmarks_align_celeba.csv
  list_attr_celeba.csv
  list_eval_partition.csv
```

Default dataset path is configured in `configs/training_config.yaml`:

```yaml
paths:
  dataset_root: data/celebA_dataset
```

## Train the Model

Run training:

```bash
python scripts/train_landmarks.py --config configs/training_config.yaml
```

This will:
- create train/val/test loaders
- train the landmark model
- save best checkpoint to `checkpoints/best_model.pth`
- save history to `checkpoints/training_history.json`

## Evaluate Trained Model

Quick check (small subset):

```bash
python landmarks/test_marks.py --split both --subset-size 256 --max-batches 1 --num-workers 0
```

Full evaluation:

```bash
python landmarks/test_marks.py --split both --num-workers 0
```

Reported metrics:
- MSE
- MAE
- NME (%)
- AUC
- Per-landmark MAE

## Run Inference on Your Photo

```bash
python scripts/predict_landmarks.py --image "path/to/photo.jpg" --output "prediction_result.png"
```

Optional args:
- `--checkpoint checkpoints/best_model.pth`
- `--config configs/training_config.yaml`

Output image is saved with predicted landmark points and labels.

## Colab

Use `proj.ipynb` to run the project in Google Colab.

In notebook config cells, set:
- `PROJECT_ROOT`
- `DATASET_ROOT`

Then run all cells top-to-bottom.

## Notes and Limitations

- The model is trained on CelebA-style aligned faces.
- For unconstrained photos (full scene), predictions can be off if the face is not cropped/aligned.
- Best results come from clear, front-facing, face-centered inputs.
