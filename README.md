# Glasses AI - Facial Landmark Detection & Virtual Eyeglasses

AI-powered system for detecting facial landmarks and overlaying virtual eyeglasses on photos.

## Project Overview

This project converts a 5-landmark facial detection model to a 3-landmark model (left eye, right eye, nose only), trained on 50k CelebA images. The pipeline:

1. **Face Detection** → Uses MTCNN to detect faces in images
2. **Landmark Detection** → ResNet18-based heatmap model to find 3 facial landmarks
3. **Glasses Overlay** → Applies virtual eyeglasses based on eye landmarks

## Web Application

A modern **3-page Virtual Glasses Try-On SPA** built with React + FastAPI:

- **Page 1 (Upload):** Upload photo + browse 11 glasses styles
- **Page 2 (Details):** View glasses details with Previous/Next navigation
- **Page 3 (Result):** Before/after slider + download result

See `web/README.md` for setup and usage instructions.

## Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or install key packages
pip install torch torchvision opencv-python numpy pyyaml
```

### Training

```bash
python landmarks/train_marks.py --config configs/training_config.yaml
```

- **20 total epochs**: Stage 1 (5 epochs, frozen backbone) + Stage 2 (15 epochs, unfreeze layers 3-4)
- **Early stopping**: Monitors validation NME (Normalized Mean Error) with patience=10
- **Model saves to**: `checkpoints/best_model.pth` (lowest validation NME)

### Testing

**Three testing modes in `testing/` folder:**

```bash
# 1. Test landmarks model alone (face detection + crop + landmarks)
python testing/test_landmarks_only.py my_photo.jpg

# 2. Test landmarks pipeline (face detection + landmarks)
python testing/test_landmarks_with_detection.py my_photo.jpg

# 3. Test full pipeline (face + landmarks + glasses overlay)
python testing/test_glasses_on_photo.py my_photo.jpg
```

All results saved to `testing_output/` folder.

## Model Architecture

- **Backbone**: ResNet18 (ImageNet pretrained)
- **Head**: Heatmap regression (3 landmarks × 224×224 heatmaps)
- **Input Size**: 224×224 RGB images
- **Output**: 3 landmarks × 2 coordinates [B, 6]

## Training Config

Edit `configs/training_config.yaml` to modify:

```yaml
num_landmarks: 3          # Always 3 (left eye, right eye, nose)
batch_size: 16
learning_rate: 0.001
num_epochs: 20            # Stage 1 (5) + Stage 2 (15)
early_stopping:
  enabled: true
  metric: nme             # Normalized Mean Error
  patience: 10            # Stop if NME doesn't improve for 10 epochs
  min_delta: 0.0001       # Minimum improvement threshold
```

## Metrics

- **NME** (Normalized Mean Error): MAE normalized by inter-ocular distance × 100 (scale-invariant)
- **MAE** (Mean Absolute Error): Average pixel-level error
- **MSE** (Mean Squared Error): Training loss
- **PCK** (Percent Correct Keypoints): % of landmarks within threshold

## Data

- **Dataset**: CelebA (50k images, no eyeglasses)
- **Split**: 70% train / 15% validation / 15% test
- **Preprocessing**: Random augmentation (rotation, brightness, contrast)

## Project Structure

```
glasses_ai/
├── app/
│   └── pipeline.py                  # Main detection pipeline
├── face_detection/
│   └── face_detector.py             # MTCNN face detection
├── landmarks/
│   ├── model.py                     # ResNet18 landmark model
│   ├── trainer.py                   # Training + early stopping
│   ├── train_marks.py               # Training entry point
│   ├── test_marks.py                # Dataset evaluation
│   ├── celeba_data_loader.py        # CelebA data loading
│   └── checkpoint_loader.py         # Model checkpoint loading
├── glasses/
│   ├── overlay.py                   # Glasses overlay engine
│   └── styles/                      # Eyeglasses designs
├── utils/
│   ├── metrics.py                   # NME, MAE, MSE, PCK computation
│   └── visualization.py             # Landmark visualization
├── scripts/                         # Utility and CLI scripts
│   ├── train_landmarks.py           # Training entry point CLI
│   ├── run_pipeline.py              # Inference pipeline CLI
│   ├── predict_landmarks.py         # Single-image prediction
│   ├── test_face_detector.py        # Face detection tests
│   ├── test_celeba_integration.py   # CelebA data validation
│   ├── run_celeba_dataloader.py     # Data loader inspection
│   ├── batch_test_landmarks.py      # Batch testing on CelebA
│   ├── example_usage.py             # Usage examples
│   ├── overlay_glasses.py           # CLI glasses overlay tool
│   └── verify_asymmetric_expansion.py # Coordinate transform verification
├── testing/                         # User testing scripts
│   ├── test_landmarks_only.py       # Test landmarks model alone
│   ├── test_landmarks_with_detection.py # Test face + landmarks
│   ├── test_glasses_on_photo.py     # Test full pipeline
│   └── README.md                    # Testing guide
├── testing_output/                  # Test results directory
├── configs/
│   └── training_config.yaml         # Training configuration
├── checkpoints/
│   └── best_model.pth               # Trained model checkpoint
├── data/
│   ├── celebA_dataset/              # 50k training images
│   └── eyeglasses/                  # Glasses overlay styles
└── README.md                        # This file
```

## Key Features

✅ **3-Landmark Detection**: Left eye, right eye, nose  
✅ **Early Stopping**: Prevents overfitting with NME monitoring  
✅ **Mixed Precision Training**: Optimized for RTX 3050  
✅ **Per-Stage Learning Rates**: Layer-specific optimization  
✅ **Virtual Eyeglasses**: Multiple glasses styles  
✅ **Easy Testing**: Single-photo testing scripts  

## Training Notes

- **Runtime**: 3-20 hours on RTX 3050 (depending on convergence)
- **Checkpoint**: Old 5-landmark model backed up to `best_model.pth.backup`
- **Patience Reset**: Early stopping patience resets between Stage 1 and Stage 2
- **Best Model**: Automatically saved when validation NME improves

## Common Issues

**No face detected**: Image must have a clear, frontal face (MTCNN requires ~80x80 minimum)  
**Landmarks off**: May indicate poor lighting or extreme angles  
**Out of VRAM**: Reduce batch_size in config.yaml  

## Contact & Feedback

Report issues at: https://github.com/anomalyco/opencode
