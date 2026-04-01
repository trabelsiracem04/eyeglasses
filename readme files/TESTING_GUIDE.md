## How to Test the Glasses Pipeline

This guide covers all methods to test the facial landmark detection pipeline.

---

## Quick Start (5 minutes)

### Option 1: Using the Pipeline Script (Recommended)

```bash
# Test on a CelebA image
python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"

# Test on your own image
python scripts/run_pipeline.py --image path/to/your/photo.jpg --output my_result.png

# View results
# Check the generated PNG file with landmarks drawn
```

**What you'll see:**
- Console output showing detected landmarks (x, y coordinates)
- PNG image with green circles marking 5 landmarks
- Labels: L-Eye, R-Eye, Nose, L-Mouth, R-Mouth

---

## Testing Methods

### 1. Command-Line Testing (Fast & Easy)

#### Test on Dataset Images
```bash
# Test multiple images
python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"
python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000002.jpg"
python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000005.jpg"

# Specify custom output path
python scripts/run_pipeline.py \
  --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg" \
  --output "results/test_001.png"
```

#### Test on Your Own Images
```bash
# Single photo from disk
python scripts/run_pipeline.py --image "C:\path\to\my_photo.jpg"

# With custom checkpoint (if using different model)
python scripts/run_pipeline.py \
  --image "my_photo.jpg" \
  --checkpoint "checkpoints/best_model.pth"

# Force CPU (if GPU has issues)
python scripts/run_pipeline.py \
  --image "my_photo.jpg" \
  --device cpu

# Force GPU
python scripts/run_pipeline.py \
  --image "my_photo.jpg" \
  --device cuda
```

#### Batch Test Script
Create a file `test_batch.sh` (or `.bat` for Windows):

**Windows (`.bat`):**
```batch
@echo off
setlocal enabledelayedexpansion

REM Test multiple images
for %%i in (000001, 000002, 000005, 000010) do (
    echo Testing image %%i...
    python scripts/run_pipeline.py ^
        --image "data/celebA_dataset/img_align_celeba/img_align_celeba/%%i.jpg" ^
        --output "results/test_%%i.png"
)

echo All tests complete!
```

**Run it:**
```bash
test_batch.bat
```

---

### 2. Python Script Testing (Programmatic)

#### Test 1: Basic Pipeline Test
Create `test_pipeline_basic.py`:

```python
import cv2
from pathlib import Path
from app.pipeline import GlassesPipeline

# Setup
image_path = "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"
checkpoint_path = "checkpoints/best_model.pth"

# Load image
image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
print(f"Image shape: {image_rgb.shape}")

# Initialize pipeline
pipeline = GlassesPipeline(checkpoint_path, device="cpu")
print("Pipeline initialized")

# Run inference
landmarks = pipeline.run(image_rgb)

if landmarks is not None:
    print("\nDetected Landmarks:")
    for name, (x, y) in zip(pipeline.landmark_names, landmarks):
        print(f"  {name:10s}: ({x:7.2f}, {y:7.2f})")
    
    # Visualize
    vis = pipeline.visualize(image_rgb, landmarks, output_path="test_basic.png")
    print("\nVisualization saved to test_basic.png")
else:
    print("No face detected!")
```

**Run it:**
```bash
python test_pipeline_basic.py
```

---

#### Test 2: Batch Processing
Create `test_pipeline_batch.py`:

```python
import cv2
from pathlib import Path
from app.pipeline import GlassesPipeline
import numpy as np

# Test images
image_dir = Path("data/celebA_dataset/img_align_celeba/img_align_celeba")
image_files = sorted(image_dir.glob("*.jpg"))[:5]  # First 5 images

# Initialize pipeline
pipeline = GlassesPipeline("checkpoints/best_model.pth", device="cpu")

# Test each image
for image_path in image_files:
    print(f"\n{'='*60}")
    print(f"Testing: {image_path.name}")
    print('='*60)
    
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    landmarks = pipeline.run(image_rgb)
    
    if landmarks is not None:
        print(f"Landmarks detected: {landmarks.shape}")
        for name, (x, y) in zip(pipeline.landmark_names, landmarks):
            print(f"  {name:10s}: ({x:7.2f}, {y:7.2f})")
        
        # Save visualization
        output_file = f"results/batch_{image_path.stem}.png"
        pipeline.visualize(image_rgb, landmarks, output_path=output_file)
        print(f"Saved: {output_file}")
    else:
        print("ERROR: No face detected!")
```

**Run it:**
```bash
mkdir results
python test_pipeline_batch.py
```

---

#### Test 3: Performance Benchmark
Create `test_pipeline_benchmark.py`:

```python
import cv2
import time
from pathlib import Path
from app.pipeline import GlassesPipeline
import numpy as np

# Load images
image_dir = Path("data/celebA_dataset/img_align_celeba/img_align_celeba")
image_files = sorted(image_dir.glob("*.jpg"))[:10]  # First 10 images

# Initialize pipeline
print("Initializing pipeline...")
start = time.time()
pipeline = GlassesPipeline("checkpoints/best_model.pth", device="cpu")
init_time = time.time() - start
print(f"Initialization time: {init_time:.3f}s\n")

# Benchmark inference
inference_times = []
detected_count = 0

print(f"Running inference on {len(image_files)} images...\n")

for image_path in image_files:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    start = time.time()
    landmarks = pipeline.run(image_rgb)
    elapsed = time.time() - start
    
    inference_times.append(elapsed)
    if landmarks is not None:
        detected_count += 1
    
    print(f"{image_path.name}: {elapsed*1000:.1f}ms")

# Summary
print(f"\n{'='*60}")
print("BENCHMARK RESULTS")
print('='*60)
print(f"Total images:        {len(image_files)}")
print(f"Faces detected:      {detected_count}")
print(f"Detection rate:      {100*detected_count/len(image_files):.1f}%")
print(f"Avg inference time:  {np.mean(inference_times)*1000:.1f}ms")
print(f"Min inference time:  {np.min(inference_times)*1000:.1f}ms")
print(f"Max inference time:  {np.max(inference_times)*1000:.1f}ms")
print(f"Total time:          {np.sum(inference_times):.2f}s")
print('='*60)
```

**Run it:**
```bash
python test_pipeline_benchmark.py
```

---

#### Test 4: Error Handling
Create `test_pipeline_errors.py`:

```python
from app.pipeline import GlassesPipeline
import numpy as np

pipeline = GlassesPipeline("checkpoints/best_model.pth", device="cpu")

print("Testing error handling...\n")

# Test 1: None image
print("[Test 1] Input: None")
result = pipeline.run(None)
print(f"Result: {result}\n")

# Test 2: Empty image
print("[Test 2] Input: Empty numpy array")
result = pipeline.run(np.array([]))
print(f"Result: {result}\n")

# Test 3: Invalid shape
print("[Test 3] Input: Invalid shape (grayscale instead of RGB)")
gray_image = np.zeros((100, 100), dtype=np.uint8)
result = pipeline.run(gray_image)
print(f"Result: {result}\n")

# Test 4: Very small image
print("[Test 4] Input: Very small image (10x10)")
tiny_image = np.zeros((10, 10, 3), dtype=np.uint8)
result = pipeline.run(tiny_image)
print(f"Result: {result}\n")

# Test 5: Very large image
print("[Test 5] Input: Very large image (4000x3000)")
large_image = np.zeros((4000, 3000, 3), dtype=np.uint8)
result = pipeline.run(large_image)
print(f"Result: {result}\n")

print("All error handling tests complete!")
```

**Run it:**
```bash
python test_pipeline_errors.py
```

---

### 3. Unit Testing (Pytest)

Create `tests/test_pipeline.py`:

```python
import pytest
import cv2
import numpy as np
from pathlib import Path
from app.pipeline import GlassesPipeline

@pytest.fixture
def pipeline():
    """Initialize pipeline for tests."""
    return GlassesPipeline("checkpoints/best_model.pth", device="cpu")

@pytest.fixture
def test_image():
    """Load a test image."""
    image_path = "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

def test_pipeline_initialization(pipeline):
    """Test pipeline initializes without errors."""
    assert pipeline is not None
    assert pipeline.model is not None
    assert pipeline.face_detector is not None

def test_pipeline_run_valid_image(pipeline, test_image):
    """Test pipeline run with valid image."""
    landmarks = pipeline.run(test_image)
    assert landmarks is not None
    assert landmarks.shape == (5, 2)
    assert np.all(landmarks >= 0)

def test_pipeline_run_none_input(pipeline):
    """Test pipeline handles None input."""
    result = pipeline.run(None)
    assert result is None

def test_pipeline_run_empty_image(pipeline):
    """Test pipeline handles empty image."""
    result = pipeline.run(np.array([]))
    assert result is None

def test_landmarks_in_image_bounds(pipeline, test_image):
    """Test predicted landmarks are within image bounds."""
    landmarks = pipeline.run(test_image)
    h, w = test_image.shape[:2]
    
    assert np.all(landmarks[:, 0] >= 0)
    assert np.all(landmarks[:, 0] <= w - 1)
    assert np.all(landmarks[:, 1] >= 0)
    assert np.all(landmarks[:, 1] <= h - 1)

def test_visualize_creates_output(pipeline, test_image):
    """Test visualization creates output file."""
    landmarks = pipeline.run(test_image)
    output_path = "test_output.png"
    
    vis = pipeline.visualize(test_image, landmarks, output_path=output_path)
    
    assert Path(output_path).exists()
    assert vis.shape == test_image.shape
    
    # Cleanup
    Path(output_path).unlink()
```

**Run tests:**
```bash
# Install pytest if needed
pip install pytest

# Run all tests
pytest tests/test_pipeline.py -v

# Run specific test
pytest tests/test_pipeline.py::test_pipeline_initialization -v

# Run with output
pytest tests/test_pipeline.py -v -s
```

---

### 4. Visual Inspection

#### Generate Test Gallery
Create `test_generate_gallery.py`:

```python
import cv2
from pathlib import Path
from app.pipeline import GlassesPipeline

# Setup
image_dir = Path("data/celebA_dataset/img_align_celeba/img_align_celeba")
output_dir = Path("results/gallery")
output_dir.mkdir(parents=True, exist_ok=True)

# Initialize pipeline
pipeline = GlassesPipeline("checkpoints/best_model.pth", device="cpu")

# Generate visualizations for first 10 images
image_files = sorted(image_dir.glob("*.jpg"))[:10]

for i, image_path in enumerate(image_files, 1):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    landmarks = pipeline.run(image_rgb)
    
    if landmarks is not None:
        output_file = output_dir / f"result_{i:03d}.png"
        pipeline.visualize(image_rgb, landmarks, output_path=output_file)
        print(f"[{i}/10] Saved: {output_file.name}")
    else:
        print(f"[{i}/10] SKIPPED: No face detected")

print(f"\nGallery saved to: {output_dir}")
print(f"View results in: {output_dir.resolve()}")
```

**Run it:**
```bash
python test_generate_gallery.py

# Then open the results/gallery folder to view images
```

---

## Testing Checklist

### Functionality Tests
- [ ] Pipeline runs without errors on CelebA images
- [ ] Landmarks are detected correctly (visible on output image)
- [ ] Coordinates are within image bounds
- [ ] No face image returns None gracefully
- [ ] Multiple images process consistently

### Performance Tests
- [ ] Initialization completes in < 5 seconds
- [ ] Inference runs in < 1 second per image
- [ ] Memory usage stays reasonable
- [ ] Works on both CPU and GPU

### Edge Cases
- [ ] Very small images (50x50)
- [ ] Very large images (4000x3000)
- [ ] Different aspect ratios
- [ ] Images with multiple faces (detects first)
- [ ] Images with no faces (returns None)
- [ ] Corrupted/invalid images (handles gracefully)

### Visual Inspection
- [ ] Landmarks appear on correct face features
- [ ] Labels are readable and positioned well
- [ ] Green circles are appropriately sized
- [ ] Output images have good quality

---

## Expected Results

### On CelebA Images
```
[OK] Landmarks detected!
Detected Landmarks (in original image coordinates):
--------------------------------------------------
  L-Eye     : (  80.73,  123.87)
  R-Eye     : (  97.69,  124.96)
  Nose      : (  85.41,  135.89)
  L-Mouth   : (  80.71,  142.61)
  R-Mouth   : (  94.84,  143.68)
--------------------------------------------------
```

### Performance (CPU)
- Initialization: ~2-3 seconds
- Per image inference: ~500-800ms
- Detection rate: ~95%+ on CelebA images

### Performance (GPU)
- Initialization: ~1-2 seconds
- Per image inference: ~50-150ms
- Detection rate: ~95%+ on CelebA images

---

## Troubleshooting

### No landmarks detected
```bash
# Check face detection
python scripts/test_face_detector.py --image your_image.jpg
# If this detects the face, issue is in landmark model
```

### Out of bounds coordinates
```python
# This shouldn't happen, but if it does, check:
landmarks = pipeline.run(image)
print(f"Image shape: {image.shape}")
print(f"Landmarks: {landmarks}")
# Coordinates should always be within [0, width) and [0, height)
```

### Memory errors on large images
```bash
# Use CPU instead of GPU
python scripts/run_pipeline.py --image big_image.jpg --device cpu
```

### Module import errors
```bash
# Make sure you're in the project root
cd C:\Users\USER\Desktop\glasses_ai
python scripts/run_pipeline.py --image "data/..."
```

---

## Quick Commands Reference

```bash
# Test single image
python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"

# Test your own photo
python scripts/run_pipeline.py --image my_photo.jpg --output my_result.png

# Test batch (create results folder first)
mkdir results
python test_pipeline_batch.py

# Run unit tests
pytest tests/test_pipeline.py -v

# Benchmark performance
python test_pipeline_benchmark.py

# Generate gallery
python test_generate_gallery.py
```

---

That's it! Start with **Option 1: Command-Line Testing** for quick verification, then explore other methods based on your needs.
