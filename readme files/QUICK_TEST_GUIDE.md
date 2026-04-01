# Quick Testing Reference

## 30-Second Test

```bash
# Run this one command to verify everything works
python quick_test.py
```

✅ **Expected output**: Green circles on face marking 5 landmarks

---

## Command-Line Testing (CLI)

### Test on CelebA dataset
```bash
python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"
```

### Test on your photo
```bash
python scripts/run_pipeline.py --image path/to/your/photo.jpg --output result.png
```

### Test on GPU
```bash
python scripts/run_pipeline.py --image photo.jpg --device cuda
```

### Test on CPU
```bash
python scripts/run_pipeline.py --image photo.jpg --device cpu
```

---

## Python Testing (Script-Based)

### Minimal example
```python
import cv2
from app.pipeline import GlassesPipeline

# Load image
image_bgr = cv2.imread("photo.jpg")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# Run pipeline
pipeline = GlassesPipeline("checkpoints/best_model.pth")
landmarks = pipeline.run(image_rgb)

# Print results
if landmarks is not None:
    for i, (x, y) in enumerate(landmarks):
        print(f"Landmark {i}: ({x:.1f}, {y:.1f})")
    
    # Save visualization
    pipeline.visualize(image_rgb, landmarks, output_path="result.png")
```

### Batch test (multiple images)
```bash
python test_pipeline_batch.py
```

### Performance benchmark
```bash
python test_pipeline_benchmark.py
```

### Error handling test
```bash
python test_pipeline_errors.py
```

---

## Files to Run Tests

| File | Purpose | Speed | Effort |
|------|---------|-------|--------|
| `quick_test.py` | Full pipeline check | 10s | 1 cmd |
| `scripts/run_pipeline.py` | CLI inference | 1-2s per image | CLI args |
| `test_pipeline_batch.py` | Batch processing | 10-30s for 5 imgs | 1 cmd |
| `test_pipeline_benchmark.py` | Performance metrics | 20-60s | 1 cmd |
| `test_pipeline_basic.py` | Minimal test | 5-10s | 1 cmd |
| `TESTING_GUIDE.md` | Complete guide | - | Reference |

---

## What to Check

✅ **Success Indicators**:
- No errors in console output
- Landmarks detected on face
- Green circles at correct positions
- Coordinates printed are reasonable (0-image width/height)
- Output PNG created successfully

❌ **Failure Indicators**:
- "No face detected" message
- Landmarks way off the face
- Out of bounds coordinates
- Image file not found errors
- Model loading errors

---

## Output Examples

### Console Output (Good)
```
[OK] Image loaded: (218, 178, 3)
[OK] Landmarks detected!

Detected Landmarks:
  L-Eye     : (  80.73,  123.87)
  R-Eye     : (  97.69,  124.96)
  Nose      : (  85.41,  135.89)
  L-Mouth   : (  80.71,  142.61)
  R-Mouth   : (  94.84,  143.68)
```

### Output Image
- Face with 5 green circles marking eye, nose, mouth positions
- Labels next to each point
- Clear, readable landmarks

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "No face detected" | Try image with clear frontal face |
| "Module not found" | Run from project root: `cd C:\Users\USER\Desktop\glasses_ai` |
| "File not found" | Check image path is correct and file exists |
| "CUDA out of memory" | Use `--device cpu` instead |
| "Landmarks off face" | Verify image is RGB not BGR (auto-convert should work) |

---

## Quick Workflow

1. **First time**: Run `python quick_test.py`
2. **Your photos**: `python scripts/run_pipeline.py --image photo.jpg`
3. **Batch test**: `python test_pipeline_batch.py`
4. **Benchmark**: `python test_pipeline_benchmark.py`
5. **Debug issues**: Check `TESTING_GUIDE.md` for detailed troubleshooting

---

## Key Files Created

```
✅ TESTING INFRASTRUCTURE
├── quick_test.py                  # Fastest test (run this first!)
├── TESTING_GUIDE.md              # Complete testing documentation
├── scripts/run_pipeline.py        # CLI interface for inference
├── app/pipeline.py               # Main pipeline class
│
✅ AVAILABLE (in TESTING_GUIDE.md)
├── test_pipeline_basic.py        # Simple example
├── test_pipeline_batch.py        # Multiple images
├── test_pipeline_benchmark.py    # Performance metrics
├── test_pipeline_errors.py       # Error handling
└── tests/test_pipeline.py        # Unit tests (pytest)
```

---

## Commands Cheat Sheet

```bash
# QUICK TEST (run this first)
python quick_test.py

# TEST YOUR PHOTO
python scripts/run_pipeline.py --image my_photo.jpg --output result.png

# TEST DATASET
python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"

# BATCH TEST
mkdir results
python test_pipeline_batch.py

# BENCHMARK
python test_pipeline_benchmark.py

# UNIT TESTS
pip install pytest
pytest tests/test_pipeline.py -v
```

---

## Performance Expectations

| Metric | CPU | GPU |
|--------|-----|-----|
| Init time | 0.3s | 0.5s |
| Per image | 0.5-1.0s | 0.05-0.2s |
| Detection rate | ~95% | ~95% |
| Memory | ~500MB | ~2GB |

---

That's it! Start with `quick_test.py`, then explore other test methods.
