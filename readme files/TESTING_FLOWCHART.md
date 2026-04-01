# TESTING FLOWCHART

```
START
  |
  v
Is this your first time?
  |
  +--YES--> python quick_test.py  
  |           (30 seconds)
  |           |
  |           v
  |         Works? --> YES --> Go to "Test Your Photos"
  |           |
  |           NO --> See TROUBLESHOOTING
  |
  +--NO---> What do you want to test?
             |
             +--Test my own photos
             |   |
             |   v
             |   python scripts/run_pipeline.py --image photo.jpg
             |   |
             |   v
             |   Check output PNG --> Done!
             |
             +--Performance/Speed
             |   |
             |   v
             |   python test_pipeline_benchmark.py
             |   |
             |   v
             |   Review console output
             |
             +--Multiple images
             |   |
             |   v
             |   mkdir results
             |   python test_pipeline_batch.py
             |   |
             |   v
             |   Check results/ folder
             |
             +--Comprehensive testing
                 |
                 v
                 pip install pytest
                 pytest tests/test_pipeline.py -v
                 |
                 v
                 All pass? --> Done!
```

---

## DECISION TREE - WHICH TEST TO RUN?

```
What's your goal?
│
├─ "I just want to verify it works"
│  └─→ python quick_test.py
│     (15-20 seconds, minimal output needed)
│
├─ "I want to test on my photo"
│  └─→ python scripts/run_pipeline.py --image my_photo.jpg
│     (1-2 seconds, output image with landmarks)
│
├─ "I want to test multiple photos"
│  └─→ mkdir results && python test_pipeline_batch.py
│     (30-60 seconds, creates results/batch_*.png files)
│
├─ "I want to know how fast it is"
│  └─→ python test_pipeline_benchmark.py
│     (20-60 seconds, shows timing statistics)
│
├─ "I'm debugging/developing"
│  └─→ python test_pipeline_basic.py
│     (5-10 seconds, single image with detailed output)
│
├─ "I want automated testing"
│  └─→ pip install pytest && pytest tests/test_pipeline.py -v
│     (10-20 seconds, comprehensive test suite)
│
└─ "I want visual gallery of results"
   └─→ python test_generate_gallery.py
      (30-60 seconds, creates results/gallery/ folder)
```

---

## QUICK START PATHS

### PATH 1: MINIMAL (30 seconds)
```bash
python quick_test.py
```
✓ Verifies pipeline works
✓ Shows detected landmarks
✓ Creates output image

### PATH 2: TEST YOUR PHOTO (1 minute)
```bash
python scripts/run_pipeline.py --image my_photo.jpg
python scripts/run_pipeline.py --image photo2.jpg
python scripts/run_pipeline.py --image photo3.jpg
```
✓ Tests multiple personal photos
✓ Works on any image
✓ Creates annotated output

### PATH 3: COMPREHENSIVE (5 minutes)
```bash
python quick_test.py                           # Verify
python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"
mkdir results
python test_pipeline_batch.py                  # Multiple images
python test_pipeline_benchmark.py              # Performance
```
✓ Full validation
✓ Performance data
✓ Batch processing verification

### PATH 4: PROFESSIONAL (10 minutes)
```bash
pip install pytest
python quick_test.py
pytest tests/test_pipeline.py -v
python test_pipeline_benchmark.py
python test_generate_gallery.py
```
✓ Unit tests
✓ Benchmarks
✓ Visual gallery
✓ Full coverage

---

## TEST SELECTION MATRIX

| Test | Time | Effort | Output | Best For |
|------|------|--------|--------|----------|
| quick_test.py | 15s | 1 cmd | Console + PNG | First time |
| run_pipeline.py (1 image) | 1s | 1 cmd | PNG | Single photo |
| run_pipeline.py (3 images) | 3s | 3 cmds | 3 PNGs | Multiple photos |
| test_pipeline_batch.py | 30s | 1 cmd | 5 PNGs | Batch processing |
| test_pipeline_benchmark.py | 60s | 1 cmd | Console stats | Performance |
| test_pipeline_basic.py | 10s | 1 cmd | Console + PNG | Simple example |
| test_pipeline_errors.py | 5s | 1 cmd | Console | Error handling |
| pytest | 20s | 1 cmd | Console report | Development |
| test_generate_gallery.py | 60s | 1 cmd | 10 PNGs | Visual inspection |

---

## COMMAND QUICK REFERENCE

```
VERIFY IT WORKS
  python quick_test.py

TEST YOUR PHOTOS
  python scripts/run_pipeline.py --image photo.jpg
  python scripts/run_pipeline.py --image photo.jpg --output result.png
  python scripts/run_pipeline.py --image photo.jpg --device cpu
  python scripts/run_pipeline.py --image photo.jpg --device cuda

TEST DATASET
  python scripts/run_pipeline.py --image "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"

BATCH TEST (5 images)
  mkdir results
  python test_pipeline_batch.py

PERFORMANCE TEST
  python test_pipeline_benchmark.py

ERROR HANDLING TEST
  python test_pipeline_errors.py

UNIT TESTS
  pip install pytest
  pytest tests/test_pipeline.py -v

VISUAL GALLERY
  python test_generate_gallery.py
```

---

## EXPECTED SUCCESS

### ✓ You'll see output like this:

```
============================================================
QUICK PIPELINE TEST
============================================================

[Step 1] Checking files...
  Image:      OK
  Checkpoint: OK

[Step 2] Loading image...
  Shape: (218, 178, 3)

[Step 3] Initializing pipeline...
  Initialization: 0.25s

[Step 4] Running pipeline...
  Inference: 10.700s

[Step 5] Checking results...
  Landmarks shape: (5, 2)
  Coordinates in bounds: OK

[Step 6] Detected landmarks:
  1. L-Eye     : (  80.73,  123.87)
  2. R-Eye     : (  97.69,  124.96)
  3. Nose      : (  85.41,  135.89)
  4. L-Mouth   : (  80.71,  142.61)
  5. R-Mouth   : (  94.84,  143.68)

[Step 7] Creating visualization...
  Saved to: C:\Users\USER\Desktop\glasses_ai\quick_test_result.png

============================================================
SUCCESS - ALL TESTS PASSED!
============================================================
```

### ✓ Output image looks like this:
- Face photograph
- 5 GREEN CIRCLES at landmarks (eyes, nose, mouth)
- LABELS next to each point (L-Eye, R-Eye, Nose, L-Mouth, R-Mouth)
- Clear and readable positioning

---

## TROUBLESHOOTING QUICK GUIDE

| Issue | Quick Fix |
|-------|-----------|
| "No face detected" | Try different image with clear frontal face |
| "Module not found" | cd to project root: `cd C:\Users\USER\Desktop\glasses_ai` |
| "File not found" | Check image path is correct |
| "CUDA out of memory" | Use `--device cpu` |
| Landmarks way off | Verify image is RGB or BGR format |
| Takes 10+ seconds | Normal on CPU. Use `--device cuda` for GPU |

---

## FILES CREATED FOR TESTING

### Core Testing Scripts
- `quick_test.py` - Single command verification
- `scripts/run_pipeline.py` - CLI interface (main entry point)
- `app/pipeline.py` - Pipeline implementation (internal)

### Optional Test Scripts (See TESTING_GUIDE.md)
- `test_pipeline_basic.py` - Simple single-image test
- `test_pipeline_batch.py` - Multiple images
- `test_pipeline_benchmark.py` - Performance metrics
- `test_pipeline_errors.py` - Error handling
- `test_generate_gallery.py` - Visual gallery
- `tests/test_pipeline.py` - Unit tests (pytest)

### Documentation
- `TESTING_GUIDE.md` - Complete guide (14KB)
- `QUICK_TEST_GUIDE.md` - Quick reference (5KB)
- `TEST_SUMMARY.txt` - This summary (8KB)

---

## START HERE

```bash
python quick_test.py
```

That's it. Everything else is optional based on your needs!

After that, test your photos:
```bash
python scripts/run_pipeline.py --image my_photo.jpg
```

Done!

---
