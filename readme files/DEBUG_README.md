# Facial Landmark Detection Debugger

**Comprehensive debugging tool for testing the facial landmark detection pipeline with detailed output and strategy comparison.**

## Features

✓ **Two-Strategy Comparison**
  - Strategy A: Full image inference (no face detection)
  - Strategy B: Face detection → crop → inference

✓ **Detailed Debug Output**
  - Preprocessing info (letterbox, padding, scaling)
  - Tensor shapes and value ranges
  - Inference timing
  - Landmark coordinates validation

✓ **Visual Comparison**
  - Green dots: Strategy A results
  - Cyan dots: Strategy B results
  - Red box: Detected face region
  - Legend showing all elements

✓ **Automatic Quality Assessment**
  - Compares landmarks from both strategies
  - Reports L2 distance between strategies
  - Verdicts: EXCELLENT, GOOD, or POOR reliability

## Installation

No additional installation needed! Uses existing project files:
- `app/pipeline.py` - Main pipeline
- `face_detection/face_detector.py` - MTCNN face detection
- `landmarks/model.py` - ResNet18 landmark model
- `utils/visualization.py` - Visualization utilities

## Quick Start

### Simplest Usage
```bash
python debug_landmark_detection.py --image your_photo.jpg
```

This will:
1. Load your photo
2. Test Strategy A (full image)
3. Test Strategy B (face crop)
4. Compare results
5. Save visualization to `debug_result.png`

### With Custom Output
```bash
python debug_landmark_detection.py --image photo.jpg --output my_results.png
```

### Test Only One Strategy
```bash
# Full image only (no face detection)
python debug_landmark_detection.py --image photo.jpg --strategy a

# Face crop only (requires face detection)
python debug_landmark_detection.py --image photo.jpg --strategy b
```

### Force GPU or CPU
```bash
python debug_landmark_detection.py --image photo.jpg --device cuda
python debug_landmark_detection.py --image photo.jpg --device cpu
```

## Usage Examples

### Example 1: Basic Testing
```bash
python debug_landmark_detection.py --image selfie.jpg
```

Output:
- Terminal shows detailed debug info
- Saves visualization to `debug_result.png`
- Reports on strategy agreement

### Example 2: Batch Testing
```bash
python debug_landmark_detection.py --image photo1.jpg --output photo1_debug.png
python debug_landmark_detection.py --image photo2.jpg --output photo2_debug.png
python debug_landmark_detection.py --image photo3.jpg --output photo3_debug.png
```

### Example 3: Troubleshooting
If face detection fails:
```bash
# Try full image approach instead
python debug_landmark_detection.py --image photo.jpg --strategy a
```

If results look off:
```bash
# Try with more margin around face
python debug_landmark_detection.py --image photo.jpg --face-margin 0.3
```

## Command Line Arguments

```
--image PATH              Path to input image (required)
--output PATH             Where to save visualization (default: debug_result.png)
--checkpoint PATH         Model checkpoint path (default: checkpoints/best_model.pth)
--device cpu|cuda         Force device (default: auto-detect)
--target-size INT         Model input size in pixels (default: 224)
--face-margin FLOAT       Face bbox margin ratio (default: 0.2 = 20%)
--strategy all|a|b        Which strategies to run (default: all)
```

## Output Interpretation

### Debug Report Structure

```
FACIAL LANDMARK DETECTION - COMPREHENSIVE DEBUG REPORT
======================================================================

[IMAGE INFO]
- Dimensions, data type, file info

[STRATEGY A: FULL IMAGE INFERENCE]
- Image preprocessing (letterbox, padding)
- Model inference (tensor shapes, ranges, timing)
- 5 landmarks with [OK] or [OUT OF BOUNDS] status

[STRATEGY B: FACE DETECTION + CROP + INFERENCE]
- Face detection results
- Bbox expansion and square conversion
- Face cropping
- Preprocessing (letterbox, padding)
- Model inference
- 5 landmarks mapped back to original coordinates

[STRATEGY COMPARISON]
- L2 distance for each landmark
- [AGREE] if < 10px, [DIFFER] if >= 10px
- Verdict: EXCELLENT, GOOD, or POOR

[VISUALIZATION]
- Output image with landmarks drawn
- Green dots from Strategy A
- Cyan dots from Strategy B
- Red box showing face region
```

### Understanding the Verdict

**EXCELLENT** (avg distance < 5px)
- Strategies almost perfectly agree
- Landmarks are very reliable
- Safe to use for any application

**GOOD** (avg distance < 15px)
- Strategies generally agree
- Some variation but acceptable
- Safe for most applications

**POOR** (avg distance >= 15px)
- Strategies differ significantly
- Investigate preprocessing
- May need model retraining or parameter tuning

## Common Scenarios

### Scenario 1: Face Detection Fails
```
[Step 1] Face detection (MTCNN):
  [ERROR] No face detected!
```

**Solution:**
- Try `--strategy a` to test full image approach
- Check if face is clearly visible
- Try different image angles or lighting

### Scenario 2: Landmarks Out of Bounds
```
  1. L-Eye     : (  70.02,  110.19)  [OUT OF BOUNDS]
```

**Solution:**
- Image cropping issue
- Check "Tensor range" - should be [0.0, 1.0]
- Verify image dimensions are correct

### Scenario 3: Large Strategy Differences
```
Average distance: 45.23px
Verdict: [POOR] POOR AGREEMENT - Landmarks may be unreliable
```

**Solution:**
- Try different `--face-margin` value
- Check preprocessing steps
- Verify model checkpoint is correct
- May need to retrain model

### Scenario 4: Slow Inference
```
Inference time: 45.3s
```

**Solution:**
- Use `--device cuda` if GPU available
- Inference should be ~0.1s on GPU, ~1-2s on CPU
- Check system resources

## Debugging Tips

### Check Tensor Ranges
Good:
```
Tensor range: [0.000000, 1.000000]  ← normalized correctly
Output range: [0.407256, 0.702591]  ← reasonable predictions
```

Bad:
```
Tensor range: [0.000000, 255.000000]  ← NOT normalized!
Output range: [-1.234, 2.456]  ← outside [0, 1] range!
```

### Check Preprocessing
- Scale factor should be 0.5 - 2.0
- Large padding means face is very small
- Check if face_margin affects results

### Compare Visualization
- Green and cyan dots should be close together
- Red box should enclose face
- All landmarks should be on face features

## Advanced Usage

### Custom Parameters
```bash
python debug_landmark_detection.py \
  --image photo.jpg \
  --output results.png \
  --device cuda \
  --target-size 256 \
  --face-margin 0.3 \
  --strategy all
```

### Integration with Other Scripts
```python
from debug_landmark_detection import LandmarkDebugger

debugger = LandmarkDebugger(
    model_checkpoint="checkpoints/best_model.pth",
    device="cuda",
    target_size=224,
    face_margin=0.2
)

# Run full debug on image
debugger.run_full_debug(
    image_path="photo.jpg",
    output_path="debug.png",
    strategy="all"
)
```

## File Organization

```
glasses_ai/
├── debug_landmark_detection.py      ← Main script (this file)
├── DEBUG_EXAMPLES.py                ← Example commands
├── DEBUG_GUIDE.sh                   ← Quick reference guide
├── app/
│   └── pipeline.py                  ← GlassesPipeline
├── face_detection/
│   └── face_detector.py             ← MTCNN wrapper
├── landmarks/
│   └── model.py                     ← ResNet18 model
├── checkpoints/
│   └── best_model.pth               ← Trained weights
└── utils/
    └── visualization.py             ← Drawing utilities
```

## Performance

Typical timing (on CPU):
- Full image inference: ~16-20s
- Face crop inference: ~16-20s
- Total including preprocessing: ~17-21s

On GPU (CUDA):
- Full image inference: ~0.1-0.2s
- Face crop inference: ~0.1-0.2s
- Total: ~0.2-0.4s

## Troubleshooting

**Q: "No face detected"**
A: Try `--strategy a` or check if face is clearly visible

**Q: Landmarks look wrong**
A: Compare visualization with visual inspection, check tensor ranges

**Q: Script is very slow**
A: Use `--device cuda` if GPU available, or reduce `--target-size`

**Q: Different results each time?**
A: Model is stochastic (dropout layers), this is normal

**Q: How to use results?**
A: Use returned (5, 2) array of landmark coordinates for glasses overlay

## Next Steps

After debugging:
1. Verify landmarks in visualization look correct
2. Use coordinates for glasses try-on application
3. Adjust parameters if needed
4. Consider retraining if accuracy is insufficient

## Related Scripts

- `scripts/run_pipeline.py` - Simple inference (no detailed debug)
- `quick_test.py` - Basic 30-second test
- `landmarks/test_marks.py` - Model evaluation on dataset

## Support

For issues:
1. Check debug output for errors
2. Verify image file exists and is readable
3. Ensure checkpoint file is valid
4. Check tensor ranges for anomalies
5. Compare Strategy A vs B results

---

**Happy debugging!** 🎯
