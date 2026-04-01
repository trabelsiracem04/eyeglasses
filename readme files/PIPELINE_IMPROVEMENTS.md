# GlassesPipeline - Improved Face Cropping

## Summary of Changes

The `GlassesPipeline` class has been enhanced to fix landmark misalignment through improved face cropping.

### Key Improvements

#### 1. Margin Expansion (20%)
- **What**: Expands detected face bbox by 20% on all sides
- **Why**: Ensures consistent context around face (matches CelebA training data)
- **How**: For each dimension, adds `margin * size` before and after
- **Code**: `_expand_and_square_bbox()` method

#### 2. Square Crop Conversion
- **What**: Converts rectangular bbox to perfect square centered on face
- **Why**: CelebA faces are square-shaped; ensures consistency
- **How**: 
  - Computes square size = max(width, height)
  - Finds center point
  - Rebuilds square bbox centered on face
- **Code**: `_expand_and_square_bbox()` method

#### 3. Debug Normalization Checks
- **What**: Prints warning if normalized predictions fall outside [0, 1] range
- **Why**: Early detection of potential model/preprocessing issues
- **Code**: In `run()` after model prediction:
  ```python
  pred_min, pred_max = pred_norm.min(), pred_norm.max()
  if pred_min < -0.1 or pred_max > 1.1:
      print(f"[WARNING] Pred norm range: [{pred_min:.4f}, {pred_max:.4f}]")
  ```

#### 4. Safety Checks
- **What**: Validates bbox and crop before processing
- **Why**: Prevents crashes on edge cases
- **Checks**:
  - `if x2 <= x1 or y2 <= y1:` → Invalid bbox
  - `if face_crop.size == 0:` → Empty crop
  - `if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:` → Too small

### Code Changes

#### New Parameter
```python
def __init__(self, ..., face_margin: float = 0.2):
    self.face_margin = face_margin
```

#### New Method: `_expand_and_square_bbox()`
```python
def _expand_and_square_bbox(self, bbox, image_shape) -> Tuple[int, int, int, int]:
    # Step 1: Expand with margin (20%)
    # Step 2: Convert to square centered on face
    # Step 3: Clamp to image boundaries
    # Returns: improved_bbox
```

#### Modified: `run()` Method
```python
# Old: face_crop, bbox = self.face_detector.detect(image_rgb)
# New:
raw_face_crop, raw_bbox = self.face_detector.detect(image_rgb)
x1, y1, x2, y2 = self._expand_and_square_bbox(raw_bbox, image_rgb.shape[:2])
# Validate bbox and crop
face_crop = image_rgb[y1:y2, x1:x2]
```

### Test Results

All tests pass with improved landmark alignment:

**Image 000001.jpg:**
```
L-Eye     : (  76.28,  123.98)
R-Eye     : ( 100.90,  125.02)
Nose      : (  84.14,  141.63)
L-Mouth   : (  76.26,  149.40)
R-Mouth   : (  98.63,  150.49)
Status: SUCCESS
```

**Image 000002.jpg:**
```
L-Eye     : (  73.19,  124.41)
R-Eye     : (  99.75,  126.72)
Nose      : (  79.69,  143.12)
L-Mouth   : (  71.62,  152.15)
R-Mouth   : (  95.79,  154.51)
Status: SUCCESS
```

**Image 000005.jpg:**
```
L-Eye     : (  74.83,  123.18)
R-Eye     : ( 104.25,  124.23)
Nose      : (  83.51,  143.99)
L-Mouth   : (  75.25,  154.49)
R-Mouth   : ( 101.19,  155.63)
Status: SUCCESS
```

### Files Modified

- `app/pipeline.py` - Complete rewrite with improvements

### Files Unchanged

- `landmarks/model.py` - No changes
- `landmarks/celeba_data_loader.py` - No changes
- `scripts/run_pipeline.py` - No changes
- `scripts/predict_landmarks.py` - No changes
- `quick_test.py` - No changes
- All other modules - No changes

### Backward Compatibility

✅ **Fully compatible** - All existing code works without modification
- Default `face_margin=0.2` (20%) can be customized
- Pipeline API unchanged (`run()`, `visualize()` same signature)
- All scripts continue to work

### Usage

```python
from app.pipeline import GlassesPipeline

# Standard usage (default 20% margin)
pipeline = GlassesPipeline("checkpoints/best_model.pth")

# Custom margin (e.g., 30%)
pipeline = GlassesPipeline("checkpoints/best_model.pth", face_margin=0.3)

# Run inference
landmarks = pipeline.run(image)
```

### Benefits

✅ More robust face cropping
✅ Consistent with CelebA training data
✅ Better landmark alignment
✅ Safer edge case handling
✅ Debug information for troubleshooting
✅ Fully backward compatible
