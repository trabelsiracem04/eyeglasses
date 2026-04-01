from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

try:
    from facenet_pytorch import MTCNN
except Exception:
    MTCNN = None


class FaceDetector:
    """Face detector with MTCNN primary backend and OpenCV fallback."""

    def __init__(self, device: str = "cpu") -> None:
        self.mtcnn = MTCNN(keep_all=False, device=device) if MTCNN is not None else None
        self.cascade = None

        if self.mtcnn is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.cascade = cv2.CascadeClassifier(cascade_path)
            if self.cascade.empty():
                raise RuntimeError("Failed to load OpenCV Haar cascade for face detection")

    def detect(
        self, image: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """
        Detect and crop the first face in an RGB image.

        Args:
            image: Input image as a NumPy array in RGB format.

        Returns:
            (face, bbox)
            - face: Cropped face image, or None if no face detected.
            - bbox: (x1, y1, x2, y2), or None if no face detected.
        """
        if image is None or image.ndim < 2:
            return None, None

        if self.mtcnn is not None:
            boxes, _ = self.mtcnn.detect(image)

            if boxes is None or len(boxes) == 0:
                return None, None

            x1, y1, x2, y2 = boxes[0]
        else:
            gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            faces = self.cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40),
            )

            if len(faces) == 0:
                return None, None

            # Pick the largest face candidate for stable single-face behavior.
            x, y, w_box, h_box = max(faces, key=lambda f: f[2] * f[3])
            x1, y1, x2, y2 = x, y, x + w_box, y + h_box

        h, w = image.shape[:2]
        x1 = max(0, min(int(x1), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        x2 = max(0, min(int(x2), w))
        y2 = max(0, min(int(y2), h))

        if x2 <= x1 or y2 <= y1:
            return None, None

        face = image[y1:y2, x1:x2]
        return face, (x1, y1, x2, y2)
