import argparse
import sys
from pathlib import Path

import cv2
import torch

# Add project root to import path when running from scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from face_detection.face_detector import FaceDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Test FaceDetector on one image")
    parser.add_argument("--image", type=str, default="test.jpg", help="Path to input image")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = FaceDetector(device=device)

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        print(f"Failed to load image: {args.image}")
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    face, bbox = detector.detect(image_rgb)

    if face is None or bbox is None:
        print("No face detected")
        return

    print(f"Bounding box: {bbox}")
    print(f"Cropped face shape: {face.shape}")

    x1, y1, x2, y2 = bbox
    image_with_box_rgb = image_rgb.copy()
    cv2.rectangle(image_with_box_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

    image_with_box_bgr = cv2.cvtColor(image_with_box_rgb, cv2.COLOR_RGB2BGR)
    face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)

    cv2.imshow("Detected Face", image_with_box_bgr)
    cv2.imshow("Cropped Face", face_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
