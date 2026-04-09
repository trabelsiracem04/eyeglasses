#!/usr/bin/env python3
"""
Testing Scripts README

Three scripts for testing different pipeline stages:

1. test_landmarks_only.py
   - Input: User photo
   - Process: Face detection → Crop → Landmark detection
   - Output: Landmarks visualization + coordinates
   
2. test_landmarks_with_detection.py
   - Input: User photo
   - Process: Face detection → Landmark detection
   - Output: Landmarks visualization + coordinates
   
3. test_glasses_on_photo.py
   - Input: User photo
   - Process: Face detection → Landmarks → Glasses overlay
   - Output: Photo with eyeglasses + grid comparison

All outputs saved to: testing_output/

Usage:
    python testing/test_landmarks_only.py my_photo.jpg
    python testing/test_landmarks_with_detection.py my_photo.jpg
    python testing/test_glasses_on_photo.py my_photo.jpg

Results in testing_output/ folder
"""
