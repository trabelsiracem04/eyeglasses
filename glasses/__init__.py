"""
Glasses Overlay Package

This package provides functionality to overlay glasses on face images
using eye landmark detection.

Main class: GlassesOverlay
    - Loads glasses metadata from JSON
    - Computes glasses placement and rotation from eye coordinates
    - Overlays glasses with proper alpha blending
"""

from .overlay import GlassesOverlay

__all__ = ['GlassesOverlay']
