"""Batch detection of account sharing and multi-accounting from RBA login logs."""

from .features import build_features
from .model import AccountSharingDetector, DetectionResult

__all__ = ["AccountSharingDetector", "DetectionResult", "build_features"]
