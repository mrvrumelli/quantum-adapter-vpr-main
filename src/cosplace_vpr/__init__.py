"""Frozen SF-XL CosPlace descriptors."""

from .cache import DescriptorCache, extract_cached
from .extractor import CosPlaceExtractor, preprocess

__all__ = ["CosPlaceExtractor", "DescriptorCache", "extract_cached", "preprocess"]
