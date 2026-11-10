"""ASR rule safety. Importing this package does not load the development lab."""

from .runtime import inspect, safe_text

__all__ = ["inspect", "safe_text"]
