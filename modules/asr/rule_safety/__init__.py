"""ASR rule safety. Importing this package does not load the development lab."""

from .runtime import enabled_from_env, inspect, safe_text

__all__ = ["enabled_from_env", "inspect", "safe_text"]
