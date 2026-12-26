"""Resident GLM-5.4 worker using the vLLM-Ascend engine."""

from .engine import GLM54Worker, create

__all__ = ["GLM54Worker", "create"]
