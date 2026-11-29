"""
vision/__init__.py — Clinical Vision Engine Package
=====================================================
Exposes the single public entry point: run_vision_engine().
"""
from .vision_engine import run_vision_engine  # noqa: F401

__all__ = ["run_vision_engine"]
