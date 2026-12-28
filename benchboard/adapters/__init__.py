"""Lightweight Hugging Face dataset adapters for Benchboard."""

from benchboard.adapters.base import BaseAdapter
from benchboard.adapters.include_44 import Include44Adapter
from benchboard.adapters.json_schema_bench import JsonSchemaBenchAdapter
from benchboard.adapters.kaleidoscope import KaleidoscopeAdapter
from benchboard.adapters.mmlu_prox import MMLUProXAdapter

__all__ = [
    "BaseAdapter",
    "MMLUProXAdapter",
    "Include44Adapter",
    "KaleidoscopeAdapter",
    "JsonSchemaBenchAdapter",
]
