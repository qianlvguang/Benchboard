"""Benchboard — standalone evaluation and recipe accounting package."""

from .io_utils import (
    REPO_ROOT,
    append_jsonl,
    dump_json,
    load_json,
    load_yaml,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    sha256_text,
)

__version__ = "0.1.0"

__all__ = [
    "REPO_ROOT",
    "__version__",
    "append_jsonl",
    "dump_json",
    "load_json",
    "load_yaml",
    "read_jsonl",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
]
