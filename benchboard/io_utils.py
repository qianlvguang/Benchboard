"""Pure-stdlib I/O, hashing, and YAML loading utilities for Benchboard."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[1]

try:
    import yaml as _pyyaml  # type: ignore[import-not-found]
except ImportError:
    _pyyaml = None


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    """Return the hex-encoded SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return the hex-encoded SHA-256 digest of UTF-8 encoded text."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path, chunk_size: int = 65536) -> str:
    """Return the hex-encoded SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# JSON / JSONL
# ---------------------------------------------------------------------------

def load_json(path: str | Path) -> Any:
    """Load and parse a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(path: str | Path, data: Any, indent: int = 2) -> Path:
    """Write data as UTF-8 JSON, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=indent)
        fh.write("\n")
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts, skipping blank lines."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def append_jsonl(path: str | Path, record: dict[str, Any]) -> Path:
    """Append a single JSON object as one line to a UTF-8 JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False))
        fh.write("\n")
    return target


# ---------------------------------------------------------------------------
# Minimal stdlib YAML loader (fallback when PyYAML is not installed)
# ---------------------------------------------------------------------------

def _strip_comment(line: str) -> str:
    """Strip inline `# ...` comments outside single/double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split on `sep` only at top level (outside quotes, `[]`, `{}`)."""
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
                buf.append(ch)
            elif ch in "]}":
                depth -= 1
                buf.append(ch)
            elif ch == sep and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_key_value_sep(text: str) -> int:
    """Return index of `: ` (or trailing `:`) outside quotes and brackets, else -1."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == ":" and depth == 0:
                if idx + 1 == len(text) or text[idx + 1].isspace():
                    return idx
    return -1


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar or inline list/dict."""
    val = raw.strip()
    if val == "" or val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False

    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val[1:-1]
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")

    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_top_level(inner, ",")]

    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_top_level(inner, ","):
            sep_idx = _find_key_value_sep(item)
            if sep_idx == -1:
                raise ValueError(f"Invalid inline mapping entry: {item!r}")
            k = _parse_scalar(item[:sep_idx].strip())
            v = _parse_scalar(item[sep_idx + 1 :].strip())
            out[str(k)] = v
        return out

    # int / float
    try:
        if "_" not in val and "." not in val and "e" not in val.lower():
            return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass

    return val


def _parse_yaml_stdlib(text: str) -> Any:
    """Parse a subset of YAML using pure Python stdlib.

    Supports nested mappings, sequences, comments, booleans, ints, floats,
    nulls, quoted strings, inline `[...]` / `{...}`, and `|` / `|-` literal blocks.
    """
    raw_lines = text.splitlines()
    tokens: list[tuple[int, str, str]] = []  # (indent, content, raw_line)
    for raw in raw_lines:
        cleaned = _strip_comment(raw)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" "), raw))

    if not tokens:
        return None

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return None, idx
        indent, content, _ = tokens[idx]
        if content.startswith("- ") or content == "-":
            return parse_list(idx, indent)
        return parse_dict(idx, indent)

    def collect_literal_block(start_raw_line_idx: int, parent_indent: int, chomp: str) -> tuple[str, int]:
        """Collect raw lines for a `|` or `|-` literal block."""
        block_lines: list[str] = []
        block_indent: int | None = None
        i = start_raw_line_idx + 1
        while i < len(raw_lines):
            raw = raw_lines[i]
            if not raw.strip():
                block_lines.append("")
                i += 1
                continue
            cur_indent = len(raw) - len(raw.lstrip(" "))
            if cur_indent <= parent_indent:
                break
            if block_indent is None:
                block_indent = cur_indent
            block_lines.append(raw[block_indent:] if cur_indent >= block_indent else raw.lstrip(" "))
            i += 1
        while block_lines and block_lines[-1] == "":
            block_lines.pop()
        result = "\n".join(block_lines)
        if chomp != "-":
            result += "\n"
        return result, i

    # Pre-map each token index to its raw_line index for literal blocks.
    raw_indices: list[int] = []
    for raw_idx, raw in enumerate(raw_lines):
        if _strip_comment(raw).strip():
            raw_indices.append(raw_idx)

    def skip_tokens_until_raw(tok_idx: int, target_raw_idx: int) -> int:
        while tok_idx < len(tokens) and raw_indices[tok_idx] < target_raw_idx:
            tok_idx += 1
        return tok_idx

    def parse_list(idx: int, list_indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        while idx < len(tokens):
            indent, content, _ = tokens[idx]
            if indent < list_indent:
                break
            if indent > list_indent:
                raise ValueError(f"Unexpected indentation at line {raw_indices[idx] + 1}: {content!r}")
            if not (content.startswith("- ") or content == "-"):
                break
            rest = content[2:].strip() if content.startswith("- ") else ""
            if rest == "":
                if idx + 1 < len(tokens) and tokens[idx + 1][0] > list_indent:
                    val, idx = parse_block(idx + 1, tokens[idx + 1][0])
                    items.append(val)
                else:
                    items.append(None)
                    idx += 1
            elif rest in ("|", "|-"):
                text_val, next_raw = collect_literal_block(raw_indices[idx], list_indent, rest)
                items.append(text_val)
                idx = skip_tokens_until_raw(idx + 1, next_raw)
            else:
                sep_idx = _find_key_value_sep(rest)
                if sep_idx != -1 and not (rest.startswith("{") and rest.endswith("}")):
                    # Inline dict item starting on the `- key: val` line
                    k = str(_parse_scalar(rest[:sep_idx].strip()))
                    v_str = rest[sep_idx + 1 :].strip()
                    item_indent = list_indent + 2
                    obj: dict[str, Any] = {}
                    if v_str in ("|", "|-"):
                        text_val, next_raw = collect_literal_block(raw_indices[idx], list_indent, v_str)
                        obj[k] = text_val
                        idx = skip_tokens_until_raw(idx + 1, next_raw)
                    elif v_str == "":
                        if idx + 1 < len(tokens) and tokens[idx + 1][0] > item_indent - 1:
                            # Could be a nested dict or list
                            next_indent = tokens[idx + 1][0]
                            val, idx = parse_block(idx + 1, next_indent)
                            obj[k] = val
                        else:
                            obj[k] = None
                            idx += 1
                    else:
                        obj[k] = _parse_scalar(v_str)
                        idx += 1
                    # Parse any remaining keys belonging to this list-item mapping
                    if idx < len(tokens) and tokens[idx][0] >= item_indent:
                        sub_indent = tokens[idx][0]
                        if not (tokens[idx][1].startswith("- ") or tokens[idx][1] == "-"):
                            rest_dict, idx = parse_dict(idx, sub_indent)
                            obj.update(rest_dict)
                    items.append(obj)
                else:
                    items.append(_parse_scalar(rest))
                    idx += 1
        return items, idx

    def parse_dict(idx: int, dict_indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            indent, content, _ = tokens[idx]
            if indent < dict_indent:
                break
            if indent > dict_indent:
                raise ValueError(f"Unexpected indentation at line {raw_indices[idx] + 1}: {content!r}")
            if content.startswith("- ") or content == "-":
                break
            sep_idx = _find_key_value_sep(content)
            if sep_idx == -1:
                raise ValueError(f"Expected key: value at line {raw_indices[idx] + 1}: {content!r}")
            key = str(_parse_scalar(content[:sep_idx].strip()))
            v_str = content[sep_idx + 1 :].strip()
            if v_str in ("|", "|-"):
                text_val, next_raw = collect_literal_block(raw_indices[idx], dict_indent, v_str)
                mapping[key] = text_val
                idx = skip_tokens_until_raw(idx + 1, next_raw)
            elif v_str == "":
                if idx + 1 < len(tokens) and tokens[idx + 1][0] > dict_indent:
                    val, idx = parse_block(idx + 1, tokens[idx + 1][0])
                    mapping[key] = val
                elif idx + 1 < len(tokens) and tokens[idx + 1][0] == dict_indent and (
                    tokens[idx + 1][1].startswith("- ") or tokens[idx + 1][1] == "-"
                ):
                    val, idx = parse_list(idx + 1, dict_indent)
                    mapping[key] = val
                else:
                    mapping[key] = None
                    idx += 1
            else:
                mapping[key] = _parse_scalar(v_str)
                idx += 1
        return mapping, idx

    result, _ = parse_block(0, tokens[0][0])
    return result


def load_yaml(path: str | Path) -> Any:
    """Load a YAML file using PyYAML if available, otherwise the stdlib fallback."""
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if _pyyaml is not None:
        return _pyyaml.safe_load(text)
    return _parse_yaml_stdlib(text)
