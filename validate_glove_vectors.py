"""Validate native GloVe text vectors and write a structured run manifest.

Supports two CLI modes:
1. Default validation mode: streams ``vectors.txt`` or ``vectors.txt.gz``,
   verifies header ``<N> <D>``, exact row alignment against ``vocab.txt``,
   the trailing ``<unk>`` row produced by ``stanfordnlp/GloVe`` (``use_unk_vec=1``),
   strict UTF-8 decoding, finite ``float32`` values, non-zero/non-constant rows,
   cased + punctuation token presence, optional ``gensim`` loading, loss-log
   parsing, SHA-256 digests, and writes an atomic ``manifest.json``.
2. ``--update-sacct`` mode: attaches ``sacct`` resource accounting fields to an
   existing ``manifest.json`` atomically after job completion.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from typing import TextIO

from gensim.models import KeyedVectors
import numpy as np

logger = logging.getLogger(__name__)

_CHUNK_ROWS = 10_000
_HASH_CHUNK_BYTES = 8 * 1024 * 1024
_ITER_COST_RE = re.compile(r"iter:\s*(\d+),\s*cost:\s*([0-9eE.+\-]+)")
_PUNCTUATION_CANDIDATES = (",", ".", "'", ";", ":", "(", ")", "!", "?")
_SAMPLE_CASED_LIMIT = 10


class GloveValidationError(RuntimeError):
  """Raised when GloVe vectors, logs, or metadata fail integrity checks."""


def _open_text(path: Path) -> TextIO:
  """Open a plain-text or gzip-compressed UTF-8 file strictly."""
  if path.suffix == ".gz":
    return gzip.open(path, mode="rt", encoding="utf-8", errors="strict")
  return path.open(mode="r", encoding="utf-8", errors="strict")


def _sha256_file(path: Path) -> tuple[str, int]:
  """Compute SHA-256 hex digest and byte size using streaming reads."""
  digest = hashlib.sha256()
  total_bytes = 0
  with path.open("rb") as handle:
    while chunk := handle.read(_HASH_CHUNK_BYTES):
      digest.update(chunk)
      total_bytes += len(chunk)
  return digest.hexdigest(), total_bytes


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
  """Write JSON atomically via a same-directory temp file and rename."""
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_name = tempfile.mkstemp(
    prefix=f".{path.name}.",
    suffix=".tmp",
    dir=path.parent,
  )
  tmp_path = Path(tmp_name)
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
      json.dump(payload, handle, indent=2, ensure_ascii=False)
      handle.write("\n")
    os.replace(tmp_path, path)
  except BaseException:
    tmp_path.unlink(missing_ok=True)
    raise


def _load_vocab_tokens(vocab_path: Path) -> list[str]:
  """Read tokens in exact order from a GloVe ``vocab.txt`` file."""
  tokens: list[str] = []
  with vocab_path.open("r", encoding="utf-8", errors="strict") as handle:
    for line_num, raw_line in enumerate(handle, start=1):
      parts = raw_line.strip().split()
      if len(parts) != 2:
        raise GloveValidationError(
          f"Malformed vocab line {line_num} in {vocab_path}: {raw_line!r}"
        )
      tokens.append(parts[0])
  if not tokens:
    raise GloveValidationError(f"Empty vocab file: {vocab_path}")
  return tokens


def _flush_chunk(
  rows: list[list[str]],
  expected_dim: int,
  stats: dict[str, float | int],
) -> None:
  """Validate one chunk of string-encoded vector rows and update accumulators."""
  if not rows:
    return
  try:
    arr = np.asarray(rows, dtype=np.float32)
  except ValueError as exc:
    raise GloveValidationError(f"Failed parsing float32 vector chunk: {exc}") from exc

  if arr.shape != (len(rows), expected_dim):
    raise GloveValidationError(
      f"Unexpected vector chunk shape {arr.shape}; expected "
      f"({len(rows)}, {expected_dim})"
    )

  finite_mask = np.isfinite(arr)
  non_finite_in_chunk = int(arr.size - int(finite_mask.sum()))
  stats["non_finite_count"] += non_finite_in_chunk
  if non_finite_in_chunk > 0:
    raise GloveValidationError(
      f"Detected {non_finite_in_chunk} non-finite float32 values in chunk"
    )

  zero_count = int(np.all(arr == 0.0, axis=1).sum())
  constant_count = int(np.all(arr == arr[:, :1], axis=1).sum())
  stats["zero_vector_count"] += zero_count
  stats["constant_vector_count"] += constant_count

  chunk_min = float(arr.min())
  chunk_max = float(arr.max())
  if chunk_min < stats["min_value"]:
    stats["min_value"] = chunk_min
  if chunk_max > stats["max_value"]:
    stats["max_value"] = chunk_max

  norms = np.linalg.norm(arr.astype(np.float64), axis=1)
  norm_min = float(norms.min())
  norm_max = float(norms.max())
  if norm_min < stats["min_l2_norm"]:
    stats["min_l2_norm"] = norm_min
  if norm_max > stats["max_l2_norm"]:
    stats["max_l2_norm"] = norm_max
  stats["sum_l2_norm"] += float(norms.sum())
  stats["norm_row_count"] += int(norms.shape[0])


def _validate_vectors_stream(
  vectors_path: Path,
  expected_dim: int,
  vocab_tokens: list[str] | None,
) -> dict[str, object]:
  """Stream-validate a GloVe word2vec-format text file."""
  stats: dict[str, float | int] = {
    "non_finite_count": 0,
    "zero_vector_count": 0,
    "constant_vector_count": 0,
    "min_value": math.inf,
    "max_value": -math.inf,
    "min_l2_norm": math.inf,
    "max_l2_norm": 0.0,
    "sum_l2_norm": 0.0,
    "norm_row_count": 0,
  }
  chunk: list[list[str]] = []
  vocab_rows = 0
  total_data_rows = 0
  has_unk_row = False
  unk_l2_norm: float | None = None
  cased_token_count = 0
  sample_cased_tokens: list[str] = []
  punct_found: set[str] = set()
  punct_set = set(_PUNCTUATION_CANDIDATES)

  with _open_text(vectors_path) as handle:
    header_line = handle.readline()
    if not header_line:
      raise GloveValidationError(f"Empty vectors file: {vectors_path}")
    header_parts = header_line.strip().split()
    if len(header_parts) != 2:
      raise GloveValidationError(
        f"Header must be '<vocab_size> <dim>', got {header_line!r}"
      )
    try:
      header_vocab_size = int(header_parts[0])
      header_dim = int(header_parts[1])
    except ValueError as exc:
      raise GloveValidationError(f"Non-integer header fields: {header_line!r}") from exc

    if header_vocab_size <= 0:
      raise GloveValidationError(
        f"Header vocab_size must be positive, got {header_vocab_size}"
      )
    if header_dim != expected_dim:
      raise GloveValidationError(f"Header dim {header_dim} != expected {expected_dim}")
    if vocab_tokens is not None and len(vocab_tokens) != header_vocab_size:
      raise GloveValidationError(
        f"vocab.txt line count {len(vocab_tokens)} != header vocab_size "
        f"{header_vocab_size}"
      )

    for raw_line in handle:
      parts = raw_line.rstrip("\r\n").split(" ")
      if len(parts) != expected_dim + 1 or not parts[0]:
        raise GloveValidationError(
          f"Malformed row {total_data_rows + 1}: expected "
          f"{expected_dim + 1} space-separated fields, got {len(parts)}"
        )
      token = parts[0]
      values = parts[1:]

      if total_data_rows < header_vocab_size:
        if vocab_tokens is not None and token != vocab_tokens[total_data_rows]:
          raise GloveValidationError(
            f"Token mismatch at row {total_data_rows}: "
            f"got {token!r}, expected {vocab_tokens[total_data_rows]!r}"
          )
        vocab_rows += 1
        if any(ch.isupper() for ch in token):
          cased_token_count += 1
          if len(sample_cased_tokens) < _SAMPLE_CASED_LIMIT:
            sample_cased_tokens.append(token)
        if token in punct_set:
          punct_found.add(token)
        chunk.append(values)
        if len(chunk) >= _CHUNK_ROWS:
          _flush_chunk(chunk, expected_dim, stats)
          chunk.clear()
      elif total_data_rows == header_vocab_size:
        if token != "<unk>":
          raise GloveValidationError(
            f"Expected trailing '<unk>' row at index {total_data_rows}, got {token!r}"
          )
        _flush_chunk(chunk, expected_dim, stats)
        chunk.clear()
        unk_arr = np.asarray(values, dtype=np.float32)
        if not bool(np.isfinite(unk_arr).all()):
          raise GloveValidationError("Trailing '<unk>' vector is non-finite")
        if bool(np.all(unk_arr == 0.0)):
          raise GloveValidationError("Trailing '<unk>' vector is all zeros")
        if bool(np.all(unk_arr == unk_arr[0])):
          raise GloveValidationError("Trailing '<unk>' vector is constant")
        unk_l2_norm = float(np.linalg.norm(unk_arr.astype(np.float64)))
        has_unk_row = True
      else:
        raise GloveValidationError(
          f"Unexpected extra row beyond header vocab_size + 1: index {total_data_rows}"
        )
      total_data_rows += 1

  if chunk:
    _flush_chunk(chunk, expected_dim, stats)
    chunk.clear()

  if vocab_rows != header_vocab_size:
    raise GloveValidationError(
      f"Vocab row count {vocab_rows} != header {header_vocab_size}"
    )
  if not has_unk_row:
    raise GloveValidationError(
      f"Missing trailing '<unk>' row in {vectors_path} (expected "
      f"{header_vocab_size + 1} data rows, got {total_data_rows})"
    )
  if total_data_rows != header_vocab_size + 1:
    raise GloveValidationError(
      f"Total data rows {total_data_rows} != header + 1 ({header_vocab_size + 1})"
    )
  if stats["zero_vector_count"] > 0:
    raise GloveValidationError(
      f"Detected {stats['zero_vector_count']} all-zero vocab vectors"
    )
  if stats["constant_vector_count"] > 0:
    raise GloveValidationError(
      f"Detected {stats['constant_vector_count']} constant vocab vectors"
    )
  if cased_token_count == 0:
    raise GloveValidationError("No cased (uppercase-containing) tokens found")
  if not punct_found:
    raise GloveValidationError("No standard punctuation tokens found")

  norm_count = int(stats["norm_row_count"])
  mean_l2_norm = float(stats["sum_l2_norm"]) / norm_count if norm_count else 0.0
  punctuation_present = [tok for tok in _PUNCTUATION_CANDIDATES if tok in punct_found]

  return {
    "header_vocab_size": header_vocab_size,
    "vector_size": header_dim,
    "vocab_rows": vocab_rows,
    "total_data_rows": total_data_rows,
    "has_unk_row": has_unk_row,
    "unk_l2_norm": round(unk_l2_norm, 6) if unk_l2_norm is not None else None,
    "vocab_order_verified": vocab_tokens is not None,
    "non_finite_count": int(stats["non_finite_count"]),
    "zero_vector_count": int(stats["zero_vector_count"]),
    "constant_vector_count": int(stats["constant_vector_count"]),
    "min_value": round(float(stats["min_value"]), 6),
    "max_value": round(float(stats["max_value"]), 6),
    "min_l2_norm": round(float(stats["min_l2_norm"]), 6),
    "mean_l2_norm": round(mean_l2_norm, 6),
    "max_l2_norm": round(float(stats["max_l2_norm"]), 6),
    "cased_token_count": cased_token_count,
    "sample_cased_tokens": sample_cased_tokens,
    "punctuation_tokens_present": punctuation_present,
  }


def _verify_gensim_load(
  vectors_path: Path,
  expected_vocab_size: int,
  expected_dim: int,
) -> dict[str, object]:
  """Verify the vector file loads cleanly with ``gensim``."""
  kv = KeyedVectors.load_word2vec_format(str(vectors_path), binary=False)
  if len(kv) != expected_vocab_size:
    raise GloveValidationError(
      f"gensim loaded {len(kv)} vectors != header {expected_vocab_size}"
    )
  if kv.vector_size != expected_dim:
    raise GloveValidationError(
      f"gensim vector_size {kv.vector_size} != expected {expected_dim}"
    )
  if not bool(np.isfinite(kv.vectors).all()):
    raise GloveValidationError("gensim loaded non-finite vector entries")
  return {
    "gensim_verified": True,
    "gensim_loaded_vocab": len(kv),
    "gensim_vector_size": int(kv.vector_size),
  }


def _parse_train_log(
  train_log_path: Path,
  expected_iters: int | None,
) -> list[dict[str, float | int]]:
  """Extract iteration loss values from a GloVe ``train.log`` file."""
  losses: list[dict[str, float | int]] = []
  with train_log_path.open("r", encoding="utf-8", errors="replace") as handle:
    for line in handle:
      match = _ITER_COST_RE.search(line)
      if match is None:
        continue
      iteration = int(match.group(1))
      cost = float(match.group(2))
      if not math.isfinite(cost):
        raise GloveValidationError(
          f"Non-finite training cost at iteration {iteration}: {cost}"
        )
      losses.append({"iter": iteration, "cost": cost})
  if expected_iters is not None and len(losses) != expected_iters:
    raise GloveValidationError(
      f"Parsed {len(losses)} iteration loss lines in {train_log_path}, "
      f"expected {expected_iters}"
    )
  return losses


def _summarize_preprocess_stats(stats_path: Path) -> dict[str, object]:
  """Load key corpus provenance metrics from ``preprocess_stats.json``."""
  with stats_path.open("r", encoding="utf-8") as handle:
    raw = json.load(handle)
  return {
    "stats_path": str(stats_path),
    "versions": raw.get("versions"),
    "extraction": raw.get("extraction"),
    "tokenization": raw.get("tokenization"),
    "leak_counts": raw.get("leak_counts"),
  }


def _parse_json_arg(raw: str | None, flag_name: str) -> dict[str, object] | None:
  """Parse an optional JSON object CLI flag."""
  if not raw:
    return None
  parsed = json.loads(raw)
  if not isinstance(parsed, dict):
    raise GloveValidationError(f"{flag_name} must be a JSON object")
  return parsed


def _run_update_sacct(args: argparse.Namespace) -> None:
  """Update an existing ``manifest.json`` with ``sacct`` accounting fields."""
  if args.manifest_output is None:
    raise GloveValidationError("--manifest-output is required with --update-sacct")
  manifest_path = Path(args.manifest_output)
  with manifest_path.open("r", encoding="utf-8") as handle:
    manifest = json.load(handle)

  slurm_section = manifest.setdefault("slurm", {})
  slurm_section["sacct"] = {
    "state": args.sacct_state,
    "exit_code": args.sacct_exit_code,
    "elapsed": args.sacct_elapsed,
    "cputime": args.sacct_cputime,
    "max_rss": args.sacct_max_rss,
    "max_vmsize": args.sacct_max_vmsize,
    "node_list": args.sacct_node_list,
    "alloc_cpus": args.sacct_alloc_cpus,
    "req_mem": args.sacct_req_mem,
  }
  _write_json_atomic(manifest_path, manifest)
  logger.info("Updated sacct accounting in %s", manifest_path)


def _run_validation(args: argparse.Namespace) -> None:
  """Validate GloVe vectors and optionally write ``manifest.json``."""
  if args.vectors is None:
    raise GloveValidationError("--vectors is required in validation mode")

  vectors_path = Path(args.vectors)
  vocab_path = Path(args.vocab_file) if args.vocab_file else None
  vocab_tokens = _load_vocab_tokens(vocab_path) if vocab_path else None

  logger.info("Validating vectors at %s (dim=%d)", vectors_path, args.expected_dim)
  validation = _validate_vectors_stream(vectors_path, args.expected_dim, vocab_tokens)

  if args.check_gensim:
    logger.info("Verifying gensim KeyedVectors load for %s", vectors_path)
    gensim_info = _verify_gensim_load(
      vectors_path,
      int(validation["header_vocab_size"]),
      args.expected_dim,
    )
    validation.update(gensim_info)
  else:
    validation["gensim_verified"] = False

  loss_per_iteration: list[dict[str, float | int]] = []
  if args.train_log:
    loss_per_iteration = _parse_train_log(Path(args.train_log), args.max_iter)

  vectors_sha256, vectors_bytes = _sha256_file(vectors_path)
  artifacts: dict[str, object] = {
    "vectors": {
      "path": str(vectors_path),
      "bytes": vectors_bytes,
      "sha256": vectors_sha256,
    }
  }
  if vocab_path is not None:
    vocab_sha256, vocab_bytes = _sha256_file(vocab_path)
    artifacts["vocab"] = {
      "path": str(vocab_path),
      "bytes": vocab_bytes,
      "sha256": vocab_sha256,
    }
  if args.uncompressed_vectors:
    uncomp_path = Path(args.uncompressed_vectors)
    uncomp_sha256, uncomp_bytes = _sha256_file(uncomp_path)
    artifacts["uncompressed_vectors"] = {
      "path": str(uncomp_path),
      "bytes": uncomp_bytes,
      "sha256": uncomp_sha256,
      "deleted_after_compression": True,
    }
  if args.train_log:
    log_path = Path(args.train_log)
    artifacts["train_log"] = {
      "path": str(log_path),
      "bytes": log_path.stat().st_size,
    }

  manifest: dict[str, object] = {
    "model_name": args.model_name,
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "provenance": {
      "dump_id": args.dump_id,
      "dump_path": args.dump_path,
      "dump_sha1": args.dump_sha1,
      "dump_sha256": args.dump_sha256,
      "fork_commit": args.fork_commit,
      "glove_commit": args.glove_commit,
      "gcc_version": args.gcc_version,
      "cpu_arch_flags": args.cpu_arch_flags,
    },
    "hyperparameters": {
      "vector_size": args.expected_dim,
      "vocab_min_count": args.vocab_min_count,
      "window_size": args.window_size,
      "x_max": args.x_max,
      "max_iter": args.max_iter,
      "binary": args.binary,
      "write_header": args.write_header,
      "memory_gb": args.memory_gb,
      "num_threads": args.num_threads,
    },
    "cli_commands": _parse_json_arg(args.cli_commands_json, "--cli-commands-json"),
    "training": {
      "stage_timings_seconds": _parse_json_arg(
        args.stage_timings_json,
        "--stage-timings-json",
      ),
      "total_wall_seconds": args.total_wall_seconds,
      "cooccur_bytes": args.cooccur_bytes,
      "cooccur_records": args.cooccur_records,
      "loss_per_iteration": loss_per_iteration,
    },
    "validation": validation,
    "artifacts": artifacts,
    "preprocess_summary": (
      _summarize_preprocess_stats(Path(args.preprocess_stats))
      if args.preprocess_stats
      else None
    ),
    "slurm": {
      "job_id": args.slurm_job_id,
      "node_list": args.node_list,
      "sacct": None,
    },
  }

  if args.manifest_output:
    manifest_path = Path(args.manifest_output)
    _write_json_atomic(manifest_path, manifest)
    logger.info("Wrote manifest to %s", manifest_path)

  logger.info(
    "PASS: %d vocab vectors (+<unk>=%s) x %dD, non_finite=%d, zero=%d, "
    "constant=%d, cased=%d, gensim=%s",
    validation["header_vocab_size"],
    validation["has_unk_row"],
    validation["vector_size"],
    validation["non_finite_count"],
    validation["zero_vector_count"],
    validation["constant_vector_count"],
    validation["cased_token_count"],
    validation["gensim_verified"],
  )


def _build_parser() -> argparse.ArgumentParser:
  """Build the CLI argument parser."""
  parser = argparse.ArgumentParser(
    description="Validate GloVe vectors and write or update manifest.json.",
  )
  parser.add_argument("--update-sacct", action="store_true")
  parser.add_argument("--vectors", type=str, default=None)
  parser.add_argument("--expected-dim", type=int, default=50)
  parser.add_argument("--vocab-file", type=str, default=None)
  parser.add_argument("--uncompressed-vectors", type=str, default=None)
  parser.add_argument("--train-log", type=str, default=None)
  parser.add_argument("--preprocess-stats", type=str, default=None)
  parser.add_argument("--manifest-output", type=str, default=None)
  parser.add_argument("--check-gensim", action="store_true")

  parser.add_argument("--model-name", type=str, default="itwiki_2026_glove_50d")
  parser.add_argument("--dump-id", type=str, default="itwiki-20261201")
  parser.add_argument("--dump-path", type=str, default=None)
  parser.add_argument("--dump-sha1", type=str, default=None)
  parser.add_argument("--dump-sha256", type=str, default=None)
  parser.add_argument("--fork-commit", type=str, default=None)
  parser.add_argument("--glove-commit", type=str, default=None)
  parser.add_argument("--gcc-version", type=str, default=None)
  parser.add_argument("--cpu-arch-flags", type=str, default=None)
  parser.add_argument("--slurm-job-id", type=str, default=None)
  parser.add_argument("--node-list", type=str, default=None)

  parser.add_argument("--num-threads", type=int, default=None)
  parser.add_argument("--memory-gb", type=float, default=None)
  parser.add_argument("--vocab-min-count", type=int, default=None)
  parser.add_argument("--window-size", type=int, default=None)
  parser.add_argument("--x-max", type=float, default=None)
  parser.add_argument("--max-iter", type=int, default=None)
  parser.add_argument("--binary", type=int, default=None)
  parser.add_argument("--write-header", type=int, default=None)

  parser.add_argument("--cooccur-bytes", type=int, default=None)
  parser.add_argument("--cooccur-records", type=int, default=None)
  parser.add_argument("--stage-timings-json", type=str, default=None)
  parser.add_argument("--cli-commands-json", type=str, default=None)
  parser.add_argument("--total-wall-seconds", type=float, default=None)

  parser.add_argument("--sacct-state", type=str, default=None)
  parser.add_argument("--sacct-exit-code", type=str, default=None)
  parser.add_argument("--sacct-elapsed", type=str, default=None)
  parser.add_argument("--sacct-cputime", type=str, default=None)
  parser.add_argument("--sacct-max-rss", type=str, default=None)
  parser.add_argument("--sacct-max-vmsize", type=str, default=None)
  parser.add_argument("--sacct-node-list", type=str, default=None)
  parser.add_argument("--sacct-alloc-cpus", type=str, default=None)
  parser.add_argument("--sacct-req-mem", type=str, default=None)
  return parser


def main() -> None:
  """Entry point for CLI execution."""
  logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
  )
  args = _build_parser().parse_args()
  if args.update_sacct:
    _run_update_sacct(args)
  else:
    _run_validation(args)


if __name__ == "__main__":
  main()
