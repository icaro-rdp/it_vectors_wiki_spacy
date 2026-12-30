"""Evaluate GloVe vectors on ``questions-words-ITA.txt`` using ``gensim`` 4.x.

Runs the three standardized Italian analogy configurations established in the
project benchmark:
1. ``cased_full``: ``case_insensitive=False, restrict_vocab=None``
2. ``gensim4_default``: ``case_insensitive=True, restrict_vocab=300000``
3. ``martino_parity``: ``case_insensitive=True, restrict_vocab=30000``

Also computes top-N cosine nearest neighbors for a small set of Italian sanity
probe words and writes structured JSON output atomically.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
import time

from gensim.models import KeyedVectors

logger = logging.getLogger(__name__)

_EVAL_CONFIGS: tuple[tuple[str, bool, int | None], ...] = (
  ("cased_full", False, None),
  ("gensim4_default", True, 300_000),
  ("martino_parity", True, 30_000),
)

_SANITY_PROBE_WORDS: tuple[str, ...] = (
  "Roma",
  "Italia",
  "mangiare",
  "cibo",
  "donna",
  "uomo",
  "scuola",
  "musica",
)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
  """Write JSON atomically via a same-directory temporary file."""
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


def _parse_section_totals(questions_path: Path) -> list[tuple[str, int]]:
  """Count total analogy quadruplets per section in order of appearance."""
  sections: list[tuple[str, int]] = []
  current_name: str | None = None
  current_count = 0
  with questions_path.open("r", encoding="utf-8") as handle:
    for raw_line in handle:
      line = raw_line.strip()
      if not line:
        continue
      if line.startswith(":"):
        if current_name is not None:
          sections.append((current_name, current_count))
        current_name = line[1:].strip()
        current_count = 0
      else:
        current_count += 1
  if current_name is not None:
    sections.append((current_name, current_count))
  return sections


def _section_type(section_name: str) -> str:
  """Classify a section as ``syntactic`` (``gram*``) or ``semantic``."""
  return "syntactic" if section_name.startswith("gram") else "semantic"


def _subtotal_entry(
  total_questions: int,
  correct: int,
  incorrect: int,
) -> dict[str, int | float | None]:
  """Summarize counts, OOV rate, and accuracy percentage for a slice."""
  evaluated = correct + incorrect
  oov = total_questions - evaluated
  oov_pct = round(oov / total_questions * 100.0, 2) if total_questions else None
  accuracy_pct = round(correct / evaluated * 100.0, 2) if evaluated else None
  return {
    "total_questions": total_questions,
    "evaluated": evaluated,
    "oov": oov,
    "oov_pct": oov_pct,
    "correct": correct,
    "incorrect": incorrect,
    "accuracy_pct": accuracy_pct,
  }


def _run_config(
  kv: KeyedVectors,
  questions_path: Path,
  section_totals: list[tuple[str, int]],
  config_name: str,
  case_insensitive: bool,
  restrict_vocab: int | None,
) -> dict[str, object]:
  """Run one ``evaluate_word_analogies`` configuration and aggregate metrics."""
  logger.info(
    "Running %s (case_insensitive=%s, restrict_vocab=%s)",
    config_name,
    case_insensitive,
    restrict_vocab,
  )
  start = time.monotonic()
  _, raw_sections = kv.evaluate_word_analogies(
    str(questions_path),
    restrict_vocab=restrict_vocab,
    case_insensitive=case_insensitive,
    dummy4unknown=False,
  )
  elapsed = round(time.monotonic() - start, 2)

  totals_map = dict(section_totals)
  sections_out: list[dict[str, object]] = []
  sem_total = sem_corr = sem_incorr = 0
  syn_total = syn_corr = syn_incorr = 0

  for entry in raw_sections:
    name = str(entry["section"])
    if name == "Total accuracy":
      continue
    sec_total = totals_map.get(name, 0)
    correct = len(entry["correct"])
    incorrect = len(entry["incorrect"])
    sec_type = _section_type(name)
    summary = _subtotal_entry(sec_total, correct, incorrect)
    sections_out.append({"section": name, "type": sec_type, **summary})
    if sec_type == "semantic":
      sem_total += sec_total
      sem_corr += correct
      sem_incorr += incorrect
    else:
      syn_total += sec_total
      syn_corr += correct
      syn_incorr += incorrect

  semantic = _subtotal_entry(sem_total, sem_corr, sem_incorr)
  syntactic = _subtotal_entry(syn_total, syn_corr, syn_incorr)
  overall = _subtotal_entry(
    sem_total + syn_total,
    sem_corr + syn_corr,
    sem_incorr + syn_incorr,
  )
  logger.info(
    "%s finished in %.1fs: semantic=%s%% syntactic=%s%% total=%s%% (eval=%d/%d)",
    config_name,
    elapsed,
    semantic["accuracy_pct"],
    syntactic["accuracy_pct"],
    overall["accuracy_pct"],
    overall["evaluated"],
    overall["total_questions"],
  )
  return {
    "case_insensitive": case_insensitive,
    "restrict_vocab": restrict_vocab,
    "dummy4unknown": False,
    "elapsed_seconds": elapsed,
    "sections": sections_out,
    "semantic_subtotal": semantic,
    "syntactic_subtotal": syntactic,
    "total": overall,
  }


def _compute_nearest_neighbors(
  kv: KeyedVectors,
  topn: int,
) -> dict[str, list[dict[str, str | float]] | None]:
  """Compute top-N cosine nearest neighbors for Italian sanity probe words."""
  neighbors: dict[str, list[dict[str, str | float]] | None] = {}
  for word in _SANITY_PROBE_WORDS:
    if word not in kv.key_to_index:
      neighbors[word] = None
      continue
    pairs = kv.most_similar(word, topn=topn)
    neighbors[word] = [
      {"word": str(tok), "cosine": round(float(score), 4)} for tok, score in pairs
    ]
  return neighbors


def _build_parser() -> argparse.ArgumentParser:
  """Build the CLI argument parser."""
  parser = argparse.ArgumentParser(
    description="Evaluate GloVe vectors on questions-words-ITA.txt.",
  )
  parser.add_argument("--vectors", required=True, type=str)
  parser.add_argument("--questions", default="questions-words-ITA.txt", type=str)
  parser.add_argument("--output", required=True, type=str)
  parser.add_argument("--model-name", default=None, type=str)
  parser.add_argument("--topn", default=5, type=int)
  return parser


def main() -> None:
  """Run all three analogy configurations and nearest-neighbor sanity checks."""
  logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
  )
  # Work around gensim 4.4.0 %i logging bug when restrict_vocab=None.
  logging.getLogger("gensim").setLevel(logging.WARNING)

  args = _build_parser().parse_args()
  vectors_path = Path(args.vectors)
  questions_path = Path(args.questions)
  output_path = Path(args.output)
  model_name = args.model_name or vectors_path.stem

  section_totals = _parse_section_totals(questions_path)
  total_questions = sum(count for _, count in section_totals)
  logger.info(
    "Parsed %d sections (%d questions) from %s",
    len(section_totals),
    total_questions,
    questions_path,
  )

  logger.info("Loading vectors from %s", vectors_path)
  load_start = time.monotonic()
  kv = KeyedVectors.load_word2vec_format(str(vectors_path), binary=False)
  load_seconds = round(time.monotonic() - load_start, 2)
  logger.info(
    "Loaded (%d, %d) matrix in %.1fs",
    len(kv),
    kv.vector_size,
    load_seconds,
  )

  configs_out: dict[str, object] = {}
  for config_name, case_insensitive, restrict_vocab in _EVAL_CONFIGS:
    configs_out[config_name] = _run_config(
      kv,
      questions_path,
      section_totals,
      config_name,
      case_insensitive,
      restrict_vocab,
    )

  neighbors = _compute_nearest_neighbors(kv, args.topn)
  payload: dict[str, object] = {
    "model_name": model_name,
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "vectors_path": str(vectors_path),
    "questions_path": str(questions_path),
    "num_sections": len(section_totals),
    "total_questions": total_questions,
    "vocab_size": len(kv),
    "vector_size": int(kv.vector_size),
    "load_seconds": load_seconds,
    "configs": configs_out,
    "nearest_neighbors": neighbors,
  }
  _write_json_atomic(output_path, payload)
  logger.info("Wrote evaluation results to %s", output_path)


if __name__ == "__main__":
  main()
