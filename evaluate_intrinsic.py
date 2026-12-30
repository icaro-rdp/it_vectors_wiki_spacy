"""Run Tier A intrinsic Italian word-embedding benchmarks and geometry analyses.

Evaluates one or more word2vec-format vector files (plain ``.txt`` or ``.gz``) on:
1. Word similarity / relatedness (Spearman rho, Pearson r, harmonic mean):
   - SimLex-999-IT (Leviant & Reichart, 2015)
   - WordSim-353-IT Full / Similarity / Relatedness (Leviant & Reichart, 2015)
   - SemEval-2017 Task 2 IT (all 500 pairs w/ multi-word averaging + single-word only)
   - RG-65-IT (Rubenstein & Goodenough, 1965; Italian adaptation)
   - MC-30-IT (Miller & Charles, 1991; Italian adaptation)
2. Isotropy & spectral geometry on the top-50k most frequent vectors:
   - Random-pair cosine mean / std / mean-abs (50,000 distinct pairs, seed=42)
   - Centered covariance effective rank (Roy & Vetterli, 2007) + PC variance ratios
   - Mu & Viswanath (2018) partition-function isotropy over covariance eigenvectors
3. Cross-dimension cosine RDM Spearman correlation matrix on a shared word list.

Note: Multi-SimLex (Vulic et al., 2020) does not include Italian; its published
columns are ARA, CMN, CYM, ENG, EST, FIN, FRA, HEB, POL, RUS, SPA, SWA, YUE.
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
import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import logsumexp
from scipy.stats import pearsonr, spearmanr

logger = logging.getLogger(__name__)

_ISOTROPY_TOP_K = 50_000
_RANDOM_PAIRS = 50_000
_RANDOM_SEED = 42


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


def _parse_tsv_with_header(path: Path) -> list[tuple[str, str, float]]:
  """Parse a 3-column tab-separated similarity file with a header line."""
  pairs: list[tuple[str, str, float]] = []
  with path.open("r", encoding="utf-8") as handle:
    for line_num, raw_line in enumerate(handle, start=1):
      line = raw_line.strip()
      if not line or line_num == 1:
        continue
      parts = line.split("\t")
      if len(parts) < 3:
        continue
      pairs.append((parts[0].strip(), parts[1].strip(), float(parts[2])))
  return pairs


def _parse_semeval_pairs(
  data_path: Path,
  gold_path: Path,
) -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]]]:
  """Parse SemEval-2017 Task 2 paired data/gold files."""
  all_pairs: list[tuple[str, str, float]] = []
  single_pairs: list[tuple[str, str, float]] = []
  with (
    data_path.open("r", encoding="utf-8") as data_handle,
    gold_path.open("r", encoding="utf-8") as gold_handle,
  ):
    for data_line, gold_line in zip(data_handle, gold_handle, strict=True):
      term1, term2 = [part.strip() for part in data_line.rstrip("\n").split("\t")]
      score = float(gold_line.strip())
      item = (term1, term2, score)
      all_pairs.append(item)
      if " " not in term1 and " " not in term2:
        single_pairs.append(item)
  return all_pairs, single_pairs


def _parse_semicolon_dataset(path: Path) -> list[tuple[str, str, float]]:
  """Parse ``id;word1;word2;score;`` similarity datasets (RG-65 / MC-30)."""
  pairs: list[tuple[str, str, float]] = []
  with path.open("r", encoding="utf-8") as handle:
    for raw_line in handle:
      line = raw_line.strip()
      if not line or line.startswith("#"):
        continue
      parts = [part.strip() for part in line.split(";")]
      if len(parts) < 4:
        continue
      pairs.append((parts[1], parts[2], float(parts[3])))
  return pairs


def _load_benchmarks(benchmarks_dir: Path) -> dict[str, list[tuple[str, str, float]]]:
  """Load all verified Italian word-similarity and relatedness benchmarks."""
  semeval_all, semeval_single = _parse_semeval_pairs(
    benchmarks_dir / "semeval17-it-data.txt",
    benchmarks_dir / "semeval17-it-gold.txt",
  )
  return {
    "simlex999_it": _parse_tsv_with_header(benchmarks_dir / "simlex-italian.txt"),
    "ws353_it": _parse_tsv_with_header(benchmarks_dir / "wordsim353-italian.txt"),
    "ws353_it_sim": _parse_tsv_with_header(
      benchmarks_dir / "wordsim353-italian-sim.txt"
    ),
    "ws353_it_rel": _parse_tsv_with_header(
      benchmarks_dir / "wordsim353-italian-rel.txt"
    ),
    "semeval17_it_all": semeval_all,
    "semeval17_it_single": semeval_single,
    "rg65_it": _parse_semicolon_dataset(benchmarks_dir / "it-rg.dataset"),
    "mc30_it": _parse_semicolon_dataset(benchmarks_dir / "it-mc.dataset"),
  }


def _lookup_token(
  kv: KeyedVectors,
  token: str,
  case_fallback: bool,
) -> np.ndarray | None:
  """Return an L2-normalized vector for a single token, or ``None`` if OOV."""
  candidates = (token, token.lower(), token.capitalize()) if case_fallback else (token,)
  for cand in candidates:
    if cand in kv.key_to_index:
      vec = kv.get_vector(cand).astype(np.float64, copy=False)
      norm = float(np.linalg.norm(vec))
      if norm > 0.0:
        return vec / norm
  return None


def _lookup_phrase(
  kv: KeyedVectors,
  text: str,
  case_fallback: bool,
) -> np.ndarray | None:
  """Look up a word or multi-word phrase via mean of normalized token vectors."""
  exact = _lookup_token(kv, text, case_fallback=case_fallback)
  if exact is not None:
    return exact
  if " " not in text:
    return None
  token_vecs = [
    vec
    for tok in text.split()
    if (vec := _lookup_token(kv, tok, case_fallback=case_fallback)) is not None
  ]
  if not token_vecs:
    return None
  mean_vec = np.mean(token_vecs, axis=0)
  norm = float(np.linalg.norm(mean_vec))
  if norm == 0.0:
    return None
  return mean_vec / norm


def _evaluate_pairs(
  kv: KeyedVectors,
  pairs: list[tuple[str, str, float]],
  case_fallback: bool,
) -> dict[str, int | float | None]:
  """Compute Spearman rho, Pearson r, and harmonic mean over covered pairs."""
  gold_scores: list[float] = []
  pred_scores: list[float] = []
  for term1, term2, gold in pairs:
    v1 = _lookup_phrase(kv, term1, case_fallback=case_fallback)
    v2 = _lookup_phrase(kv, term2, case_fallback=case_fallback)
    if v1 is None or v2 is None:
      continue
    gold_scores.append(gold)
    pred_scores.append(float(np.dot(v1, v2)))

  total = len(pairs)
  evaluated = len(gold_scores)
  oov = total - evaluated
  coverage_pct = round(evaluated / total * 100.0, 2) if total else 0.0
  if evaluated < 3:
    return {
      "total_pairs": total,
      "evaluated_pairs": evaluated,
      "oov_pairs": oov,
      "coverage_pct": coverage_pct,
      "spearman_rho": None,
      "spearman_p": None,
      "pearson_r": None,
      "pearson_p": None,
      "harmonic_mean": None,
    }

  rho_res = spearmanr(gold_scores, pred_scores)
  pear_res = pearsonr(gold_scores, pred_scores)
  rho = float(rho_res.statistic)
  rho_p = float(rho_res.pvalue)
  pear = float(pear_res.statistic)
  pear_p = float(pear_res.pvalue)
  harmonic = (2.0 * rho * pear / (rho + pear)) if (rho > 0.0 and pear > 0.0) else None
  return {
    "total_pairs": total,
    "evaluated_pairs": evaluated,
    "oov_pairs": oov,
    "coverage_pct": coverage_pct,
    "spearman_rho": round(rho, 4),
    "spearman_p": float(f"{rho_p:.3e}"),
    "pearson_r": round(pear, 4),
    "pearson_p": float(f"{pear_p:.3e}"),
    "harmonic_mean": round(harmonic, 4) if harmonic is not None else None,
  }


def _compute_geometry(kv: KeyedVectors) -> dict[str, int | float]:
  """Compute isotropy and spectral geometry metrics on top-50k vectors."""
  n_rows = min(_ISOTROPY_TOP_K, len(kv))
  raw = kv.vectors[:n_rows].astype(np.float64, copy=False)
  norms = np.linalg.norm(raw, axis=1, keepdims=True)
  norms = np.where(norms > 0.0, norms, 1.0)
  unit = raw / norms

  rng = np.random.default_rng(_RANDOM_SEED)
  idx_a = rng.integers(0, n_rows, size=_RANDOM_PAIRS)
  idx_b = rng.integers(0, n_rows - 1, size=_RANDOM_PAIRS)
  idx_b = np.where(idx_b >= idx_a, idx_b + 1, idx_b)
  pair_cos = np.einsum("ij,ij->i", unit[idx_a], unit[idx_b])

  centered = raw - raw.mean(axis=0, keepdims=True)
  cov = (centered.T @ centered) / max(n_rows - 1, 1)
  eigvals = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
  singvals = np.sqrt(eigvals)
  sv_sum = float(singvals.sum())
  probs = singvals / sv_sum if sv_sum > 0.0 else np.zeros_like(singvals)
  nz = probs[probs > 0.0]
  effective_rank = float(np.exp(-np.sum(nz * np.log(nz))))
  eig_sum = float(eigvals.sum())
  var_ratios = eigvals / eig_sum if eig_sum > 0.0 else np.zeros_like(eigvals)

  unit_gram = unit.T @ unit
  _, eigvecs = np.linalg.eigh(unit_gram)
  projections = unit @ eigvecs  # (n_rows, D)
  log_z = logsumexp(projections, axis=0)
  iso_mv = float(np.exp(float(log_z.min()) - float(log_z.max())))

  dim = int(kv.vector_size)
  return {
    "sample_vocab_size": n_rows,
    "random_pairs": _RANDOM_PAIRS,
    "mean_random_cosine": round(float(pair_cos.mean()), 4),
    "std_random_cosine": round(float(pair_cos.std()), 4),
    "mean_abs_random_cosine": round(float(np.abs(pair_cos).mean()), 4),
    "effective_rank": round(effective_rank, 2),
    "normalized_effective_rank": round(effective_rank / dim, 4),
    "var_explained_top1": round(float(var_ratios[:1].sum()), 4),
    "var_explained_top5": round(float(var_ratios[:5].sum()), 4),
    "var_explained_top10": round(float(var_ratios[:10].sum()), 4),
    "isotropy_mu_viswanath": round(iso_mv, 4),
  }


def _compute_rdm_matrix(
  submatrices: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
  """Compute pairwise Spearman rho between upper-triangle cosine RDMs."""
  condensed = {name: pdist(mat, metric="cosine") for name, mat in submatrices.items()}
  names = list(submatrices)
  matrix: dict[str, dict[str, float]] = {name: {} for name in names}
  for i, name_i in enumerate(names):
    matrix[name_i][name_i] = 1.0
    for name_j in names[i + 1 :]:
      rho = float(spearmanr(condensed[name_i], condensed[name_j]).statistic)
      rounded = round(rho, 4)
      matrix[name_i][name_j] = rounded
      matrix[name_j][name_i] = rounded
  return matrix


def _parse_vector_specs(specs: list[str]) -> list[tuple[str, Path]]:
  """Parse ``NAME=PATH`` CLI specifications."""
  parsed: list[tuple[str, Path]] = []
  for spec in specs:
    if "=" not in spec:
      raise ValueError(f"Expected NAME=PATH for --vectors, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    parsed.append((name.strip(), Path(raw_path.strip())))
  return parsed


def _load_rdm_words(path: Path) -> list[str]:
  """Load newline-delimited RDM probe words preserving order."""
  with path.open("r", encoding="utf-8") as handle:
    return [line.strip() for line in handle if line.strip()]


def _build_parser() -> argparse.ArgumentParser:
  """Build the CLI argument parser."""
  parser = argparse.ArgumentParser(
    description="Run Tier A Italian intrinsic word-embedding benchmarks.",
  )
  parser.add_argument(
    "--vectors",
    nargs="+",
    required=True,
    help="One or more NAME=PATH specifications.",
  )
  parser.add_argument("--benchmarks-dir", required=True, type=str)
  parser.add_argument("--rdm-words", required=True, type=str)
  parser.add_argument("--output", required=True, type=str)
  parser.add_argument("--per-model-dir", default=None, type=str)
  parser.add_argument("--export-rdm-submatrices", default=None, type=str)
  parser.add_argument("--import-rdm-submatrices", default=None, type=str)
  return parser


def main() -> None:
  """Evaluate all requested vector files and write JSON outputs."""
  logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
  )
  args = _build_parser().parse_args()
  specs = _parse_vector_specs(args.vectors)
  benchmarks = _load_benchmarks(Path(args.benchmarks_dir))
  rdm_words = _load_rdm_words(Path(args.rdm_words))

  export_dir = (
    Path(args.export_rdm_submatrices) if args.export_rdm_submatrices else None
  )
  if export_dir is not None:
    export_dir.mkdir(parents=True, exist_ok=True)

  models_out: dict[str, dict[str, object]] = {}
  extracted_vecs: dict[str, dict[str, np.ndarray]] = {}

  if args.import_rdm_submatrices:
    import_dir = Path(args.import_rdm_submatrices)
    for npz_path in sorted(import_dir.glob("*.npz")):
      model_name = npz_path.stem
      data = np.load(npz_path, allow_pickle=False)
      words_arr = [str(w) for w in data["words"].tolist()]
      mat = data["vectors"].astype(np.float64, copy=False)
      extracted_vecs[model_name] = {
        word: mat[idx] for idx, word in enumerate(words_arr)
      }
      logger.info("Imported %d RDM vectors for %s", len(words_arr), model_name)

  for model_name, vec_path in specs:
    logger.info("Loading %s from %s", model_name, vec_path)
    t0 = time.monotonic()
    kv = KeyedVectors.load_word2vec_format(str(vec_path), binary=False)
    load_seconds = round(time.monotonic() - t0, 2)
    logger.info(
      "Loaded %s: (%d, %d) in %.1fs",
      model_name,
      len(kv),
      kv.vector_size,
      load_seconds,
    )

    similarity: dict[str, dict[str, int | float | None]] = {}
    for bench_name, pairs in benchmarks.items():
      similarity[bench_name] = _evaluate_pairs(kv, pairs, case_fallback=True)
      res = similarity[bench_name]
      logger.info(
        "  %s | %-20s | rho=%s r=%s cov=%s%% (%d/%d)",
        model_name,
        bench_name,
        res["spearman_rho"],
        res["pearson_r"],
        res["coverage_pct"],
        res["evaluated_pairs"],
        res["total_pairs"],
      )

    exact_case = {
      "simlex999_it": _evaluate_pairs(
        kv, benchmarks["simlex999_it"], case_fallback=False
      ),
      "ws353_it": _evaluate_pairs(kv, benchmarks["ws353_it"], case_fallback=False),
    }

    geometry = _compute_geometry(kv)
    logger.info(
      "  %s | geometry | rand_cos=%.4f iso_mv=%.4f eff_rank=%.2f (%.3f) top1=%.4f",
      model_name,
      geometry["mean_random_cosine"],
      geometry["isotropy_mu_viswanath"],
      geometry["effective_rank"],
      geometry["normalized_effective_rank"],
      geometry["var_explained_top1"],
    )

    model_vec_map: dict[str, np.ndarray] = {}
    for word in rdm_words:
      if word in kv.key_to_index:
        model_vec_map[word] = kv.get_vector(word).astype(np.float32, copy=True)
    extracted_vecs[model_name] = {
      w: v.astype(np.float64, copy=False) for w, v in model_vec_map.items()
    }

    if export_dir is not None:
      ordered_words = [w for w in rdm_words if w in model_vec_map]
      mat = np.stack([model_vec_map[w] for w in ordered_words], axis=0)
      np.savez_compressed(
        export_dir / f"{model_name}.npz",
        words=np.asarray(ordered_words),
        vectors=mat,
      )

    model_payload: dict[str, object] = {
      "model_name": model_name,
      "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
      "vectors_path": str(vec_path),
      "vocab_size": len(kv),
      "vector_size": int(kv.vector_size),
      "load_seconds": load_seconds,
      "multi_simlex_note": (
        "Multi-SimLex (Vulic et al., 2020) does not include Italian; "
        "published languages are ARA, CMN, CYM, ENG, EST, FIN, FRA, HEB, "
        "POL, RUS, SPA, SWA, YUE."
      ),
      "word_similarity": similarity,
      "word_similarity_exact_case": exact_case,
      "geometry": geometry,
    }
    models_out[model_name] = model_payload

    if args.per_model_dir:
      _write_json_atomic(
        Path(args.per_model_dir) / model_name / "intrinsic_eval.json",
        model_payload,
      )

  rdm_section: dict[str, object] | None = None
  if len(extracted_vecs) >= 2:
    shared_words = [
      w for w in rdm_words if all(w in vm for vm in extracted_vecs.values())
    ]
    logger.info(
      "Computing %dx%d cosine RDM Spearman matrix on %d/%d shared words",
      len(extracted_vecs),
      len(extracted_vecs),
      len(shared_words),
      len(rdm_words),
    )
    submatrices = {
      name: np.stack([vm[w] for w in shared_words], axis=0)
      for name, vm in extracted_vecs.items()
    }
    rdm_section = {
      "probe_words_requested": len(rdm_words),
      "shared_words_used": len(shared_words),
      "models": list(extracted_vecs),
      "spearman_matrix": _compute_rdm_matrix(submatrices),
    }

  summary: dict[str, object] = {
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "models": models_out,
    "rdm_alignment": rdm_section,
  }
  _write_json_atomic(Path(args.output), summary)
  logger.info("Wrote intrinsic benchmark summary to %s", args.output)


if __name__ == "__main__":
  main()
