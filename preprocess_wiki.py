"""Modernized Italian Wikipedia extraction and spaCy tokenization pipeline.

Streams a MediaWiki XML (or ``.xml.bz2``) dump through ``wikiextractor==3.1.0``
in ``--json`` mode with ``{{'}}`` apostrophe pre-normalization (using a
private-use sentinel to avoid breaking MediaWiki italic ``''`` parsing), then
tokenizes every shard in parallel with ``spacy.blank("it")`` while restoring
apostrophes and unescaping XML/HTML entities.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import html
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import BinaryIO

import spacy

logger = logging.getLogger("preprocess_wiki")

SENTINEL_CHAR = "\ue000"
SENTINEL_BYTES = SENTINEL_CHAR.encode("utf-8")
RE_APOS_TPL = re.compile(rb"\{\{\s*'\s*\}\}")
IO_BUFFER_BYTES = 4 * 1024 * 1024
MAX_LEAK_EXAMPLES = 3

LEAK_PATTERNS: dict[str, re.Pattern[str]] = {
    "double_brace_open": re.compile(r"\{\{"),
    "double_brace_close": re.compile(r"\}\}"),
    "double_bracket_open": re.compile(r"\[\["),
    "double_bracket_close": re.compile(r"\]\]"),
    "doc_tag": re.compile(r"<\s*/?\s*doc\b", re.IGNORECASE),
    "ref_tag": re.compile(r"<\s*/?\s*ref\b", re.IGNORECASE),
    "html_entity": re.compile(
        r"&(?:amp|lt|gt|quot|nbsp|apos|mdash|ndash|#\d+|#x[0-9a-fA-F]+);"
    ),
    "bare_amp": re.compile(r"&"),
    "sentinel_leak": re.compile(r"\ue000"),
}

_WORKER_NLP: spacy.Language | None = None


class PreprocessingError(RuntimeError):
    """Raised when extraction, tokenization, or output verification fails."""


@dataclass
class ExtractionStats:
    """Counters and timing collected during the XML streaming extraction pass."""

    stream_total_pages: int = 0
    stream_ns0_pages: int = 0
    stream_ns0_redirects: int = 0
    stream_ns0_non_redirects: int = 0
    apos_template_replacements: int = 0
    extracted_shard_count: int = 0
    elapsed_seconds: float = 0.0
    truncated_at_max_pages: bool = False


@dataclass
class ShardStats:
    """Tokenization and markup-leak statistics for a single extracted shard."""

    shard_name: str
    articles: int = 0
    empty_records_skipped: int = 0
    lines: int = 0
    tokens: int = 0
    output_bytes: int = 0
    leak_counts: dict[str, int] = field(
        default_factory=lambda: {name: 0 for name in LEAK_PATTERNS}
    )
    leak_examples: dict[str, list[str]] = field(
        default_factory=lambda: {name: [] for name in LEAK_PATTERNS}
    )


def _resolve_wikiextractor() -> str:
    """Locate the ``wikiextractor`` executable in the active environment.

    Returns:
        Absolute path to the ``wikiextractor`` CLI executable.

    Raises:
        PreprocessingError: If ``wikiextractor`` cannot be found.
    """
    sibling = Path(sys.executable).parent / "wikiextractor"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    found = shutil.which("wikiextractor")
    if found:
        return found
    raise PreprocessingError(
        f"Could not find wikiextractor executable near {sys.executable} or in PATH."
    )


def _stream_xml_to_extractor(
    source_stream: BinaryIO,
    target_stream: BinaryIO,
    max_pages: int,
) -> ExtractionStats:
    """Stream XML bytes to ``wikiextractor`` while normalizing ``{{'}}``.

    Args:
        source_stream: Readable binary stream of MediaWiki XML bytes.
        target_stream: Writable binary stdin pipe of ``wikiextractor``.
        max_pages: Maximum number of ``<page>`` elements to forward; ``0`` streams all.

    Returns:
        Populated ``ExtractionStats`` for the streamed XML content.
    """
    stats = ExtractionStats()
    in_page = False
    page_is_ns0 = False
    page_is_redirect = False

    for raw_line in source_stream:
        if b"{{" in raw_line:
            raw_line, replaced = RE_APOS_TPL.subn(SENTINEL_BYTES, raw_line)
            if replaced:
                stats.apos_template_replacements += replaced

        if not in_page and b"<page>" in raw_line:
            in_page = True
            page_is_ns0 = False
            page_is_redirect = False

        if in_page:
            if b"<ns>0</ns>" in raw_line:
                page_is_ns0 = True
            if b"<redirect " in raw_line or b"<redirect/" in raw_line or b"<redirect>" in raw_line:
                page_is_redirect = True

        target_stream.write(raw_line)

        if in_page and b"</page>" in raw_line:
            in_page = False
            stats.stream_total_pages += 1
            if page_is_ns0:
                stats.stream_ns0_pages += 1
                if page_is_redirect:
                    stats.stream_ns0_redirects += 1
                else:
                    stats.stream_ns0_non_redirects += 1
            if max_pages > 0 and stats.stream_total_pages >= max_pages:
                target_stream.write(b"</mediawiki>\n")
                stats.truncated_at_max_pages = True
                break

    return stats


def run_extraction(
    input_path: Path,
    extracted_dir: Path,
    shard_bytes: str,
    workers: int,
    max_pages: int = 0,
) -> tuple[list[Path], ExtractionStats]:
    """Extract a Wikipedia XML (or ``.xml.bz2``) dump into JSONL shards.

    Args:
        input_path: Path to the input ``.xml`` or ``.xml.bz2`` dump file.
        extracted_dir: Output directory where ``wikiextractor`` writes ``wiki_*`` shards.
        shard_bytes: Maximum shard size passed to ``wikiextractor --bytes``.
        workers: Number of ``wikiextractor`` worker processes.
        max_pages: Optional page limit for pilot runs (``0`` processes the entire dump).

    Returns:
        Tuple of sorted extracted shard paths and extraction statistics.

    Raises:
        PreprocessingError: If input is missing, subprocesses fail, or no shards are produced.
    """
    if not input_path.is_file():
        raise PreprocessingError(f"Input dump does not exist: {input_path}")

    if extracted_dir.exists():
        logger.info("Removing stale extracted directory %s", extracted_dir)
        shutil.rmtree(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    we_bin = _resolve_wikiextractor()
    we_cmd = [
        we_bin,
        "--json",
        "--no-templates",
        "--discard_empty",
        "--html-safe",
        "",
        "--bytes",
        shard_bytes,
        "--processes",
        str(workers),
        "-o",
        str(extracted_dir),
        "/dev/stdin",
    ]
    logger.info("Starting wikiextractor: %s", " ".join(we_cmd))
    t0 = time.monotonic()

    is_bz2 = input_path.suffix == ".bz2"
    bzip_proc: subprocess.Popen[bytes] | None = None
    plain_stream: BinaryIO | None = None

    we_proc = subprocess.Popen(we_cmd, stdin=subprocess.PIPE)
    if we_proc.stdin is None:
        we_proc.kill()
        raise PreprocessingError("Failed to open stdin pipe for wikiextractor.")

    try:
        if is_bz2:
            bzip_proc = subprocess.Popen(
                ["bzip2", "-dc", str(input_path)],
                stdout=subprocess.PIPE,
                bufsize=IO_BUFFER_BYTES,
            )
            if bzip_proc.stdout is None:
                raise PreprocessingError("Failed to open stdout pipe for bzip2.")
            source_stream: BinaryIO = bzip_proc.stdout
        else:
            plain_stream = input_path.open("rb", buffering=IO_BUFFER_BYTES)
            source_stream = plain_stream

        try:
            stats = _stream_xml_to_extractor(source_stream, we_proc.stdin, max_pages)
        except BrokenPipeError as exc:
            we_rc = we_proc.wait()
            raise PreprocessingError(
                f"wikiextractor pipe closed unexpectedly (exit {we_rc})."
            ) from exc
        finally:
            try:
                we_proc.stdin.flush()
                we_proc.stdin.close()
            except BrokenPipeError:
                pass
    finally:
        if plain_stream is not None:
            plain_stream.close()
        if bzip_proc is not None:
            if bzip_proc.stdout is not None:
                bzip_proc.stdout.close()
            if max_pages > 0 and bzip_proc.poll() is None:
                bzip_proc.terminate()
            bzip_proc.wait()

    we_rc = we_proc.wait()
    if we_rc != 0:
        raise PreprocessingError(f"wikiextractor exited with status {we_rc}.")
    if bzip_proc is not None and not stats.truncated_at_max_pages and bzip_proc.returncode != 0:
        raise PreprocessingError(
            f"bzip2 -dc exited with status {bzip_proc.returncode}."
        )

    shards = sorted(p for p in extracted_dir.rglob("wiki_*") if p.is_file())
    if not shards:
        raise PreprocessingError(f"No wiki_* shards produced under {extracted_dir}.")

    stats.extracted_shard_count = len(shards)
    stats.elapsed_seconds = time.monotonic() - t0
    logger.info(
        "Extraction finished in %.1fs: %d shard(s), %d streamed pages "
        "(ns0=%d, redirects=%d, non_redirect=%d), %d {{'}} normalized.",
        stats.elapsed_seconds,
        stats.extracted_shard_count,
        stats.stream_total_pages,
        stats.stream_ns0_pages,
        stats.stream_ns0_redirects,
        stats.stream_ns0_non_redirects,
        stats.apos_template_replacements,
    )
    return shards, stats


def _init_worker() -> None:
    """Initialize a tokenizer-only Italian spaCy pipeline in each worker process."""
    global _WORKER_NLP
    _WORKER_NLP = spacy.blank("it")


def _clean_field(value: str) -> str:
    """Unescape XML/HTML entities and restore sentinel apostrophes."""
    return html.unescape(value).replace(SENTINEL_CHAR, "'")


def _tokenize_single_shard(task: tuple[str, str]) -> ShardStats:
    """Tokenize one JSONL shard into a whitespace-separated UTF-8 text shard.

    Args:
        task: Tuple of ``(input_shard_path, output_shard_path)``.

    Returns:
        Tokenization and markup-leak statistics for the shard.
    """
    if _WORKER_NLP is None:
        _init_worker()
    nlp = _WORKER_NLP
    assert nlp is not None

    in_path = Path(task[0])
    out_path = Path(task[1])
    stats = ShardStats(shard_name=f"{in_path.parent.name}/{in_path.name}")

    with (
        in_path.open("r", encoding="utf-8", buffering=IO_BUFFER_BYTES) as f_in,
        out_path.open("wb", buffering=IO_BUFFER_BYTES) as f_out,
    ):
        for raw_json_line in f_in:
            if not raw_json_line.strip():
                continue
            record = json.loads(raw_json_line)
            title = _clean_field(record.get("title") or "")
            text = _clean_field(record.get("text") or "")

            article_has_tokens = False
            for candidate in [title, *text.splitlines()]:
                stripped = candidate.strip()
                if not stripped:
                    continue
                doc = nlp.make_doc(stripped)
                tokens = [tok.text for tok in doc if not tok.is_space]
                if not tokens:
                    continue
                out_line = " ".join(tokens)
                encoded = (out_line + "\n").encode("utf-8")
                f_out.write(encoded)

                article_has_tokens = True
                stats.lines += 1
                stats.tokens += len(tokens)
                stats.output_bytes += len(encoded)

                for name, pattern in LEAK_PATTERNS.items():
                    matches = list(pattern.finditer(out_line))
                    if matches:
                        stats.leak_counts[name] += len(matches)
                        examples = stats.leak_examples[name]
                        if len(examples) < MAX_LEAK_EXAMPLES:
                            match = matches[0]
                            start = max(0, match.start() - 30)
                            end = min(len(out_line), match.end() + 30)
                            examples.append(f"[{title}] {out_line[start:end]}")

            if article_has_tokens:
                stats.articles += 1
            else:
                stats.empty_records_skipped += 1

    return stats


def tokenize_shards(
    shards: list[Path],
    tokenized_dir: Path,
    workers: int,
) -> tuple[list[Path], list[ShardStats], float]:
    """Tokenize all extracted JSONL shards in parallel with ``spacy.blank("it")``.

    Args:
        shards: Sorted paths to extracted JSONL ``wiki_*`` shard files.
        tokenized_dir: Directory for per-shard tokenized UTF-8 outputs.
        workers: Maximum worker processes (sized from ``SLURM_CPUS_PER_TASK``).

    Returns:
        Tuple of tokenized shard paths, per-shard stats, and elapsed seconds.
    """
    if tokenized_dir.exists():
        logger.info("Removing stale tokenized shards directory %s", tokenized_dir)
        shutil.rmtree(tokenized_dir)
    tokenized_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str]] = []
    out_paths: list[Path] = []
    for shard in shards:
        out_path = tokenized_dir / f"{shard.parent.name}_{shard.name}.txt"
        tasks.append((str(shard), str(out_path)))
        out_paths.append(out_path)

    pool_size = max(1, min(workers, len(tasks)))
    logger.info("Tokenizing %d shard(s) using %d worker(s).", len(tasks), pool_size)
    t0 = time.monotonic()

    if pool_size == 1:
        _init_worker()
        shard_stats = [_tokenize_single_shard(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=pool_size,
            initializer=_init_worker,
        ) as executor:
            shard_stats = list(executor.map(_tokenize_single_shard, tasks))

    elapsed = time.monotonic() - t0
    logger.info("Tokenization finished in %.1fs.", elapsed)
    return out_paths, shard_stats, elapsed


def merge_and_verify(
    tokenized_paths: list[Path],
    output_path: Path,
    shard_stats: list[ShardStats],
) -> tuple[int, int, int, int, dict[str, int], dict[str, list[str]], float]:
    """Merge tokenized shards atomically and verify byte/count/sentinel invariants.

    Args:
        tokenized_paths: Ordered paths to per-shard tokenized text files.
        output_path: Destination path for the merged corpus file.
        shard_stats: Per-shard tokenization and leak statistics.

    Returns:
        Tuple of ``(articles, empty_skipped, lines, tokens, leak_counts, leak_examples, elapsed)``.

    Raises:
        PreprocessingError: If merged byte size, counts, or sentinel checks fail.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_suffix(output_path.suffix + ".tmp")

    total_articles = sum(s.articles for s in shard_stats)
    total_empty_skipped = sum(s.empty_records_skipped for s in shard_stats)
    total_lines = sum(s.lines for s in shard_stats)
    total_tokens = sum(s.tokens for s in shard_stats)
    expected_bytes = sum(s.output_bytes for s in shard_stats)

    leak_counts: dict[str, int] = {name: 0 for name in LEAK_PATTERNS}
    leak_examples: dict[str, list[str]] = {name: [] for name in LEAK_PATTERNS}
    for s in shard_stats:
        for name in LEAK_PATTERNS:
            leak_counts[name] += s.leak_counts[name]
            remaining = MAX_LEAK_EXAMPLES - len(leak_examples[name])
            if remaining > 0 and s.leak_examples[name]:
                leak_examples[name].extend(s.leak_examples[name][:remaining])

    t0 = time.monotonic()
    with tmp_output.open("wb", buffering=IO_BUFFER_BYTES) as f_out:
        for part in tokenized_paths:
            with part.open("rb", buffering=IO_BUFFER_BYTES) as f_in:
                shutil.copyfileobj(f_in, f_out, length=IO_BUFFER_BYTES)
    os.replace(tmp_output, output_path)
    elapsed = time.monotonic() - t0

    actual_bytes = output_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise PreprocessingError(
            f"Merged byte mismatch: expected {expected_bytes}, got {actual_bytes}."
        )
    if total_articles <= 0 or total_tokens <= 0:
        raise PreprocessingError(
            f"Empty corpus after merge: articles={total_articles}, tokens={total_tokens}."
        )
    if leak_counts["sentinel_leak"] != 0:
        raise PreprocessingError(
            f"Unrestored apostrophe sentinel count: {leak_counts['sentinel_leak']}."
        )

    logger.info(
        "Merged %d shard(s) into %s (%d bytes, %d articles, %d lines, %d tokens) in %.1fs.",
        len(tokenized_paths),
        output_path,
        actual_bytes,
        total_articles,
        total_lines,
        total_tokens,
        elapsed,
    )
    return (
        total_articles,
        total_empty_skipped,
        total_lines,
        total_tokens,
        leak_counts,
        leak_examples,
        elapsed,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the preprocessing pipeline.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed ``argparse.Namespace``.
    """
    default_workers = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    parser = argparse.ArgumentParser(
        description=(
            "Extract an Italian Wikipedia XML(.bz2) dump via wikiextractor 3.1.0 "
            "(--json) and tokenize in parallel with spacy.blank('it')."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the input .xml or .xml.bz2 MediaWiki dump.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Working directory for intermediate shards, corpus output, and stats.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Merged tokenized corpus path (default: <work-dir>/wiki_it_2026_tokenized.txt).",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
        help="JSON statistics path (default: <work-dir>/preprocess_stats.json).",
    )
    parser.add_argument(
        "--bytes",
        dest="shard_bytes",
        type=str,
        default="100M",
        help="Maximum shard size passed to wikiextractor --bytes (default: 100M).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help="Worker count (default: $SLURM_CPUS_PER_TASK or 1).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Optional <page> cap for pilot runs (0 streams entire dump).",
    )
    parser.add_argument(
        "--keep-extracted",
        action="store_true",
        help="Keep <work-dir>/extracted_json after verified tokenization.",
    )
    parser.add_argument(
        "--keep-tokenized-shards",
        action="store_true",
        help="Keep <work-dir>/tokenized_shards after verified merge.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run extraction, parallel tokenization, verification, and cleanup.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code (``0`` on success).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    if args.workers < 1:
        raise PreprocessingError(f"--workers must be >= 1, got {args.workers}.")
    if args.max_pages < 0:
        raise PreprocessingError(f"--max-pages must be >= 0, got {args.max_pages}.")

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = work_dir / "extracted_json"
    tokenized_dir = work_dir / "tokenized_shards"
    output_path = (
        args.output.resolve()
        if args.output is not None
        else work_dir / "wiki_it_2026_tokenized.txt"
    )
    stats_path = (
        args.stats_output.resolve()
        if args.stats_output is not None
        else work_dir / "preprocess_stats.json"
    )

    overall_start = time.monotonic()
    shards, ext_stats = run_extraction(
        input_path=args.input.resolve(),
        extracted_dir=extracted_dir,
        shard_bytes=args.shard_bytes,
        workers=args.workers,
        max_pages=args.max_pages,
    )
    tokenized_paths, shard_stats, tok_elapsed = tokenize_shards(
        shards=shards,
        tokenized_dir=tokenized_dir,
        workers=args.workers,
    )
    (
        total_articles,
        total_empty_skipped,
        total_lines,
        total_tokens,
        leak_counts,
        leak_examples,
        merge_elapsed,
    ) = merge_and_verify(
        tokenized_paths=tokenized_paths,
        output_path=output_path,
        shard_stats=shard_stats,
    )

    if not args.keep_extracted and extracted_dir.exists():
        logger.info("Deleting %s after verified tokenization.", extracted_dir)
        shutil.rmtree(extracted_dir)
    if not args.keep_tokenized_shards and tokenized_dir.exists():
        logger.info("Deleting %s after verified merge.", tokenized_dir)
        shutil.rmtree(tokenized_dir)

    total_elapsed = time.monotonic() - overall_start
    output_bytes = output_path.stat().st_size

    summary = {
        "input_path": str(args.input.resolve()),
        "output_path": str(output_path),
        "work_dir": str(work_dir),
        "workers": args.workers,
        "shard_bytes": args.shard_bytes,
        "max_pages": args.max_pages,
        "versions": {
            "python": platform.python_version(),
            "spacy": spacy.__version__,
            "wikiextractor": importlib.metadata.version("wikiextractor"),
        },
        "extraction": {
            "stream_total_pages": ext_stats.stream_total_pages,
            "stream_ns0_pages": ext_stats.stream_ns0_pages,
            "stream_ns0_redirects": ext_stats.stream_ns0_redirects,
            "stream_ns0_non_redirects": ext_stats.stream_ns0_non_redirects,
            "apos_template_replacements": ext_stats.apos_template_replacements,
            "extracted_shard_count": ext_stats.extracted_shard_count,
            "truncated_at_max_pages": ext_stats.truncated_at_max_pages,
            "elapsed_seconds": round(ext_stats.elapsed_seconds, 2),
        },
        "tokenization": {
            "articles": total_articles,
            "empty_records_skipped": total_empty_skipped,
            "lines": total_lines,
            "tokens": total_tokens,
            "output_bytes": output_bytes,
            "elapsed_seconds": round(tok_elapsed, 2),
        },
        "merge_elapsed_seconds": round(merge_elapsed, 2),
        "total_elapsed_seconds": round(total_elapsed, 2),
        "cleanup": {
            "extracted_json_removed": not extracted_dir.exists(),
            "tokenized_shards_removed": not tokenized_dir.exists(),
        },
        "leak_counts": leak_counts,
        "leak_examples": {k: v for k, v in leak_examples.items() if v},
    }

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Wrote preprocessing statistics to %s", stats_path)
    logger.info("Leak counts: %s", leak_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
