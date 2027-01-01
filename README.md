# Italian word embeddings (`itwiki_2026_glove_50d`)

Public MIT fork [`icaro-rdp/it_vectors_wiki_spacy`](https://github.com/icaro-rdp/it_vectors_wiki_spacy) of [`MartinoMensio/it_vectors_wiki_spacy`](https://github.com/MartinoMensio/it_vectors_wiki_spacy) (`master`, pushed `2020-04-01`, MIT; original `LICENSE` preserved verbatim).

This fork modernizes the extraction, tokenization, and GloVe training pipeline to produce native **50-dimensional** cased Italian Wikipedia GloVe vectors (`itwiki_2026_glove_50d`) on DIPSEN HPC (`all-compute-cpu`, pure CPU).

## Pretrained Models & Citation

Pretrained native **25D, 50D, 100D, 200D, and 300D** Italian Wikipedia (`itwiki-20261201`) GloVe vectors and benchmark results are published on Hugging Face: [`igher-rdp/itwiki-2026-glove`](https://huggingface.co/igher-rdp/itwiki-2026-glove) (DOI: `10.57967/hf/12910`).

```bibtex
@misc{icaro_re_depaolini_2026,
	author       = { Icaro Re Depaolini },
	title        = { itwiki-2026-glove (Revision 38f8a23) },
	year         = 2026,
	url          = { https://huggingface.co/igher-rdp/itwiki-2026-glove },
	doi          = { 10.57967/hf/12910 },
	publisher    = { Hugging Face }
}
```

## Pinned Dependencies & Provenance

| Component | Source / Pin | License | Notes |
| --- | --- | --- | --- |
| Upstream repo | `MartinoMensio/it_vectors_wiki_spacy` (`master`, `2020-04-01`) | MIT | Original scripts and `questions-words-ITA.txt` (19 sections, 19,791 questions) |
| `GloVe` submodule | `stanfordnlp/GloVe` @ `52f7dbc512be3f72e9c11e7cbb19dfdfa4651e9c` (`2025-07-27`) | Apache-2.0 | Upgraded from `6f4060174a7939263eae384d35e086ea76281ddb`; fixes GCC 15 C23 build (`d8173f79`), `static inline check_nan` (`b3154ea0`), large `-memory` overflow (`a6f2b947`), and `shuffle.c` off-by-one (`527df091`) |
| `wikiextractor` | PyPI `wikiextractor==3.1.0` (`WikiExtractor/wikiextractor` `v3.1.0`, `2026-08-10`) | AGPL-3.0 | External CLI dependency managed by `uv` (never vendored); replaces removed 2017 `MartinoMensio/wikiextractor` v2.75 (`53732bf0`) |
| `spacy-dev-resources` | `explosion/spacy-dev-resources` (`cedebe0a`) | MIT | Left uninitialized / unused |
| Runtime | Python `3.12` via `uv`, `spacy>=3.7,<4`, `gensim>=4.3`, `numpy`, `tqdm` | Various | Standalone `pyproject.toml` + `uv.lock` |

## Pinned Wikipedia Dump

- **URL:** `https://dumps.wikimedia.org/itwiki/20261201/itwiki-20261201-pages-articles.xml.bz2`
- **Byte size:** `4,309,565,871`
- **Last-Modified:** `Tue, 01 Dec 2026 19:38:48 GMT`
- **MediaWiki / schema:** `1.48.0-wmf.6`, `export-0.11`
- **Official Wikimedia SHA-1:** `fd849d2ca2b72c1b20d02e8b3e8e4e55106b2dab`
- **SHA-256:** `0452b62b1d9463a53615a5929b41a29870836202058999e1d8caa82695c97b61` (verified on DIPSEN `all-compute-cpu`)

## Native 50D GloVe Recipe

Upstream `2_train.sh` hyperparameters, except `VECTOR_SIZE=50` (with HPC co-occurrence buffer override `MEMORY=64.0` vs. upstream `4.0`):

- **Corpus & tokenization:** cased, punctuation preserved, `spacy.blank("it")` (`nlp.make_doc(line)` -> `' '.join(w.text for w in tokens)`)
- **GloVe hyperparameters:** `VOCAB_MIN_COUNT=5`, `WINDOW_SIZE=15`, `X_MAX=10`, `MAX_ITER=15`, `VECTOR_SIZE=50`, `BINARY=0`, `WRITE_HEADER=1`, `MEMORY=64.0`

**Comparison note:** Compared to the archived 300D model (`martino_mensio_italian_glove`, Header `758358 300`), `itwiki_2026_glove_50d` reflects both a newer Wikipedia snapshot (`20261201` vs. `2017`/`2020`) and spaCy v3-vs-v2 tokenization rules.

## DIPSEN HPC Workspace & Storage Policy

- **Clone path:** `~/icaro_projects/it_vectors_wiki_spacy` (with `--init GloVe` only; do not vendor `wikiextractor`).
- **`WORK_DIR` default:** `~/icaro_projects/it_vectors_wiki_spacy/work` (override via `WORK_DIR` env var). All staging and HPC pipeline scripts must enforce a pre-flight `df -BG` guard aborting if `< 130 GB` free.
- **Stage-by-stage cleanup:**
  1. Delete `$WORK_DIR/extracted_json` after tokenization succeeds.
  2. Delete `cooccurrence.bin` immediately after `shuffle` succeeds and passes non-zero size verification.
  3. After final sign-off, delete `cooccurrence.shuf.bin`, tokenized corpus, and the `4.31 GB` `.xml.bz2` dump, keeping only `artifacts/itwiki_2026_glove_50d/` (`vectors_50d.txt.gz`, `vocab.txt`, `train.log`, `manifest.json`).
- **Compute policy:** The login node (`hpc.dipsen.unitn.it`) is used strictly for downloads, `uv sync`, and `sbatch` submission (no WAN on compute nodes). All compilation, checks, checksums, smoke tests, preprocessing, and training run exclusively on `--partition=all-compute-cpu` with `export UV_NO_SYNC=1`.

## Upstream Notes (Preserved)

### Data source

The source for the data is the Italian Wikipedia, downloaded from [Wikipedia Dumps](https://dumps.wikimedia.org/itwiki/).

### Preprocessing

The modernized pipeline ([`preprocess_wiki.py`](preprocess_wiki.py), launched via [`slurm/preprocess_wiki.slurm`](slurm/preprocess_wiki.slurm)) replaces the legacy `1a_preprocessing.sh` / `1b_preprocessing.sh` / `tokenization.py` scripts (kept for upstream provenance) with:

- **Extraction:** streams the XML/`.xml.bz2` dump into `wikiextractor==3.1.0` (`--json --no-templates --discard_empty --html-safe "" --bytes 100M --processes "$SLURM_CPUS_PER_TASK" /dev/stdin`), preserving `title` + `text` across all `wiki_*` shards.
- **Italian apostrophe (`{{'}}`) normalization:** `{{'}}` appears 115,508 times across 64,048 `ns=0` articles (3.205%) in `itwiki-20261201`. Streaming `--no-templates` strips it (fusing `Larmonium`), while replacing it with a literal `'` breaks MediaWiki italic `''` parsing. The pipeline substitutes `{{'}}` with private-use sentinel `U+E000` before `wikiextractor`, then restores `'` before `spacy.blank("it")` tokenization and asserts zero leaked `U+E000`.
- **Entity cleanup:** passes `--html-safe ""` to `wikiextractor` and runs `html.unescape()` on both `title` and `text` before tokenization so XML entities such as `&amp;` do not leak into the corpus.
- **Tokenization & cleanup:** runs `spacy.blank("it")` (`nlp.make_doc(line)`) in parallel across all extracted shards (pool sized from `SLURM_CPUS_PER_TASK`), writes `$WORK_DIR/wiki_it_2026_tokenized.txt` + `$WORK_DIR/preprocess_stats.json`, verifies byte totals and markup-leak counts, and deletes `$WORK_DIR/extracted_json` and `$WORK_DIR/tokenized_shards` once verified.

```bash
mkdir -p logs
sbatch slurm/preprocess_wiki.slurm
```

### Training word embeddings

DIPSEN compute nodes omit `glibc-devel` and `make`, so compile the pinned `stanfordnlp/GloVe` (`52f7dbc5`) binaries once on the login node with `gnu15/15.2.0` and portable `-march=x86-64-v2` into `work/glove_build` before submitting [`slurm/train_glove_50d.slurm`](slurm/train_glove_50d.slurm). The batch job verifies those executables exist, enforces the `>= 130 GB` free-space guard, executes all four stages (`vocab_count`, `cooccur`, `shuffle` with immediate `cooccurrence.bin` cleanup, `glove`), compresses output via `pigz`, and validates vectors plus writes `manifest.json` using [`validate_glove_vectors.py`](validate_glove_vectors.py):

```bash
module load gnu15/15.2.0
mkdir -p work/glove_build logs
make -C GloVe BUILDDIR="$PWD/work/glove_build" CPU_ARCHITECTURE_FLAGS="-march=x86-64-v2"
sbatch slurm/train_glove_50d.slurm

# Reuse shared vocab.txt + work/cooccurrence.shuf.bin for additional dimensions in parallel:
sbatch --job-name=itwiki_glove_25d --cpus-per-task=16 --mem=16G --time=02:00:00 \
  --export=ALL,VECTOR_SIZE=25,SKIP_COOCCUR=1 slurm/train_glove_50d.slurm
sbatch --job-name=itwiki_glove_100d --cpus-per-task=16 --mem=16G --time=03:00:00 \
  --export=ALL,VECTOR_SIZE=100,SKIP_COOCCUR=1 slurm/train_glove_50d.slurm
sbatch --job-name=itwiki_glove_200d --cpus-per-task=32 --mem=24G --time=04:00:00 \
  --export=ALL,VECTOR_SIZE=200,SKIP_COOCCUR=1 slurm/train_glove_50d.slurm
sbatch --job-name=itwiki_glove_300d --cpus-per-task=32 --mem=32G --time=05:00:00 \
  --export=ALL,VECTOR_SIZE=300,SKIP_COOCCUR=1 slurm/train_glove_50d.slurm

# Benchmark any trained dimension on questions-words-ITA.txt (3 configs + nearest neighbors):
sbatch --export=ALL,VECTOR_SIZE=50 slurm/evaluate_analogies.slurm

# Run Tier A intrinsic benchmarks (SimLex-999-IT, WS353-IT, SemEval-17 IT, RG-65-IT, MC-30-IT, isotropy, RDM):
sbatch slurm/evaluate_intrinsic.slurm
```

GloVe produces a text file (saved compressed as `artifacts/itwiki_2026_glove_50d/vectors_50d.txt.gz`) containing:

```text
number_of_vectors vector_length
WORD1 values_of_word_1
WORD2 values_of_word_2
...
<unk> values_of_unk
```

### Evaluation

`questions-words-ITA.txt` originates from [`diegma/italian-word-analogy`](https://github.com/diegma/italian-word-analogy) (http://hlt.isti.cnr.it/wordembeddings/) as part of:

```bibtex
@inproceedings{berardi2015word,
  title={Word Embeddings Go to Italy: A Comparison of Models and Training Datasets.},
  author={Berardi, Giacomo and Esuli, Andrea and Marcheggiani, Diego},
  booktitle={IIR},
  year={2015}
}
```

**Dataset typo fix:** In `: family`, the upstream file contains the typo `nonnno` (triple `n`) instead of `nonno` on 39 lines (40 token occurrences), causing 100% of the section's OOV errors. This fork corrects `nonnno` → `nonno` while preserving all `19,791` original questions (including the 5 upstream `a b a b` self-duplicate lines).

Upstream reported `58.14%` accuracy on their 300D model using the original unedited file and legacy `accuracy.py` script (which is incompatible with `gensim` 4.x; use `KeyedVectors.evaluate_word_analogies` / `evaluate_analogies.py` instead).
