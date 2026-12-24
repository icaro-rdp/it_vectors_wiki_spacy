#!/bin/bash
#SBATCH --job-name=itwiki_preprocess
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=all-compute-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#
# Modernized Italian Wikipedia extraction (wikiextractor 3.1.0 --json) and
# parallel spaCy v3 (spacy.blank("it")) tokenization on DIPSEN all-compute-cpu.
#
# Submit from repository root after `mkdir -p logs`:
#   sbatch slurm/preprocess_wiki.slurm

set -euo pipefail

# Lmod is not initialized in batch shells.
source /opt/ohpc/admin/lmod/lmod/init/bash
source /etc/profile.d/zz-ohpc-modulepath.sh
module purge

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO_DIR="${SLURM_SUBMIT_DIR:-$HOME/icaro_projects/it_vectors_wiki_spacy}"
WORK_DIR="${WORK_DIR:-$HOME/icaro_projects/it_vectors_wiki_spacy/work}"
DUMP_PATH="${DUMP_PATH:-$WORK_DIR/raw/itwiki-20261201-pages-articles.xml.bz2}"
OUTPUT_FILE="${OUTPUT_FILE:-$WORK_DIR/wiki_it_2026_tokenized.txt}"
STATS_FILE="${STATS_FILE:-$WORK_DIR/preprocess_stats.json}"
SHARD_BYTES="${SHARD_BYTES:-100M}"
MAX_PAGES="${MAX_PAGES:-0}"
MIN_FREE_GB="${MIN_FREE_GB:-130}"
WORKERS="${SLURM_CPUS_PER_TASK:-1}"

echo "Job ${SLURM_JOB_ID:-local} on $(hostname), CPUs: ${WORKERS}, MEM: ${SLURM_MEM_PER_NODE:-unset}"
echo "REPO_DIR=${REPO_DIR}"
echo "WORK_DIR=${WORK_DIR}"
echo "DUMP_PATH=${DUMP_PATH}"
echo "OUTPUT_FILE=${OUTPUT_FILE}"
echo "STATS_FILE=${STATS_FILE}"
echo "SHARD_BYTES=${SHARD_BYTES} MAX_PAGES=${MAX_PAGES} MIN_FREE_GB=${MIN_FREE_GB}"

mkdir -p "$WORK_DIR" "$REPO_DIR/logs"

# Mandatory pre-flight free-space guard on WORK_DIR filesystem.
AVAIL_GB=$(df -BG --output=avail "$WORK_DIR" | tail -n 1 | tr -dc '0-9')
echo "Available space on WORK_DIR filesystem: ${AVAIL_GB}G (minimum required: ${MIN_FREE_GB}G)"
if (( AVAIL_GB < MIN_FREE_GB )); then
    echo "ERROR: Insufficient disk space (${AVAIL_GB}G < ${MIN_FREE_GB}G) on $WORK_DIR" >&2
    exit 1
fi

if [[ ! -f "$DUMP_PATH" ]]; then
    echo "ERROR: Dump file not found: $DUMP_PATH" >&2
    exit 1
fi

cd "$REPO_DIR"
if command -v uv >/dev/null 2>&1; then
    PYTHON_CMD=(uv run --no-sync python)
else
    PYTHON_CMD=("$REPO_DIR/.venv/bin/python")
fi

"${PYTHON_CMD[@]}" "$REPO_DIR/preprocess_wiki.py" \
    --input "$DUMP_PATH" \
    --work-dir "$WORK_DIR" \
    --output "$OUTPUT_FILE" \
    --stats-output "$STATS_FILE" \
    --bytes "$SHARD_BYTES" \
    --workers "$WORKERS" \
    --max-pages "$MAX_PAGES"

echo "=== POST-RUN VERIFICATION ==="
ls -lh "$OUTPUT_FILE" "$STATS_FILE"
if [[ -e "$WORK_DIR/extracted_json" ]]; then
    echo "ERROR: $WORK_DIR/extracted_json was not cleaned up!" >&2
    exit 1
fi
echo "Verified: $WORK_DIR/extracted_json removed."
df -BG "$WORK_DIR"
