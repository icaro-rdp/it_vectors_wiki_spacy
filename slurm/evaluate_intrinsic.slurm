#!/bin/bash
#SBATCH --job-name=itwiki_intrinsic
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=all-compute-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#
# Run Tier A classical Italian intrinsic benchmarks (word similarity/relatedness,
# isotropy/spectral geometry, and cross-dimension cosine RDM Spearman alignment)
# across all 5 native 2026 GloVe dimensions (25D, 50D, 100D, 200D, 300D).
#
# Submit from repository root:
#   sbatch slurm/evaluate_intrinsic.slurm

set -euo pipefail

# Lmod is not initialized in batch shells.
source /opt/ohpc/admin/lmod/lmod/init/bash
source /etc/profile.d/zz-ohpc-modulepath.sh
module purge

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

REPO_DIR="${SLURM_SUBMIT_DIR:-$HOME/icaro_projects/it_vectors_wiki_spacy}"
BENCH_DIR="${BENCH_DIR:-$REPO_DIR/work/benchmarks}"
RDM_WORDS="${RDM_WORDS:-$BENCH_DIR/rdm_top2000_it.txt}"
OUTPUT_JSON="${OUTPUT_JSON:-$REPO_DIR/artifacts/intrinsic_benchmark_5dim.json}"
EXPORT_RDM_DIR="${EXPORT_RDM_DIR:-$BENCH_DIR/rdm_submatrices}"

cd "$REPO_DIR"
if command -v uv >/dev/null 2>&1; then
    PYTHON_CMD=(uv run --no-sync python)
else
    PYTHON_CMD=("$REPO_DIR/.venv/bin/python")
fi

echo "Job ${SLURM_JOB_ID:-local} on $(hostname), CPUs: ${SLURM_CPUS_PER_TASK:-unset}"

"${PYTHON_CMD[@]}" "$REPO_DIR/evaluate_intrinsic.py" \
    --vectors \
        "itwiki_2026_glove_25d=$REPO_DIR/artifacts/itwiki_2026_glove_25d/vectors_25d.txt.gz" \
        "itwiki_2026_glove_50d=$REPO_DIR/artifacts/itwiki_2026_glove_50d/vectors_50d.txt.gz" \
        "itwiki_2026_glove_100d=$REPO_DIR/artifacts/itwiki_2026_glove_100d/vectors_100d.txt.gz" \
        "itwiki_2026_glove_200d=$REPO_DIR/artifacts/itwiki_2026_glove_200d/vectors_200d.txt.gz" \
        "itwiki_2026_glove_300d=$REPO_DIR/artifacts/itwiki_2026_glove_300d/vectors_300d.txt.gz" \
    --benchmarks-dir "$BENCH_DIR" \
    --rdm-words "$RDM_WORDS" \
    --output "$OUTPUT_JSON" \
    --per-model-dir "$REPO_DIR/artifacts" \
    --export-rdm-submatrices "$EXPORT_RDM_DIR"

ls -lh "$OUTPUT_JSON" "$EXPORT_RDM_DIR"
echo "Intrinsic benchmark job completed cleanly at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
