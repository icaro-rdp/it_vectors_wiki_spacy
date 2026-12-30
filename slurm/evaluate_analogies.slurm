#!/bin/bash
#SBATCH --job-name=itwiki_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=all-compute-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#
# Evaluate trained GloVe vectors on questions-words-ITA.txt across all three
# standardized gensim 4.x analogy configurations plus nearest-neighbor probes.
#
# Example:
#   sbatch --export=ALL,VECTOR_SIZE=50 slurm/evaluate_analogies.slurm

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
VECTOR_SIZE="${VECTOR_SIZE:-50}"
MODEL_NAME="${MODEL_NAME:-itwiki_2026_glove_${VECTOR_SIZE}d}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$REPO_DIR/artifacts/${MODEL_NAME}}"
VECTORS_PATH="${VECTORS_PATH:-$ARTIFACT_DIR/vectors_${VECTOR_SIZE}d.txt.gz}"
QUESTIONS_PATH="${QUESTIONS_PATH:-$REPO_DIR/questions-words-ITA.txt}"
OUTPUT_JSON="${OUTPUT_JSON:-$ARTIFACT_DIR/analogy_eval.json}"

echo "Job ${SLURM_JOB_ID:-local} on $(hostname), CPUs: ${SLURM_CPUS_PER_TASK:-unset}, MEM: ${SLURM_MEM_PER_NODE:-unset}"
echo "MODEL_NAME=${MODEL_NAME}"
echo "VECTORS_PATH=${VECTORS_PATH}"
echo "OUTPUT_JSON=${OUTPUT_JSON}"

if [[ ! -s "$VECTORS_PATH" ]]; then
    echo "ERROR: Vectors file missing or empty: $VECTORS_PATH" >&2
    exit 1
fi

cd "$REPO_DIR"
if command -v uv >/dev/null 2>&1; then
    PYTHON_CMD=(uv run --no-sync python)
else
    PYTHON_CMD=("$REPO_DIR/.venv/bin/python")
fi

"${PYTHON_CMD[@]}" "$REPO_DIR/evaluate_analogies.py" \
    --vectors "$VECTORS_PATH" \
    --questions "$QUESTIONS_PATH" \
    --output "$OUTPUT_JSON" \
    --model-name "$MODEL_NAME"

ls -lh "$OUTPUT_JSON"
echo "Evaluation job completed cleanly at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
