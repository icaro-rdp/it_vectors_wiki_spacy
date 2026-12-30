#!/bin/bash
#SBATCH --job-name=itwiki_glove_50d
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=all-compute-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#
# Run pre-built portable stanfordnlp/GloVe (52f7dbc5) binaries (compiled once
# on the login node with gnu15/15.2.0 + -march=x86-64-v2 because DIPSEN compute
# nodes omit glibc-devel and make) to train strictly native 50D Italian
# Wikipedia GloVe vectors (itwiki_2026_glove_50d) on DIPSEN all-compute-cpu.
#
# Submit from repository root after building work/glove_build and `mkdir -p logs`:
#   sbatch slurm/train_glove_50d.slurm

set -euo pipefail

# Lmod is not initialized in batch shells.
source /opt/ohpc/admin/lmod/lmod/init/bash
source /etc/profile.d/zz-ohpc-modulepath.sh
module purge
module load gnu15/15.2.0

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO_DIR="${SLURM_SUBMIT_DIR:-$HOME/icaro_projects/it_vectors_wiki_spacy}"
WORK_DIR="${WORK_DIR:-$HOME/icaro_projects/it_vectors_wiki_spacy/work}"
VECTOR_SIZE="${VECTOR_SIZE:-50}"
MODEL_NAME="${MODEL_NAME:-itwiki_2026_glove_${VECTOR_SIZE}d}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$REPO_DIR/artifacts/${MODEL_NAME}}"
SKIP_COOCCUR="${SKIP_COOCCUR:-0}"
SHARED_VOCAB_FILE="${SHARED_VOCAB_FILE:-$REPO_DIR/artifacts/itwiki_2026_glove_50d/vocab.txt}"
CORPUS="${CORPUS:-$WORK_DIR/wiki_it_2026_tokenized.txt}"
PREPROCESS_STATS="${PREPROCESS_STATS:-$WORK_DIR/preprocess_stats.json}"
DUMP_PATH="${DUMP_PATH:-$WORK_DIR/raw/itwiki-20261201-pages-articles.xml.bz2}"
DUMP_ID="${DUMP_ID:-itwiki-20261201}"
DUMP_SHA1="${DUMP_SHA1:-fd849d2ca2b72c1b20d02e8b3e8e4e55106b2dab}"
DUMP_SHA256="${DUMP_SHA256:-0452b62b1d9463a53615a5929b41a29870836202058999e1d8caa82695c97b61}"

MIN_FREE_GB="${MIN_FREE_GB:-130}"
CPU_ARCH_FLAGS="${CPU_ARCH_FLAGS:--march=x86-64-v2}"
VOCAB_MIN_COUNT="${VOCAB_MIN_COUNT:-5}"
WINDOW_SIZE="${WINDOW_SIZE:-15}"
X_MAX="${X_MAX:-10}"
MAX_ITER="${MAX_ITER:-15}"
BINARY="${BINARY:-0}"
WRITE_HEADER="${WRITE_HEADER:-1}"
MEMORY="${MEMORY:-64.0}"
VERBOSE="${VERBOSE:-2}"
NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

JOB_ID="${SLURM_JOB_ID:-local}"
NODE_NAME="$(hostname)"
BUILD_DIR="${GLOVE_BUILD_DIR:-$WORK_DIR/glove_build}"
VOCAB_FILE="$ARTIFACT_DIR/vocab.txt"
TRAIN_LOG="$ARTIFACT_DIR/train.log"
MANIFEST_FILE="$ARTIFACT_DIR/manifest.json"
COOCCURRENCE_FILE="$WORK_DIR/cooccurrence.bin"
COOCCURRENCE_SHUF_FILE="$WORK_DIR/cooccurrence.shuf.bin"
OVERFLOW_PREFIX="$WORK_DIR/glove_tmp/overflow"
TEMP_SHUFFLE_PREFIX="$WORK_DIR/glove_tmp/temp_shuffle"
SAVE_FILE_PREFIX="$WORK_DIR/vectors_${VECTOR_SIZE}d"
VECTORS_TXT="${SAVE_FILE_PREFIX}.txt"
VECTORS_GZ="$ARTIFACT_DIR/vectors_${VECTOR_SIZE}d.txt.gz"

echo "Job ${JOB_ID} on ${NODE_NAME}, CPUs: ${NUM_THREADS}, MEM: ${SLURM_MEM_PER_NODE:-unset}"
echo "REPO_DIR=${REPO_DIR}"
echo "WORK_DIR=${WORK_DIR}"
echo "ARTIFACT_DIR=${ARTIFACT_DIR}"
echo "CORPUS=${CORPUS}"

mkdir -p "$WORK_DIR/glove_tmp" "$ARTIFACT_DIR" "$REPO_DIR/logs"

# Mandatory pre-flight free-space guard on WORK_DIR filesystem.
AVAIL_GB=$(df -BG --output=avail "$WORK_DIR" | tail -n 1 | tr -dc '0-9')
echo "Available space on WORK_DIR filesystem: ${AVAIL_GB}G (minimum required: ${MIN_FREE_GB}G)"
if (( AVAIL_GB < MIN_FREE_GB )); then
    echo "ERROR: Insufficient disk space (${AVAIL_GB}G < ${MIN_FREE_GB}G) on $WORK_DIR" >&2
    exit 1
fi

if [[ "$SKIP_COOCCUR" == "1" ]]; then
    if [[ ! -s "$SHARED_VOCAB_FILE" ]]; then
        echo "ERROR: SKIP_COOCCUR=1 but shared vocab file missing or empty: $SHARED_VOCAB_FILE" >&2
        exit 1
    fi
    if [[ ! -s "$COOCCURRENCE_SHUF_FILE" ]]; then
        echo "ERROR: SKIP_COOCCUR=1 but cooccurrence.shuf.bin missing or empty: $COOCCURRENCE_SHUF_FILE" >&2
        exit 1
    fi
else
    if [[ ! -s "$CORPUS" ]]; then
        echo "ERROR: Tokenized corpus missing or empty: $CORPUS" >&2
        exit 1
    fi
fi

for tool in gcc pigz git; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "ERROR: Required tool not found on PATH: $tool" >&2
        exit 1
    fi
done

cd "$REPO_DIR"
if command -v uv >/dev/null 2>&1; then
    PYTHON_CMD=(uv run --no-sync python)
else
    PYTHON_CMD=("$REPO_DIR/.venv/bin/python")
fi

GCC_VERSION="$(gcc --version | head -n 1)"
FORK_COMMIT="$(git -C "$REPO_DIR" rev-parse HEAD)"
GLOVE_COMMIT="$(git -C "$REPO_DIR/GloVe" rev-parse HEAD)"

echo "GCC_VERSION=${GCC_VERSION}"
echo "FORK_COMMIT=${FORK_COMMIT}"
echo "GLOVE_COMMIT=${GLOVE_COMMIT}"
echo "CPU_ARCH_FLAGS=${CPU_ARCH_FLAGS}"

# Verify pre-built GloVe executables exist (built once on login node because
# DIPSEN compute nodes omit glibc-devel and make).
for bin in vocab_count cooccur shuffle glove; do
    if [[ ! -x "$BUILD_DIR/$bin" ]]; then
        echo "ERROR: Missing executable $BUILD_DIR/$bin" >&2
        echo "Build once on login node:" >&2
        echo "  module load gnu15/15.2.0 && mkdir -p \"$BUILD_DIR\" && make -C \"$REPO_DIR/GloVe\" BUILDDIR=\"$BUILD_DIR\" CPU_ARCHITECTURE_FLAGS=\"$CPU_ARCH_FLAGS\"" >&2
        exit 1
    fi
done

JOB_START_SECONDS=$SECONDS
BUILD_SECONDS=0

CMD_VOCAB="$BUILD_DIR/vocab_count -min-count $VOCAB_MIN_COUNT -verbose $VERBOSE < $CORPUS > $VOCAB_FILE"
CMD_COOCCUR="$BUILD_DIR/cooccur -memory $MEMORY -vocab-file $VOCAB_FILE -verbose $VERBOSE -window-size $WINDOW_SIZE -overflow-file $OVERFLOW_PREFIX < $CORPUS > $COOCCURRENCE_FILE"
CMD_SHUFFLE="$BUILD_DIR/shuffle -memory $MEMORY -verbose $VERBOSE -temp-file $TEMP_SHUFFLE_PREFIX < $COOCCURRENCE_FILE > $COOCCURRENCE_SHUF_FILE"
CMD_GLOVE="$BUILD_DIR/glove -save-file $SAVE_FILE_PREFIX -threads $NUM_THREADS -input-file $COOCCURRENCE_SHUF_FILE -x-max $X_MAX -iter $MAX_ITER -vector-size $VECTOR_SIZE -binary $BINARY -vocab-file $VOCAB_FILE -verbose $VERBOSE -write-header $WRITE_HEADER"

{
    echo "=== GloVe Native ${VECTOR_SIZE}D Training Log ==="
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "job_id=${JOB_ID}"
    echo "node=${NODE_NAME}"
    echo "fork_commit=${FORK_COMMIT}"
    echo "glove_commit=${GLOVE_COMMIT}"
    echo "gcc_version=${GCC_VERSION}"
    echo "cpu_arch_flags=${CPU_ARCH_FLAGS}"
    echo "corpus=${CORPUS}"
    echo "memory_gb=${MEMORY} num_threads=${NUM_THREADS}"
    echo "vector_size=${VECTOR_SIZE} vocab_min_count=${VOCAB_MIN_COUNT} window_size=${WINDOW_SIZE} x_max=${X_MAX} max_iter=${MAX_ITER} binary=${BINARY} write_header=${WRITE_HEADER}"
    echo "build_seconds=${BUILD_SECONDS}"
} > "$TRAIN_LOG"

if [[ "$SKIP_COOCCUR" == "1" ]]; then
    if [[ "$SHARED_VOCAB_FILE" != "$VOCAB_FILE" ]]; then
        cp "$SHARED_VOCAB_FILE" "$VOCAB_FILE"
    fi
    if [[ ! -s "$VOCAB_FILE" ]]; then
        echo "ERROR: vocab.txt is missing or empty" >&2
        exit 1
    fi
    if grep -q '^<unk> ' "$VOCAB_FILE"; then
        echo "ERROR: Literal '<unk>' token found in $VOCAB_FILE; glove.c save_params will reject it" >&2
        exit 1
    fi
    VOCAB_COUNT=$(wc -l < "$VOCAB_FILE")
    COOCCUR_BYTES=$(stat -c %s "$COOCCURRENCE_SHUF_FILE")
    if (( COOCCUR_BYTES <= 0 || COOCCUR_BYTES % 16 != 0 )); then
        echo "ERROR: Invalid cooccurrence.shuf.bin byte size: ${COOCCUR_BYTES}" >&2
        exit 1
    fi
    COOCCUR_RECORDS=$(( COOCCUR_BYTES / 16 ))
    VOCAB_SECONDS=0
    COOCCUR_SECONDS=0
    SHUFFLE_SECONDS=0
    CMD_VOCAB="skipped (reused shared vocab.txt and cooccurrence.shuf.bin from 50D run)"
    CMD_COOCCUR="skipped (reused shared vocab.txt and cooccurrence.shuf.bin from 50D run)"
    CMD_SHUFFLE="skipped (reused shared vocab.txt and cooccurrence.shuf.bin from 50D run)"
    echo "[$(date -u +%H:%M:%S)] Stage 1-3 skipped: reusing shared vocab.txt (vocab_size=${VOCAB_COUNT}) and cooccurrence.shuf.bin (bytes=${COOCCUR_BYTES}, records=${COOCCUR_RECORDS})" | tee -a "$TRAIN_LOG"
else
    # Stage 1: vocab_count
    echo "[$(date -u +%H:%M:%S)] Stage 1/4: vocab_count" | tee -a "$TRAIN_LOG"
    STAGE_START=$SECONDS
    { "$BUILD_DIR/vocab_count" -min-count "$VOCAB_MIN_COUNT" -verbose "$VERBOSE" < "$CORPUS" > "$VOCAB_FILE"; } 2>&1 | tee -a "$TRAIN_LOG"
    VOCAB_SECONDS=$(( SECONDS - STAGE_START ))

    if [[ ! -s "$VOCAB_FILE" ]]; then
        echo "ERROR: vocab.txt is missing or empty" >&2
        exit 1
    fi
    if grep -q '^<unk> ' "$VOCAB_FILE"; then
        echo "ERROR: Literal '<unk>' token found in $VOCAB_FILE; glove.c save_params will reject it" >&2
        exit 1
    fi
    VOCAB_COUNT=$(wc -l < "$VOCAB_FILE")
    echo "[$(date -u +%H:%M:%S)] vocab_count done in ${VOCAB_SECONDS}s (vocab_size=${VOCAB_COUNT})" | tee -a "$TRAIN_LOG"

    # Stage 2: cooccur
    echo "[$(date -u +%H:%M:%S)] Stage 2/4: cooccur" | tee -a "$TRAIN_LOG"
    STAGE_START=$SECONDS
    { "$BUILD_DIR/cooccur" -memory "$MEMORY" -vocab-file "$VOCAB_FILE" -verbose "$VERBOSE" -window-size "$WINDOW_SIZE" -overflow-file "$OVERFLOW_PREFIX" < "$CORPUS" > "$COOCCURRENCE_FILE"; } 2>&1 | tee -a "$TRAIN_LOG"
    COOCCUR_SECONDS=$(( SECONDS - STAGE_START ))

    COOCCUR_BYTES=$(stat -c %s "$COOCCURRENCE_FILE")
    if (( COOCCUR_BYTES <= 0 || COOCCUR_BYTES % 16 != 0 )); then
        echo "ERROR: Invalid cooccurrence.bin byte size: ${COOCCUR_BYTES}" >&2
        exit 1
    fi
    COOCCUR_RECORDS=$(( COOCCUR_BYTES / 16 ))
    echo "[$(date -u +%H:%M:%S)] cooccur done in ${COOCCUR_SECONDS}s (bytes=${COOCCUR_BYTES}, records=${COOCCUR_RECORDS})" | tee -a "$TRAIN_LOG"
    df -BG "$WORK_DIR" | tee -a "$TRAIN_LOG"

    # Stage 3: shuffle + immediate cooccurrence.bin cleanup
    echo "[$(date -u +%H:%M:%S)] Stage 3/4: shuffle" | tee -a "$TRAIN_LOG"
    STAGE_START=$SECONDS
    { "$BUILD_DIR/shuffle" -memory "$MEMORY" -verbose "$VERBOSE" -temp-file "$TEMP_SHUFFLE_PREFIX" < "$COOCCURRENCE_FILE" > "$COOCCURRENCE_SHUF_FILE"; } 2>&1 | tee -a "$TRAIN_LOG"
    SHUFFLE_SECONDS=$(( SECONDS - STAGE_START ))

    SHUF_BYTES=$(stat -c %s "$COOCCURRENCE_SHUF_FILE")
    if (( SHUF_BYTES <= 0 || SHUF_BYTES != COOCCUR_BYTES )); then
        echo "ERROR: cooccurrence.shuf.bin byte size (${SHUF_BYTES}) != cooccurrence.bin (${COOCCUR_BYTES})" >&2
        exit 1
    fi
    rm -f "$COOCCURRENCE_FILE"
    echo "[$(date -u +%H:%M:%S)] shuffle done in ${SHUFFLE_SECONDS}s (bytes=${SHUF_BYTES}); deleted cooccurrence.bin" | tee -a "$TRAIN_LOG"
    df -BG "$WORK_DIR" | tee -a "$TRAIN_LOG"
fi

# Stage 4: glove
echo "[$(date -u +%H:%M:%S)] Stage 4/4: glove" | tee -a "$TRAIN_LOG"
STAGE_START=$SECONDS
{ "$BUILD_DIR/glove" -save-file "$SAVE_FILE_PREFIX" -threads "$NUM_THREADS" -input-file "$COOCCURRENCE_SHUF_FILE" -x-max "$X_MAX" -iter "$MAX_ITER" -vector-size "$VECTOR_SIZE" -binary "$BINARY" -vocab-file "$VOCAB_FILE" -verbose "$VERBOSE" -write-header "$WRITE_HEADER"; } 2>&1 | tee -a "$TRAIN_LOG"
GLOVE_SECONDS=$(( SECONDS - STAGE_START ))

if [[ ! -s "$VECTORS_TXT" ]]; then
    echo "ERROR: Expected vectors file missing or empty: $VECTORS_TXT" >&2
    exit 1
fi
echo "[$(date -u +%H:%M:%S)] glove done in ${GLOVE_SECONDS}s" | tee -a "$TRAIN_LOG"

# Compress vectors with pigz and verify archive integrity.
STAGE_START=$SECONDS
pigz -p "$NUM_THREADS" -c "$VECTORS_TXT" > "$VECTORS_GZ"
pigz -t "$VECTORS_GZ"
COMPRESS_SECONDS=$(( SECONDS - STAGE_START ))
echo "[$(date -u +%H:%M:%S)] pigz compress + test done in ${COMPRESS_SECONDS}s" | tee -a "$TRAIN_LOG"

TOTAL_WALL_SECONDS=$(( SECONDS - JOB_START_SECONDS ))

STAGE_TIMINGS_JSON=$(cat <<EOF
{"build": ${BUILD_SECONDS}, "vocab_count": ${VOCAB_SECONDS}, "cooccur": ${COOCCUR_SECONDS}, "shuffle": ${SHUFFLE_SECONDS}, "glove": ${GLOVE_SECONDS}, "compress": ${COMPRESS_SECONDS}}
EOF
)

CLI_COMMANDS_JSON=$("${PYTHON_CMD[@]}" -c '
import json, sys
print(json.dumps({
    "build": f"make -C {sys.argv[1]}/GloVe BUILDDIR={sys.argv[2]} CPU_ARCHITECTURE_FLAGS={sys.argv[3]} (pre-built once on login node; compute nodes omit glibc-devel and make)",
    "vocab_count": sys.argv[4],
    "cooccur": sys.argv[5],
    "shuffle": sys.argv[6],
    "glove": sys.argv[7],
}))
' "$REPO_DIR" "$BUILD_DIR" "$CPU_ARCH_FLAGS" "$CMD_VOCAB" "$CMD_COOCCUR" "$CMD_SHUFFLE" "$CMD_GLOVE")

PREPROCESS_ARGS=()
if [[ -f "$PREPROCESS_STATS" ]]; then
    PREPROCESS_ARGS=(--preprocess-stats "$PREPROCESS_STATS")
fi

# Validate compressed vectors (header, vocab alignment, finiteness, gensim load) and write manifest.json.
"${PYTHON_CMD[@]}" "$REPO_DIR/validate_glove_vectors.py" \
    --vectors "$VECTORS_GZ" \
    --expected-dim "$VECTOR_SIZE" \
    --vocab-file "$VOCAB_FILE" \
    --uncompressed-vectors "$VECTORS_TXT" \
    --train-log "$TRAIN_LOG" \
    --manifest-output "$MANIFEST_FILE" \
    --check-gensim \
    --model-name "$MODEL_NAME" \
    --dump-id "$DUMP_ID" \
    --dump-path "$DUMP_PATH" \
    --dump-sha1 "$DUMP_SHA1" \
    --dump-sha256 "$DUMP_SHA256" \
    --fork-commit "$FORK_COMMIT" \
    --glove-commit "$GLOVE_COMMIT" \
    --gcc-version="$GCC_VERSION" \
    --cpu-arch-flags="$CPU_ARCH_FLAGS" \
    --slurm-job-id "$JOB_ID" \
    --node-list "$NODE_NAME" \
    --num-threads "$NUM_THREADS" \
    --memory-gb "$MEMORY" \
    --vocab-min-count "$VOCAB_MIN_COUNT" \
    --window-size "$WINDOW_SIZE" \
    --x-max "$X_MAX" \
    --max-iter "$MAX_ITER" \
    --binary "$BINARY" \
    --write-header "$WRITE_HEADER" \
    --cooccur-bytes "$COOCCUR_BYTES" \
    --cooccur-records "$COOCCUR_RECORDS" \
    --stage-timings-json "$STAGE_TIMINGS_JSON" \
    --cli-commands-json "$CLI_COMMANDS_JSON" \
    --total-wall-seconds "$TOTAL_WALL_SECONDS" \
    "${PREPROCESS_ARGS[@]}"

# Remove only redundant uncompressed vectors.
# Preserve pre-built work/glove_build, cooccurrence.shuf.bin, tokenized corpus,
# and raw dump until #62 sign-off.
rm -f "$VECTORS_TXT"

echo "=== POST-RUN VERIFICATION ==="
ls -lh "$ARTIFACT_DIR"
ls -lh "$WORK_DIR"
df -BG "$WORK_DIR"
echo "Training job completed cleanly at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
