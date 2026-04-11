#!/usr/bin/env bash
#SBATCH --job-name=factscore-with-context
#SBATCH --time=30:00:00
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm_factscore_with_context_%j.out
#SBATCH --error=outputs/slurm_factscore_with_context_%j.err

set -euo pipefail

###############################################################################
# Parse CLI arguments (passed through by sbatch)
###############################################################################
CONDITION=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --condition)
            CONDITION="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

###############################################################################
# Configuration
###############################################################################
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON_VERSION="3.12"
VENV_DIR="${PROJECT_DIR}/.venv_slurm"

###############################################################################
# 0. Move into the project root
###############################################################################
cd "$PROJECT_DIR"
echo "=== FActScore with RAG Context on SLURM ==="
echo "Job ID       : ${SLURM_JOB_ID:-local}"
echo "Node         : $(hostname)"
echo "Project dir  : ${PROJECT_DIR}"
echo "Condition    : ${CONDITION:-all}"
echo "Start time   : $(date)"
echo ""

###############################################################################
# 1. Load modules
###############################################################################
if command -v module &>/dev/null; then
    module purge 2>/dev/null || true
    module load python/${PYTHON_VERSION} 2>/dev/null \
        || module load Python/${PYTHON_VERSION} 2>/dev/null \
        || module load python 2>/dev/null \
        || echo "WARN: Could not load a python module — using system python"
fi

PYTHON="$(command -v python${PYTHON_VERSION} 2>/dev/null \
       || command -v python3 2>/dev/null \
       || command -v python 2>/dev/null)"
echo "Using Python : ${PYTHON} ($(${PYTHON} --version 2>&1))"
echo ""

###############################################################################
# 2. Create / activate virtual environment
###############################################################################
if [ ! -d "${VENV_DIR}" ]; then
    echo "[1/5] Creating virtual environment at ${VENV_DIR} ..."
    ${PYTHON} -m venv "${VENV_DIR}"
else
    echo "[1/5] Reusing existing venv at ${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"

###############################################################################
# 3. Install project dependencies
###############################################################################
echo "[2/5] Installing project requirements (slurm-slim) ..."
pip install -r requirements-slurm.txt --quiet

# spaCy model needed by FActScore's atomic-fact extractor
python -m spacy download en_core_web_sm 2>/dev/null || true

###############################################################################
# 4. Load .env (for OPENROUTER_API_KEY etc.)
###############################################################################
if [ -f "${PROJECT_DIR}/.env" ]; then
    echo "[4/5] Loading .env file ..."
    set -a
    source "${PROJECT_DIR}/.env"
    set +a
else
    echo "WARN: No .env file found — make sure API keys are set via environment"
fi

###############################################################################
# 5. Run FActScore with RAG context
###############################################################################
ALL_CONDITIONS=(
    zero_shot
    one_shot
    few_shot_3
    rag_zero_shot_no_reinforcement
    rag_zero_shot
    rag_one_shot
    rag_few_shot_3
)

if [ -n "${CONDITION}" ]; then
    echo "[5/5] Running FActScore (with context) for condition: ${CONDITION} ..."
    echo ""
    python scripts/run_factscore_with_context_single.py --condition "${CONDITION}" --verbose
else
    echo "[5/5] Running FActScore (with context) on ALL ablation conditions ..."
    echo ""
    for cond in "${ALL_CONDITIONS[@]}"; do
        echo "--- ${cond} ---"
        python scripts/run_factscore_with_context_single.py --condition "${cond}" --verbose
        echo ""
    done
fi

echo ""
echo "=== Done ==="
echo "End time : $(date)"
if [ -n "${CONDITION}" ]; then
    echo "Results  : see run_dir for ${CONDITION}/factscore_with_context_results.json"
else
    echo "Results  : factscore_with_context_results.json in each run directory"
fi
