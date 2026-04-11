#!/usr/bin/env bash
#SBATCH --job-name=factscore-ablation
#SBATCH --time=30:00:00
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm_factscore_%j.out
#SBATCH --error=outputs/slurm_factscore_%j.err

set -euo pipefail

###############################################################################
# Parse CLI arguments (passed through by sbatch)
###############################################################################
CONDITION=""
SKIP_SETUP=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --condition)
            CONDITION="$2"
            shift 2
            ;;
        --skip-setup)
            SKIP_SETUP=true
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

###############################################################################
# Configuration — edit these before submitting
###############################################################################
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON_VERSION="3.12"
VENV_DIR="${PROJECT_DIR}/.venv_slurm"

###############################################################################
# 0. Move into the project root
###############################################################################
cd "$PROJECT_DIR"
echo "=== FActScore Ablation on SLURM ==="
echo "Job ID       : ${SLURM_JOB_ID:-local}"
echo "Node         : $(hostname)"
echo "Project dir  : ${PROJECT_DIR}"
echo "Condition    : ${CONDITION:-all}"
echo "Skip setup   : ${SKIP_SETUP}"
echo "Start time   : $(date)"
echo ""

if [ "${SKIP_SETUP}" = true ]; then
    echo "[1-3.5/5] Skipping setup (--skip-setup) — activating existing venv ..."
    source "${VENV_DIR}/bin/activate"
else
    ###########################################################################
    # 1. Load modules (adjust for your cluster's module system)
    ###########################################################################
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

    ###########################################################################
    # 2. Create / activate virtual environment
    ###########################################################################
    if [ ! -d "${VENV_DIR}" ]; then
        echo "[1/5] Creating virtual environment at ${VENV_DIR} ..."
        ${PYTHON} -m venv "${VENV_DIR}"
    else
        echo "[1/5] Reusing existing venv at ${VENV_DIR}"
    fi

    source "${VENV_DIR}/bin/activate"
    pip install --upgrade pip 'setuptools<82' wheel --quiet

    ###########################################################################
    # 3. Install project dependencies
    ###########################################################################
    echo "[2/5] Installing project requirements (slurm-slim) ..."
    pip install -r requirements-slurm.txt --quiet

    # Rebuild regex C extension if it's broken (circular import issue)
    pip install --force-reinstall --no-cache-dir regex --quiet

    # spaCy model needed by FActScore's atomic-fact extractor
    python -m spacy download en_core_web_sm 2>/dev/null || true
    # NLTK tokenizer data needed by atomic_facts.py (sent_tokenize)
    python -c "import nltk; nltk.download('punkt_tab', quiet=True)"

    ###########################################################################
    # 4. Download FActScore data (demos, etc.)
    ###########################################################################
    # FACTSCORE_DATA="${PROJECT_DIR}/.cache/factscore"
    # mkdir -p "${FACTSCORE_DATA}"

    echo "[3.5/5] SKIP Downloading FActScore data (demos, etc.) ..."
    # python factscore/factscore/download_data.py --data_dir "${FACTSCORE_DATA}"
fi

###############################################################################
# 5. Load .env (for OPENROUTER_API_KEY etc.)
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
# 6. Run FActScore ablation
###############################################################################
if [ -n "${CONDITION}" ]; then
    echo "[5/5] Running FActScore for condition: ${CONDITION} ..."
    echo ""
    python scripts/run_factscore_single.py --condition "${CONDITION}" --verbose
else
    echo "[5/5] Running FActScore on ALL ablation results ..."
    echo ""
    python scripts/run_ablation_with_factscore.py --verbose
fi

echo ""
echo "=== Done ==="
echo "End time : $(date)"
if [ -n "${CONDITION}" ]; then
    echo "Results  : see run_dir for ${CONDITION}/factscore_results.json"
else
    echo "Results  :"
    echo "  outputs/ablation_with_factscore.md"
    echo "  outputs/ablation_with_factscore_raw.json"
fi
