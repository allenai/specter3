#!/usr/bin/env bash
# Create the extra environments of this repository. The main environment (dense training and evaluation) is the one
# you installed this package into; two groups of models need package versions it cannot hold:
#
#   scripts/setup_env.sh late       # SPECTER3-late training; --model late / specter3-late / pplx-late / lateon
#   scripts/setup_env.sh decider    # --model pplx-decider / pplx-decider-flash; needs Python 3.12+ and a Hugging Face
#                                   # token with access to perplexity-ai/pplx-decider-v1.2 (HF_TOKEN or `hf auth login`)
#   scripts/setup_env.sh all
#
# Each goes to .venvs/<name> in the clone (SPECTER3_VENVS=<folder> to put them elsewhere). You never activate them:
# scripts/evaluate.py starts .venvs/<name>/bin/python by itself for the models that need it, and the late-interaction
# trainer is launched as `.venvs/late/bin/torchrun ...`. Re-running the script updates an existing environment.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENVS=${SPECTER3_VENVS:-$ROOT/.venvs}
PYTHON=${PYTHON:-python3}

make_venv() {   # make_venv <dir>: sets PIP to the environment's installer
  if command -v uv >/dev/null 2>&1; then
    [ -x "$1/bin/python" ] || uv venv --python "$PYTHON" "$1"
    PIP=(uv pip install --python "$1/bin/python")
  else
    [ -x "$1/bin/python" ] || "$PYTHON" -m venv "$1"
    PIP=("$1/bin/python" -m pip install)
  fi
}

setup_late() {
  make_venv "$VENVS/late"
  "${PIP[@]}" -e "$ROOT[datasets]"
  "${PIP[@]}" -U -r "$ROOT/envs/late.txt"
  "$VENVS/late/bin/python" -c "from sentence_transformers import MultiVectorEncoder; print('late environment ready:', '$VENVS/late')"
}

setup_decider() {
  make_venv "$VENVS/decider"
  "$VENVS/decider/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 12))' \
    || { echo "pplx-decider needs Python 3.12+: rerun with PYTHON=python3.12 after removing $VENVS/decider" >&2; exit 1; }
  "${PIP[@]}" "huggingface-hub==1.31.0"
  # The package is the same in the 27B and the flash repository; only source/ is downloaded here (the weights on first use).
  "$VENVS/decider/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download('perplexity-ai/pplx-decider-v1.2', allow_patterns=['source/*', 'source/**'], local_dir='$VENVS/decider-source')"
  "${PIP[@]}" "$VENVS/decider-source/source[fast]"
  "${PIP[@]}" --no-deps -e "$ROOT"
  "${PIP[@]}" -r "$ROOT/envs/decider.txt"
  "$VENVS/decider/bin/python" -c "import pplx_decider, specter3.eval.rank; print('decider environment ready:', '$VENVS/decider')"
}

case "${1:-}" in
  late) setup_late ;;
  decider) setup_decider ;;
  all) setup_late; setup_decider ;;
  *) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
