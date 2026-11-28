#!/usr/bin/env bash
set -euo pipefail

project_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
reference_cache="$project_dir/.cache/reference"
python="${NANOINFER_PYTHON:-$HOME/ai_infra/.venv/bin/python}"
if [[ -z "${NANOINFER_PYTHON:-}" && ! -x "$python" ]]; then
  python="$project_dir/.venv/bin/python"
fi
if [[ ! -f "$python" || ! -x "$python" ]]; then
  printf '找不到可执行的 Python：%s\n请将 NANOINFER_PYTHON 指向已有的 Python 环境。\n' "$python" >&2
  exit 1
fi

export PYTHONPATH="$project_dir:$reference_cache/dependencies${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$reference_cache/xdg" HF_HOME="$reference_cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_ASSETS_CACHE="$HF_HOME/assets" HF_XET_CACHE="$HF_HOME/xet"
export TMPDIR="$reference_cache/tmp"
mkdir -p -- "$TMPDIR"

exec "$python" -B -P -m nano_infer.chat "$@"
