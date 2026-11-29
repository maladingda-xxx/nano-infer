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

backend="${NANOINFER_CHAT_BACKEND:-native}"
explicit_native=0
filtered=()
while (($#)); do
  case "$1" in
    --cpu)
      backend=cpu
      shift
      ;;
    --gpu|--native)
      backend=native
      explicit_native=1
      shift
      ;;
    --backend)
      backend="${2:?--backend requires native or cpu}"
      [[ "$backend" == native ]] && explicit_native=1
      shift 2
      ;;
    --backend=*)
      backend="${1#*=}"
      [[ "$backend" == native ]] && explicit_native=1
      shift
      ;;
    *)
      filtered+=("$1")
      shift
      ;;
  esac
done
case "$backend" in
  native|cpu) ;;
  *)
    printf '未知后端：%s（可选 native 或 cpu）\n' "$backend" >&2
    exit 2
    ;;
esac

export PYTHONPATH="$project_dir:$reference_cache/dependencies${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONIOENCODING=utf-8:surrogateescape
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$reference_cache/xdg" HF_HOME="$reference_cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_ASSETS_CACHE="$HF_HOME/assets" HF_XET_CACHE="$HF_HOME/xet"
export TMPDIR="$reference_cache/tmp"
mkdir -p -- "$TMPDIR"

# WSL pseudoterminals start with iutf8 off, so Backspace erases one byte of a
# multi-byte character and leaves an invalid UTF-8 sequence. Interactive input()
# uses the kernel line discipline, so enable UTF-8 erase for this terminal.
if [[ -t 0 ]] && command -v stty >/dev/null 2>&1; then
  stty iutf8 2>/dev/null || true
fi

find_native_binary() {
  local candidate
  if [[ -n "${NANOINFER_NATIVE_BINARY:-}" ]]; then
    if [[ -x "$NANOINFER_NATIVE_BINARY" ]]; then
      printf '%s\n' "$NANOINFER_NATIVE_BINARY"
      return 0
    fi
    printf 'NANOINFER_NATIVE_BINARY 不可执行：%s\n' "$NANOINFER_NATIVE_BINARY" >&2
    return 1
  fi
  for candidate in \
    "$project_dir/build-native-clean/qwen_chat" \
    "$project_dir/build-chat/qwen_chat" \
    "$project_dir/build-phase03/qwen_chat" \
    "$project_dir/build/qwen_chat"; do
    if [[ -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

gpu_available() {
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}

build_native() {
  local build_dir="${NANOINFER_BUILD_DIR:-$project_dir/build-chat}"
  local arch="${NANOINFER_CUDA_ARCHITECTURES:-}"
  local jobs
  jobs="$(nproc 2>/dev/null || echo 4)"
  if [[ -z "$arch" ]]; then
    arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. ' || true)"
  fi
  if ! command -v cmake >/dev/null 2>&1 || ! command -v nvcc >/dev/null 2>&1; then
    printf '未找到 cmake 或 nvcc，无法构建原生 GPU 引擎。\n' >&2
    return 1
  fi
  printf '首次运行：正在构建原生 GPU 引擎（%s）…\n' "$build_dir" >&2
  mkdir -p -- "$build_dir/nvcc-tmp"
  local configure=(-S "$project_dir" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release)
  [[ -n "$arch" ]] && configure+=("-DCMAKE_CUDA_ARCHITECTURES=$arch")
  if ! TMPDIR="$build_dir/nvcc-tmp" cmake "${configure[@]}" >&2; then
    printf 'CMake 配置失败。\n' >&2
    return 1
  fi
  if ! TMPDIR="$build_dir/nvcc-tmp" cmake --build "$build_dir" --target qwen_chat -j "$jobs" >&2; then
    printf '原生 GPU 引擎构建失败。\n' >&2
    return 1
  fi
  printf '%s\n' "$build_dir/qwen_chat"
}

if [[ "$backend" == native ]]; then
  binary="$(find_native_binary || true)"
  if [[ -z "$binary" ]]; then
    if ! gpu_available; then
      if ((explicit_native)); then
        printf '未检测到可用的 NVIDIA GPU。\n' >&2
        exit 1
      fi
      printf '未检测到可用的 NVIDIA GPU，回退到 CPU Reference。\n' >&2
      backend=cpu
    elif ! binary="$(build_native)"; then
      if ((explicit_native)); then
        exit 1
      fi
      printf '原生 GPU 引擎不可用，回退到 CPU Reference。\n' >&2
      backend=cpu
    fi
  fi
fi

if [[ "$backend" == native ]]; then
  exec "$python" -B -P -m nano_infer.chat --backend native --binary "$binary" "${filtered[@]}"
fi
exec "$python" -B -P -m nano_infer.chat --backend cpu "${filtered[@]}"
