#!/usr/bin/env bash
set -euo pipefail

APPLY_SYSCTL=0
for arg in "$@"; do
    case "$arg" in
        --apply-sysctl) APPLY_SYSCTL=1 ;;
        -h|--help)
            echo "Usage: $0 [--apply-sysctl]"
            echo "  --apply-sysctl  Write vm.swappiness=100 to /etc/sysctl.d/99-local-assistant.conf"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
cd "$REPO_ROOT"

echo "[1/6] Checking apt build dependencies..."
APT_PKGS=(
    cmake build-essential pkg-config libcurl4-openssl-dev
    portaudio19-dev libasound2-dev git curl
)
MISSING_PKGS=()
for pkg in "${APT_PKGS[@]}"; do
    if ! dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -qx "install ok installed"; then
        MISSING_PKGS+=("$pkg")
    fi
done
if (( ${#MISSING_PKGS[@]} > 0 )); then
    sudo apt-get update
    sudo apt-get install -y "${MISSING_PKGS[@]}"
fi

echo "[2/6] Checking zram0 swappiness policy..."
SYSCTL_FILE="/etc/sysctl.d/99-local-assistant.conf"
if (( APPLY_SYSCTL == 1 )); then
    printf 'vm.swappiness=100\n' | sudo tee "$SYSCTL_FILE" >/dev/null
    sudo sysctl -p "$SYSCTL_FILE"
else
    echo "Skipping sysctl update (pass --apply-sysctl to apply automatically)."
    echo "Manual command: printf 'vm.swappiness=100\n' | sudo tee $SYSCTL_FILE && sudo sysctl -p $SYSCTL_FILE"
fi

echo "[3/6] Setting up Python 3.12 virtual environment..."
if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv is not installed or not in PATH." >&2
    exit 1
fi
if [[ ! -d .venv ]]; then
    uv venv --python 3.12 .venv
fi
VENV_PY_VER="$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$VENV_PY_VER" != "3.12" ]]; then
    echo "Error: .venv uses Python $VENV_PY_VER, expected 3.12. Remove .venv and re-run." >&2
    exit 1
fi
uv pip install --python .venv/bin/python -e '.[audio,dev]'
# openwakeword declares broken Linux tflite-runtime; runtime deps are provided by .[audio]
uv pip install --python .venv/bin/python --no-deps 'openwakeword==0.6.0'

echo "[4/6] Fetching openWakeWord ONNX models & legacy assets..."
WW_DIR="$REPO_ROOT/models/wake_words"
mkdir -p "$WW_DIR" "$REPO_ROOT/audio/fillers" "$REPO_ROOT/logs"

OWW_BASE_URL="https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
for model_file in melspectrogram.onnx embedding_model.onnx hey_jarvis_v0.1.onnx; do
    dest="$WW_DIR/$model_file"
    if [[ ! -f "$dest" ]]; then
        curl -fsSL --retry 3 -o "${dest}.tmp" "$OWW_BASE_URL/$model_file"
        mv "${dest}.tmp" "$dest"
    fi
done

OWW_MODELS_DIR="$(.venv/bin/python -c 'import pathlib, openwakeword; print(pathlib.Path(openwakeword.__file__).resolve().parent / "resources" / "models")')"
mkdir -p "$OWW_MODELS_DIR"
for feature_model in melspectrogram.onnx embedding_model.onnx; do
    cp -f "$WW_DIR/$feature_model" "$OWW_MODELS_DIR/$feature_model"
done

copy_legacy_asset() {
    local rel_path="$1" filename="$2" dest="$3" legacy_dir="$REPO_ROOT/../Home_Assistant"
    if [[ -f "$dest" ]]; then return 0; fi
    if [[ -f "$legacy_dir/$rel_path" ]]; then
        cp "$legacy_dir/$rel_path" "$dest"
        return 0
    fi
    if [[ -d "$legacy_dir" ]]; then
        local found
        found="$(find "$legacy_dir" -maxdepth 4 \( -name .venv -o -name .git \) -prune -o -name "$filename" -print -quit || true)"
        if [[ -n "$found" ]]; then
            cp "$found" "$dest"
            return 0
        fi
    fi
    echo "WARNING: Missing $dest (not found in $legacy_dir/$rel_path)." >&2
}

copy_legacy_asset "models/wake_words/hey_babe.onnx" "hey_babe.onnx" "$WW_DIR/hey_babe.onnx"
copy_legacy_asset "tools/rooster_alarm.wav" "rooster_alarm.wav" "$REPO_ROOT/audio/rooster_alarm.wav"

echo "[5/6] Cloning/updating and compiling llama.cpp..."
LLAMA_DIR="$REPO_ROOT/vendor/llama.cpp"
mkdir -p "$REPO_ROOT/vendor"
if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    rm -rf "$LLAMA_DIR"
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
else
    git -C "$LLAMA_DIR" pull --ff-only
fi
# Cap parallel build jobs at -j 2 to avoid OOM on 4 GB Pi 5
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build "$LLAMA_DIR/build" --config Release --target llama-server llama-bench -j 2

echo "[6/6] Running triple-libonnxruntime import-order & InferenceSession check..."
.venv/bin/python - <<'PY'
import onnxruntime  # Must load first to avoid libonnxruntime.so symbol collision
import sherpa_onnx
import moonshine_voice
import ptts
from openwakeword.model import Model

oww = Model(
    wakeword_models=["models/wake_words/hey_jarvis_v0.1.onnx"],
    inference_framework="onnx",
)
print(f"onnxruntime={onnxruntime.__version__}")
print(f"sherpa_onnx={sherpa_onnx.__version__}")
print(f"moonshine_voice={getattr(moonshine_voice, '__version__', 'ok')}")
print(f"ptts={getattr(ptts, '__version__', 'ok')}")
print(f"oww_models={list(oww.models.keys())}")
PY

echo "Phase 0 setup complete."
