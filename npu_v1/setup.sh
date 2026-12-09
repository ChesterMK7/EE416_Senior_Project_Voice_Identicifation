#!/usr/bin/env bash
# Sets up voice_id.py, on an STM32MP2 board or on a PC (CPU only). Safe to re-run.
#
# Board: uses ST's onnxruntime (X-LINUX-AI, has the VSINPU NPU provider) from the system
#        Python; pip never installs a second onnxruntime on top of it.
# PC:    plain pip onnxruntime, CPU only.
#
# Which Python: on OpenSTLinux ST's onnxruntime sits in python3.12's site-packages, while a plain
# `python3` can be a different interpreter (e.g. a Debian 3.11). The script uses the first
# interpreter that can import an onnxruntime with the VSINPU provider. To force one:
#   PYBIN=python3.12 ./setup.sh
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"

warn() { echo "WARNING: $*" >&2; }

on_board=0
if tr '\0' '\n' < /proc/device-tree/compatible 2>/dev/null | grep -qi 'stm32mp2'; then
    on_board=1
    echo "STM32MP2 board detected."
fi

# --- PortAudio / ALSA (needed by sounddevice) ---
if ! ldconfig -p 2>/dev/null | grep -q libportaudio; then
    SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
    if command -v apt-get >/dev/null 2>&1; then
        echo "Installing PortAudio..."
        $SUDO apt-get update -qq
        $SUDO apt-get install -y libportaudio2 || warn "could not install libportaudio2"
    else
        warn "libportaudio not found and no apt-get: add portaudio to your image or install it by hand."
    fi
fi

# --- does a system Python already have onnxruntime with the NPU provider? ---
npu_ort_ok() {   # $1 = interpreter name
    command -v "$1" >/dev/null 2>&1 &&
        "$1" -c "import onnxruntime as o, sys; sys.exit(0 if 'VSINPUExecutionProvider' in o.get_available_providers() else 1)" 2>/dev/null
}
PYBIN="${PYBIN:-}"
has_npu_ort=0
if [ -n "$PYBIN" ]; then
    npu_ort_ok "$PYBIN" && has_npu_ort=1
else
    for c in python3 python3.13 python3.12 python3.11 python3.10; do
        if npu_ort_ok "$c"; then PYBIN="$c"; has_npu_ort=1; break; fi
    done
    PYBIN="${PYBIN:-python3}"
fi
echo "Python: $PYBIN ($("$PYBIN" -c 'import sys; print(sys.version.split()[0])' 2>/dev/null || echo 'not found'))"
if [ "$has_npu_ort" -eq 1 ]; then
    echo "System onnxruntime has the VSINPU (NPU) provider: using it."
elif [ "$on_board" -eq 1 ]; then
    warn "No NPU-enabled onnxruntime on this board. Install ST's X-LINUX-AI packages (on"
    warn "OpenSTLinux 6.2: apt-openstlinux-x-linux-ai-npu, then apt-get install python3-onnxruntime;"
    warn "see https://wiki.st.com/stm32mpu/wiki/X-LINUX-AI_Starter_package) and re-run."
    warn "Continuing with CPU only."
fi

# --- virtualenv ---
# A venv left half-built (Ctrl-C during creation), made with another Python, or made without
# the system packages we now need is not reusable: rebuild it.
want_sys=false; [ "$has_npu_ort" -eq 1 ] && want_sys=true
if [ -d venv ]; then
    have_sys=$(sed -n 's/^include-system-site-packages *= *//p' venv/pyvenv.cfg 2>/dev/null)
    have_py=$(venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)
    want_py=$("$PYBIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)
    if [ ! -x venv/bin/pip ] || [ "$have_sys" != "$want_sys" ] || [ "$have_py" != "$want_py" ]; then
        echo "Existing venv is incomplete or built differently (python ${have_py:-?}, system packages ${have_sys:-?}); rebuilding."
        rm -rf venv
    fi
fi
if [ ! -d venv ]; then
    echo "Creating venv (the pip bootstrap can take a few minutes on the board)..."
    if [ "$has_npu_ort" -eq 1 ]; then
        "$PYBIN" -m venv --system-site-packages venv || { echo "venv failed"; rm -rf venv; exit 1; }
    else
        "$PYBIN" -m venv venv || { echo "venv failed"; rm -rf venv; exit 1; }
    fi
fi
# shellcheck disable=SC1091
source venv/bin/activate
pip install --upgrade pip

if [ "$has_npu_ort" -eq 1 ]; then
    # keep ST's onnxruntime; installing the PyPI one into the venv would hide it
    grep -viE '^\s*(onnxruntime|#)' requirements.txt | grep -v '^\s*$' > /tmp/voice_req.txt
    pip install -r /tmp/voice_req.txt || { echo "pip install failed"; exit 1; }
else
    pip install -r requirements.txt || { echo "pip install failed"; exit 1; }
fi

# --- optional packages: the program degrades without them ---
# kaldi-native-fbank: faster features (voice_id.py has a numpy fallback)
pip install kaldi-native-fbank || warn "kaldi-native-fbank not installed: using the numpy feature code."
# sherpa-onnx: Whisper transcripts, --phrase checks, the --speak voice helper (Piper) and the
# voice-activity detector. It brings its own runtime library, so it does not disturb ST's onnxruntime.
pip install sherpa-onnx || warn "sherpa-onnx not installed: no transcripts / spoken prompts."

# --- tools for `voice_id.py tune` (int8 NPU model, made on the board) ---
if [ "$has_npu_ort" -eq 1 ]; then
    # ST's onnxruntime may lack the quantization tools: give tune its own small venv
    if [ -d venv-quant ] && [ ! -x venv-quant/bin/pip ]; then rm -rf venv-quant; fi
    if [ ! -d venv-quant ]; then "$PYBIN" -m venv venv-quant || { warn "could not make venv-quant"; rm -rf venv-quant; }; fi
    if [ -d venv-quant ]; then
        venv-quant/bin/pip install --upgrade pip
        venv-quant/bin/pip install "onnxruntime==1.19.2" "onnx<1.17" numpy sounddevice \
            || warn "venv-quant install failed: `tune` will not work."
        venv-quant/bin/pip install kaldi-native-fbank || true
    fi
else
    pip install onnx || warn "onnx not installed: `tune` will not work."
fi

# --- models ---
python voice_id.py download || warn "model download failed; check the network and re-run."

echo
python - << 'PY'
import onnxruntime as o
print("onnxruntime providers:", o.get_available_providers())
PY
if ! ls pretrained_models/wespeaker/*_npu.onnx >/dev/null 2>&1; then
    echo
    echo "No NPU model yet. After this, run:  python voice_id.py tune"
    echo "(it also runs by itself the first time you use train/test; ~30 sentences, ~5 minutes.)"
fi
echo
echo "Setup done. Try:"
echo "  python voice_id.py tune      (once: builds the NPU model)"
echo "  python voice_id.py bench     (CPU vs NPU speed)"
echo "  python voice_id.py train --name alice --speak"
echo "  python voice_id.py test"
