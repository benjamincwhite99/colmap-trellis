#!/usr/bin/env bash
# =============================================================================
# ReconViaGen sm_120 rebuild — RTX 5070 Ti / Blackwell, WSL2
#
# The venv ReconViaGen was set up with (~/.venvs/reconviagen, torch 2.4.0+cu121)
# was pinned to match Modal's L4 workers and has no compiled kernels for
# sm_120. This builds a parallel venv (~/.venvs/reconviagen-sm120) on the same
# proven torch build aiworker already validated on this exact GPU
# (torch==2.12.1+cu132), keeping every other ReconViaGen pin unchanged.
#
# Scope note: base generation (formats=["mesh"], no Gaussian/texture pass)
# never imports nvdiffrast or diff_gaussian_rasterization (renderers/__init__.py
# only lazy-loads them via __getattr__) and ATTN_BACKEND=xformers means
# flash-attn is never needed either (trellis/modules/attention/__init__.py
# reads ATTN_BACKEND from env). So this build skips all three rather than
# rebuilding them from source for sm_120 — narrower scope than aiworker's
# TRELLIS.2 build, which does need the render path.
#
# Idempotent stamped steps, same pattern as aiworker/setup_env.sh.
# =============================================================================
set -euo pipefail

AIW_HOME="$HOME/.venvs/reconviagen-sm120"
PY_BIN=python3.10
VENV="$AIW_HOME"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
RECONVIAGEN_ROOT="$HOME/reconviagen"
STAMPS="$HOME/.stamps-reconviagen-sm120"
LOG="$HOME/build_reconviagen_sm120.log"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export CXX=g++
if [ -d /usr/lib/wsl/lib ]; then
    export LIBRARY_PATH="/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export MAX_JOBS="${MAX_JOBS:-12}"

mkdir -p "$STAMPS"
exec > >(tee -a "$LOG") 2>&1
echo "=== build_reconviagen_sm120.sh $(date -Is) ==="

step() {
    local name="$1" fn="$2"
    if [ -f "$STAMPS/$name" ] && [ "${FORCE_STEP:-}" != "$name" ]; then
        echo "[skip] $name (stamped)"
        return 0
    fi
    echo "=== [step] $name ==="
    local t0=$SECONDS
    "$fn"
    touch "$STAMPS/$name"
    echo "=== [done] $name in $((SECONDS - t0))s ==="
}

make_venv() {
    [ -x "$PY" ] || "$PY_BIN" -m venv "$VENV"
    "$PIP" install --upgrade pip wheel setuptools
    "$PY" --version
}

install_torch() {
    "$PIP" install torch==2.12.1 torchvision==0.27.1 \
        --index-url https://download.pytorch.org/whl/cu132
    "$PY" -c "import torch; print(f'[diag] torch={torch.__version__} cuda={torch.version.cuda} sm={torch.cuda.get_device_capability()}')"
}

install_pydeps() {
    "$PIP" install \
        pillow==10.4.0 imageio==2.36.1 imageio-ffmpeg==0.5.1 \
        tqdm==4.67.1 easydict==1.13 opencv-python-headless==4.10.0.84 ninja \
        scipy==1.14.1 rembg==2.0.60 onnxruntime==1.20.1 trimesh==4.5.3 open3d \
        xatlas==0.0.9 pyvista==0.44.2 pymeshfix==0.17.0 igraph==0.11.8 \
        transformers==4.46.3 einops==0.8.1 huggingface_hub==0.33.4 \
        lpips==0.1.4 kornia==0.8.2 pydantic==2.10.6 dreamsim==0.2.1 \
        gradio==4.44.1 gradio_litmodel3d==0.0.1 spaces==0.37.1 \
        roma matplotlib timm \
        "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
    "$PY" -c "import cv2, trimesh, pymeshfix, open3d, transformers, einops; print('[diag] core deps ok')"
}

install_xformers() {
    "$PIP" install packaging ninja wheel
    local check='import xformers, xformers._cpp_lib as c; assert c._cpp_library_load_exception is None, c._cpp_library_load_exception; print(f"[diag] xformers={xformers.__version__} CUDA extension OK")'
    if "$PY" -c "$check" 2>/dev/null; then
        return 0
    fi
    "$PIP" uninstall -y xformers >/dev/null 2>&1 || true
    "$PIP" install --no-deps xformers \
        --index-url https://download.pytorch.org/whl/cu132 || true
    if ! "$PY" -c "$check"; then
        echo "[xformers] no compatible cu132 wheel; building against the pinned torch"
        "$PIP" uninstall -y xformers >/dev/null 2>&1 || true
        "$PIP" install -v --no-deps --no-build-isolation \
            --no-binary xformers xformers
        "$PY" -c "$check"
    fi
}

install_spconv() {
    # spconv-cu120==2.3.6 / cumm-cu120==0.4.11 (ReconViaGen's own pin) crashes with
    # SIGFPE on sm_120 (Blackwell) inside a real conv kernel launch -- a genuine gap
    # in that old cumm build's per-arch launch-parameter tables, not a config issue.
    # cumm-cu126==0.8.2 / spconv-cu126==2.3.8 (newer upstream release, --no-deps so
    # it can't drag in a mismatched cu12.6 cublas/cudnn next to the pinned cu132
    # torch stack) works cleanly on this GPU -- confirmed via a live conv smoke test.
    "$PIP" install --no-deps spconv-cu126==2.3.8 cumm-cu126==0.8.2
    "$PY" -c "
import torch, spconv.pytorch as spconv
x = spconv.SparseConvTensor(
    torch.randn(4, 8, device='cuda'),
    torch.tensor([[0,1,1,1],[0,2,2,2],[0,3,3,3],[0,4,4,4]], dtype=torch.int32, device='cuda'),
    spatial_shape=[8,8,8], batch_size=1)
conv = spconv.SparseConv3d(8, 16, 3, padding=1).cuda()
y = conv(x)
print('[diag] spconv sm_120 smoke OK, out shape', y.features.shape)
"
}

build_nvdiffrast() {
    # trellis/pipelines/samplers/flow_euler.py -> trellis.utils -> postprocessing_utils.py
    # imports nvdiffrast.torch eagerly at module level, so it's required just to
    # `import trellis` at all, even though base generation (formats=["mesh"]) never
    # calls into the render path. Same source build aiworker/setup_env.sh already
    # proved works on this GPU (v0.4.0, TORCH_CUDA_ARCH_LIST=12.0).
    local src="$HOME/.cache-reconviagen-sm120-src"
    mkdir -p "$src"
    rm -rf "$src/nvdiffrast"
    git clone --depth 1 -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git "$src/nvdiffrast"
    "$PIP" install --no-build-isolation "$src/nvdiffrast"
    "$PY" -c "import nvdiffrast; print('[diag] nvdiffrast ok')"
}

smoke_reconviagen_import() {
    ATTN_BACKEND=xformers "$PY" -c "
import sys, os
sys.path.insert(0, '$RECONVIAGEN_ROOT')
os.chdir('$RECONVIAGEN_ROOT')
import torch
from trellis.pipelines import TrellisVGGTTo3DPipeline
print('[diag] trellis import OK, torch', torch.__version__, torch.cuda.get_device_capability())
"
}

step venv         make_venv
step torch        install_torch
step pydeps       install_pydeps
step xformers     install_xformers
step spconv       install_spconv
step nvdiffrast   build_nvdiffrast
step import_smoke smoke_reconviagen_import

echo "=== sm_120 ReconViaGen venv ready: $VENV ==="
