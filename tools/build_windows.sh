#!/usr/bin/env bash
# Build a standalone Windows folder with PyInstaller.
#   tools/build_windows.sh          -> dist/Darkframe/Darkframe.exe
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/Scripts/python.exe"
PYINSTALLER_VER="6.22.3"
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$(cygpath -w "$PY" 2>/dev/null || echo "$PY")" "pyinstaller==$PYINSTALLER_VER"
else
    "$PY" -m pip install "pyinstaller==$PYINSTALLER_VER"
fi
if [ ! -f "$ROOT/Darkframe.spec" ]; then
    echo "ERROR: Darkframe.spec is missing; it is tracked in git and required for reproducible builds." >&2
    exit 1
fi
if [ -f "$ROOT/Darkframe.spec" ]; then
    # Local spec bundles the optional CuPy/CUDA runtime deterministically and
    # trims unused Qt/imagecodecs binaries; keep it as the primary build path.
    # Use the relative spec name: this shell runs under MSYS where native
    # PyInstaller does not understand /c/... paths (path conversion disabled).
    "$PY" -m PyInstaller --noconfirm --clean "Darkframe.spec"
else
    HEIF_ARG=""
    if "$PY" -c "import pillow_heif" >/dev/null 2>&1; then
        HEIF_ARG="--collect-all pillow_heif"
    fi
    "$PY" -m PyInstaller --noconfirm --clean --windowed --name "Darkframe" \
        --icon "darkframe/assets/icon.ico" \
        --version-file "version_info.txt" \
        --add-data "darkframe/assets;darkframe/assets" \
        --collect-all rawpy --collect-all imagecodecs --collect-all tifffile \
        $HEIF_ARG \
        --collect-submodules darkframe \
        --hidden-import PySide6.QtPrintSupport \
        --exclude-module PySide6.QtWebEngineCore \
        --exclude-module PySide6.Qt3DCore \
        launcher.py
fi
# Optional HE/HE* decoder: ship ticoraw.exe next to the exe when present.
TICORAW="${DARKFRAME_TICORAW:-}"
if [ -z "$TICORAW" ]; then
    TICORAW="$(command -v ticoraw 2>/dev/null || true)"
fi
if [ -z "$TICORAW" ] && [ -f "$HOME/.cargo/bin/ticoraw.exe" ]; then
    TICORAW="$HOME/.cargo/bin/ticoraw.exe"
fi
if [ -n "$TICORAW" ] && [ -f "$TICORAW" ]; then
    cp "$TICORAW" "$ROOT/dist/Darkframe/ticoraw.exe"
    echo "bundled optional ticoraw.exe (HE/HE* NEF decoder; see THIRD_PARTY_NOTICES.md)"
fi
cp "$ROOT/LICENSE" "$ROOT/dist/Darkframe/LICENSE"
if [ -f "$ROOT/THIRD_PARTY_NOTICES.md" ]; then
    cp "$ROOT/THIRD_PARTY_NOTICES.md" "$ROOT/dist/Darkframe/THIRD_PARTY_NOTICES.md"
fi
echo "built: $ROOT/dist/Darkframe/Darkframe.exe"
