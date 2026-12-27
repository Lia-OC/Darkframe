# -*- mode: python ; coding: utf-8 -*-
import os
from PyInstaller.utils.hooks import collect_all, collect_submodules

_ROOT = SPECPATH
_ICON_ICO = os.path.join(_ROOT, 'darkframe', 'assets', 'icon.ico')
_ICON_PNG = os.path.join(_ROOT, 'darkframe', 'assets', 'icon.png')
_VERSION_FILE = os.path.join(_ROOT, 'version_info.txt')

datas = [
    (_ICON_PNG, 'darkframe/assets'),
    (_ICON_ICO, 'darkframe/assets'),
]
# Bundled neural Auto-Edit models (NAFNet MIT / NIND GPL-3.0) + license texts.
_MODELS_DIR = os.path.join(_ROOT, 'darkframe', 'assets', 'models')
if os.path.isdir(_MODELS_DIR):
    for _fn in sorted(os.listdir(_MODELS_DIR)):
        _mp = os.path.join(_MODELS_DIR, _fn)
        if os.path.isfile(_mp):
            datas.append((_mp, 'darkframe/assets/models'))
binaries = []
hiddenimports = [
    'PySide6.QtPrintSupport',
    'graphlib',  # imported lazily by cuda.pathfinder / CuPy's dependency resolver
    # Minimal imagecodecs needed by tifffile for LZW / ZLIB / Deflate / JPEG / Zstd TIFFs
    'imagecodecs',
    'imagecodecs.imagecodecs',
    'imagecodecs._imagecodecs',
    'imagecodecs._shared',
    'imagecodecs._shared_cython',
    'imagecodecs._imcd',
    'imagecodecs._zlib',
    'imagecodecs._deflate',
    'imagecodecs._jpeg8',
    'imagecodecs._zstd',
]
hiddenimports += collect_submodules('darkframe')
tmp_ret = collect_all('rawpy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('tifffile')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
try:
    tmp_ret = collect_all('pillow_heif')
    datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
except Exception:
    pass
# Optional CUDA/CuPy GPU engine.  Bundled when the GPU runtime packages are
# installed in the build venv; the app still falls back to CPU if they are
# missing or if the target machine has no CUDA device.
try:
    import cupy as _cupy
    _site = os.path.dirname(os.path.dirname(_cupy.__file__))
    for _pkg in ('cupy', 'cupy_backends', 'cupyx'):
        try:
            tmp_ret = collect_all(_pkg)
            datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
        except Exception:
            pass
    # cuda.bindings is a namespace package with many extension modules that CuPy
    # imports dynamically (cyruntime etc.).  collect_all('cuda') spawns an import
    # subprocess that can die under host memory pressure, silently dropping the
    # whole package and breaking frozen GPU startup; walk the package directly
    # and copy every module/binding deterministically.
    import importlib.util as _ilu
    try:
        _cuda_spec = _ilu.find_spec('cuda')
        _cuda_roots = list(_cuda_spec.submodule_search_locations or []) if _cuda_spec else []
    except Exception:
        _cuda_roots = []
    for _base in _cuda_roots:
        for _root, _dirs, _files in os.walk(_base):
            _dirs[:] = [d for d in _dirs if d != '__pycache__']
            _rel = os.path.relpath(_root, _base)
            _dest = 'cuda' if _rel in ('.', '') else os.path.join('cuda', _rel)
            for _fn in _files:
                _src = os.path.join(_root, _fn)
                if _fn.endswith(('.pyd', '.dll', '.so')):
                    binaries.append((_src, _dest))
                elif _fn.endswith(('.py', '.pxd', '.json', '.txt')):
                    datas.append((_src, _dest))
    for _rel in (
        os.path.join('nvidia', 'cuda_nvrtc', 'bin', 'nvrtc64_120_0.dll'),
        os.path.join('nvidia', 'cuda_nvrtc', 'bin', 'nvrtc-builtins64_129.dll'),
        os.path.join('nvidia', 'cuda_runtime', 'bin', 'cudart64_12.dll'),
    ):
        _p = os.path.join(_site, _rel)
        if os.path.isfile(_p):
            binaries.append((_p, '.'))
    # Hash-mangled MSVC runtime DLLs shipped in *.libs for CuPy/cuda wheels
    # (cupy/_core/*.pyd import msvcp140-<hash>.dll).  Place them at the bundle
    # root so the Windows loader finds them next to the cupy extension modules.
    import glob as _glob
    for _libs in _glob.glob(os.path.join(_site, '*.libs')):
        try:
            for _fn in os.listdir(_libs):
                if _fn.lower().endswith('.dll'):
                    binaries.append((os.path.join(_libs, _fn), '.'))
        except OSError:
            pass
except Exception:
    pass

# Optional neural denoise inference runtime (DirectML on Windows, CPU fallback).
# When installed in the build venv it is bundled; the app falls back to OpenCV
# DNN (CPU) or classical denoise when it is absent.
try:
    import onnxruntime as _ort  # noqa: F401
    tmp_ret = collect_all('onnxruntime')
    datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
except Exception:
    pass


a = Analysis(
    [os.path.join(_ROOT, 'launcher.py')],
    pathex=[_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter', '_tkinter', 'tcl', 'tk',
        'unittest', 'pydoc', 'doctest',
        'PySide6.QtNetwork', 'PySide6.QtQml', 'PySide6.QtQuick',
        'PySide6.QtSql', 'PySide6.QtTest', 'PySide6.QtOpenGL',
        'PySide6.QtWebEngineCore', 'PySide6.Qt3DCore',
        'ssl', '_ssl',
        'asyncio', 'xmlrpc', 'ftplib', 'smtplib', 'poplib', 'imaplib',
        'telnetlib', 'webbrowser', 'cupyx.distributed',
        'torch', 'torch_directml', 'torchgen',
    ],
    noarchive=False,
    optimize=0,
)

# Trim unused bulky binaries & locales (still-photo offline app: no video FFmpeg,
# no software OpenGL, no QtNetwork/TLS, no Tcl/Tk, unused Qt image/platform plugins,
# and only TIFF-needed imagecodecs; PIL/_avif is kept for native offline AVIF support).
_KEEP_IMAGECODECS = {
    '_imcd', '_zlib', '_deflate', '_shared', '_shared_cython', '_jpeg8', '_zstd',
}
_DROP_QT_PLUGINS = {
    'qdirect2d.dll', 'qtuiotouchplugin.dll',
    'qtiff.dll', 'qwebp.dll', 'qgif.dll', 'qicns.dll', 'qwbmp.dll', 'qtga.dll',
}


def _keep_binary(entry):
    norm = '/' + entry[0].replace('\\', '/').lower()
    base = os.path.basename(norm)
    if 'opencv_videoio_ffmpeg' in base or base.startswith('_imagingtk'):
        return False
    # PyTorch is excluded by Analysis (optional, not bundled in the frozen app);
    # drop stray torch/lib DLLs that onnxruntime transformer helpers can pull in.
    if '/torch/' in norm or base in ('torch_cpu.dll', 'torch_python.dll', 'c10.dll', 'libiomp5md.dll'):
        return False
    if base in ('opengl32sw.dll', 'qt6network.dll', 'qtnetwork.pyd', 'tcl86t.dll', 'tk86t.dll'):
        return False
    if base in _DROP_QT_PLUGINS:
        return False
    if '/plugins/networkinformation/' in norm or '/plugins/tls/' in norm:
        return False
    if '/imagecodecs/' in norm and base.endswith('.pyd'):
        stem = base.split('.', 1)[0]
        return stem in _KEEP_IMAGECODECS
    return True


def _keep_data(entry):
    norm = '/' + entry[0].replace('\\', '/').lower()
    if norm.startswith('/_tcl_data/') or norm.startswith('/_tk_data/'):
        return False
    if '/pyside6/translations/' in norm and not norm.endswith('_en.qm'):
        return False
    return True


a.binaries = [b for b in a.binaries if _keep_binary(b)]
a.datas = [d for d in a.datas if _keep_data(d)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Darkframe',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=_ICON_ICO,
    version=_VERSION_FILE if os.path.isfile(_VERSION_FILE) else None,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='Darkframe',
)
