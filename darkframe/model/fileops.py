"""Safe local file management preserving paired XMP sidecars and voice memos.

All destructive deletes go through the Windows Recycle Bin via ``SHFileOperationW``
(``FO_DELETE | FOF_ALLOWUNDO | FOF_NOCONFIRMATION``) and refuse protected files.
100% local/offline; zero network imports.
"""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import sys
import uuid
from typing import Iterable

from . import sidecar as SC

_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _sanitize_name(name: str, fallback: str = "image") -> str:
    cleaned = _INVALID_CHARS.sub("_", str(name or "")).strip().rstrip(" .")
    return cleaned or fallback


def _unique_dest(dest_dir: str, filename: str, reserved: set[str] | None = None) -> str:
    """Return a non-colliding path in `dest_dir`, appending _1, _2... if needed."""
    reserved = reserved or set()
    stem, ext = os.path.splitext(filename)
    cand = os.path.join(dest_dir, filename)
    if not os.path.exists(cand) and _norm(cand) not in reserved:
        return cand
    n = 1
    while True:
        cand = os.path.join(dest_dir, f"{stem}_{n}{ext}")
        if not os.path.exists(cand) and _norm(cand) not in reserved:
            return cand
        n += 1


def _sidecar_dest_candidates(dst_image: str) -> tuple[str, ...]:
    """Both canonical `<stem>.xmp` and legacy `<file>.xmp` sidecar paths for an image."""
    canonical = SC.sidecar_path(dst_image)
    legacy = dst_image + ".xmp"
    if _norm(canonical) == _norm(legacy):
        return (canonical,)
    return (canonical, legacy)


def _unique_dest_with_companions(
    dest_dir: str,
    filename: str,
    src_image: str,
    src_sidecar: str | None = None,
    src_voice: str | None = None,
    reserved: set[str] | None = None,
    batch_companions: dict[str, str] | None = None,
    sidecar_naming_ref: str | None = None,
) -> str:
    """Like `_unique_dest`, also avoiding collisions with unrelated existing `.xmp`/`.WAV` files.

    Shared companions originating from the exact same source file within the same
    batch (e.g. a RAW + JPEG pair sharing one `.xmp` sidecar) are allowed to keep
    the same stem without forcing an unnecessary `_1` suffix.  Both the canonical
    `<stem>.xmp` and legacy `<file>.xmp` sidecar names are checked at the
    destination so a legacy sidecar cannot be shadowed by an unrelated orphan.
    """
    reserved = reserved or set()
    batch_companions = batch_companions or {}
    stem, ext = os.path.splitext(filename)

    def _companion_conflicts(dst_c: str, src_c: str) -> bool:
        nd, ns = _norm(dst_c), _norm(src_c)
        if nd == ns:
            return False
        if batch_companions.get(nd) == ns:
            return False
        return os.path.exists(dst_c) or nd in reserved

    def _sidecar_conflicts(cand: str, src_c: str, naming_ref: str) -> bool:
        actual = _paired_sidecar_dest(src_image, naming_ref, cand)
        candidates = [actual]
        for p in _sidecar_dest_candidates(cand):
            if _norm(p) != _norm(actual):
                candidates.append(p)
        return any(_companion_conflicts(p, src_c) for p in candidates)

    n = 0
    while True:
        cand_name = filename if n == 0 else f"{stem}_{n}{ext}"
        cand = os.path.join(dest_dir, cand_name)
        conflict = os.path.exists(cand) or _norm(cand) in reserved
        if not conflict and src_sidecar:
            conflict = _sidecar_conflicts(cand, src_sidecar, sidecar_naming_ref or src_sidecar)
        if not conflict and src_voice:
            conflict = _companion_conflicts(_paired_voice_dest(src_voice, cand), src_voice)
        if not conflict:
            return cand
        n += 1


def _paired_sidecar_dest(src_image: str, src_sidecar: str, dst_image: str) -> str:
    """Preserve `<stem>.xmp` vs `<file>.xmp` naming convention for moved/copied/renamed sidecars."""
    if os.path.normcase(src_sidecar).startswith(os.path.normcase(src_image) + "."):
        ext = os.path.splitext(src_sidecar)[1] or ".xmp"
        return dst_image + ext
    return SC.sidecar_path(dst_image)


def _paired_voice_dest(src_voice: str, dst_image: str) -> str:
    """Build destination path for a paired WAV voice memo matching `dst_image`'s stem."""
    ext = os.path.splitext(src_voice)[1] or ".WAV"
    base, _ = os.path.splitext(dst_image)
    return base + ext


def find_voice_memo(image_path: str) -> str | None:
    """Return path to a paired voice memo (`<stem>.wav` / `<stem>.WAV`), or None."""
    if not image_path:
        return None
    folder = os.path.dirname(image_path)
    stem, _ = os.path.splitext(os.path.basename(image_path))
    target_lower = (stem + ".wav").lower()
    # Fast existence probe before scanning directory for exact on-disk casing
    for ext in (".wav", ".WAV", ".Wav"):
        cand = os.path.join(folder, stem + ext) if folder else (stem + ext)
        if os.path.isfile(cand):
            try:
                for entry in os.listdir(folder or "."):
                    if entry.lower() == target_lower:
                        full = os.path.join(folder, entry) if folder else entry
                        if os.path.isfile(full):
                            return full
            except OSError:
                pass
            return cand
    return None


def _recycle_paths_win32(paths: list[str]) -> tuple[bool, str]:
    """Send `paths` to the Windows Recycle Bin via Shell32 SHFileOperationW."""
    import ctypes.wintypes as wt

    FO_DELETE = 0x0003
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    class SHFILEOPSTRUCTW(ctypes.Structure):
        if ctypes.sizeof(ctypes.c_void_p) == 4:
            _pack_ = 1
        _fields_ = [
            ("hwnd", wt.HWND),
            ("wFunc", wt.UINT),
            ("pFrom", wt.LPCWSTR),
            ("pTo", wt.LPCWSTR),
            ("fFlags", ctypes.c_uint16),
            ("fAnyOperationsAborted", wt.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wt.LPCWSTR),
        ]

    norm_paths = [os.path.normpath(os.path.abspath(p)) for p in paths]
    buf = "\0".join(norm_paths) + "\0\0"
    op = SHFILEOPSTRUCTW()
    op.hwnd = None
    op.wFunc = FO_DELETE
    op.pFrom = buf
    op.pTo = None
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    op.fAnyOperationsAborted = False
    op.hNameMappings = None
    op.lpszProgressTitle = None

    shell32 = ctypes.windll.shell32
    shell32.SHFileOperationW.argtypes = [ctypes.POINTER(SHFILEOPSTRUCTW)]
    shell32.SHFileOperationW.restype = ctypes.c_int
    res = shell32.SHFileOperationW(ctypes.byref(op))
    if res != 0:
        return False, f"SHFileOperationW error code {res}"
    if op.fAnyOperationsAborted:
        return False, "Operation aborted"
    return True, ""


def _other_image_with_same_stem(image_path: str) -> bool:
    """True if another supported image with the same stem exists beside `image_path`."""
    folder = os.path.dirname(os.path.abspath(image_path))
    base = os.path.basename(image_path)
    stem = os.path.splitext(base)[0].casefold()
    try:
        from ..engine.rawio import IMAGE_EXTS
    except Exception:
        IMAGE_EXTS = {".nef", ".nrw", ".dng", ".jpg", ".jpeg", ".png", ".tif",
                      ".tiff", ".webp", ".arw", ".cr2", ".cr3", ".raf", ".orf", ".rw2"}
    try:
        for name in os.listdir(folder):
            if name == base:
                continue
            st, ext = os.path.splitext(name)
            if st.casefold() == stem and ext.lower() in IMAGE_EXTS:
                if os.path.isfile(os.path.join(folder, name)):
                    return True
    except OSError:
        pass
    return False


def _trash_paths_posix(targets: list[str]) -> None:
    """Move files to the platform trash on macOS/Linux (recoverable, not unlink)."""
    import time as _time
    if sys.platform == "darwin":
        trash_dir = os.path.expanduser("~/.Trash")
    else:
        trash_dir = os.path.join(os.path.expanduser("~/.local/share"), "Trash", "files")
        info_dir = os.path.join(os.path.expanduser("~/.local/share"), "Trash", "info")
        os.makedirs(info_dir, exist_ok=True)
    os.makedirs(trash_dir, exist_ok=True)
    for t in targets:
        if not os.path.exists(t):
            continue
        base = os.path.basename(t)
        dst = os.path.join(trash_dir, base)
        n = 1
        while os.path.exists(dst):
            stem, ext = os.path.splitext(base)
            dst = os.path.join(trash_dir, f"{stem}_{n}{ext}")
            n += 1
        shutil.move(t, dst)
        if sys.platform != "darwin":
            # Freedesktop trash .trashinfo entry (written only after a successful move)
            try:
                def _pct(s: str) -> str:
                    b = s.encode("utf-8", "surrogatepass")
                    safe = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~/"
                    return "".join(chr(c) if c in safe else "%%%02X" % c for c in b)
                with open(os.path.join(info_dir, os.path.basename(dst) + ".trashinfo"),
                          "w", encoding="utf-8") as fh:
                    fh.write("[Trash Info]\n")
                    fh.write("Path=" + _pct(os.path.abspath(t)) + "\n")
                    fh.write("DeletionDate=" + _time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
            except OSError:
                pass


def trash_files(paths: Iterable[str], protected_paths: Iterable[str] = ()) -> dict:
    """Move unprotected files (plus any paired `.xmp` sidecars) to the Recycle Bin.

    Protected files (either listed in `protected_paths` or marked protected in
    their XMP sidecar) are never deleted.  Shared stem-based sidecars / voice
    memos are kept when a RAW+JPEG sibling image remains on disk.

    Returns ``{"deleted": [...], "skipped_protected": [...], "errors": [...]}``.
    """
    prot_set = {_norm(p) for p in (protected_paths or ())}
    deleted: list[str] = []
    skipped_protected: list[str] = []
    errors: list[str] = []

    for raw_path in paths:
        p = str(raw_path)
        if _norm(p) in prot_set:
            skipped_protected.append(p)
            continue
        sp_existing = SC.find_sidecar(p)
        try:
            side = SC.read_sidecar(p)
        except Exception:
            side = None
        if sp_existing and os.path.exists(sp_existing) and (side is None or side.get("partial")):
            # Unreadable/malformed sidecar: treat as protected (fail safe).
            skipped_protected.append(p)
            continue
        if side and side.get("protected") is True:
            skipped_protected.append(p)
            continue
        if not os.path.exists(p):
            errors.append(f"{p}: file does not exist")
            continue

        targets = [p]
        has_peer = _other_image_with_same_stem(p)
        sp = SC.find_sidecar(p)
        if sp and os.path.exists(sp) and _norm(sp) != _norm(p):
            is_canonical_shared = _norm(sp) == _norm(SC.sidecar_path(p))
            if not (is_canonical_shared and has_peer):
                targets.append(sp)
        vm = find_voice_memo(p)
        if vm and os.path.exists(vm) and _norm(vm) != _norm(p):
            # Voice memos are stem-based like canonical sidecars; keep
            # them when the sibling RAW/JPEG still needs the shared memo.
            if not has_peer:
                targets.append(vm)

        try:
            if sys.platform == "win32":
                ok, err = _recycle_paths_win32(targets)
                if ok:
                    deleted.append(p)
                else:
                    errors.append(f"{p}: {err}")
            else:
                _trash_paths_posix(targets)
                deleted.append(p)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{p}: {e}")

    return {
        "deleted": deleted,
        "skipped_protected": skipped_protected,
        "errors": errors,
    }


def copy_files(paths: Iterable[str], dest_dir: str) -> list[tuple[str, str]]:
    """Copy `paths` (and paired `.xmp` sidecars) into `dest_dir` with collision auto-rename.

    Returns a list of ``(src_path, dst_path)`` tuples for successfully copied images.
    """
    os.makedirs(dest_dir, exist_ok=True)
    results: list[tuple[str, str]] = []
    created: list[str] = []
    reserved: set[str] = set()
    batch_companions: dict[str, str] = {}

    def _copy(src_p: str, dst_p: str) -> None:
        created.append(dst_p)
        shutil.copy2(src_p, dst_p)

    try:
        for src in paths:
            src = str(src)
            if not os.path.isfile(src):
                continue
            sp = SC.find_sidecar(src)
            vm = find_voice_memo(src)
            dst = _unique_dest_with_companions(
                dest_dir, os.path.basename(src), src, sp, vm, reserved, batch_companions
            )
            reserved.add(_norm(dst))
            _copy(src, dst)
            if sp and os.path.isfile(sp):
                dst_sp = _paired_sidecar_dest(src, sp, dst)
                nd_sp, ns_sp = _norm(dst_sp), _norm(sp)
                if nd_sp != ns_sp and batch_companions.get(nd_sp) != ns_sp:
                    _copy(sp, dst_sp)
                    reserved.add(nd_sp)
                    batch_companions[nd_sp] = ns_sp
            if vm and os.path.isfile(vm):
                dst_vm = _paired_voice_dest(vm, dst)
                nd_vm, ns_vm = _norm(dst_vm), _norm(vm)
                if nd_vm != ns_vm and batch_companions.get(nd_vm) != ns_vm:
                    _copy(vm, dst_vm)
                    reserved.add(nd_vm)
                    batch_companions[nd_vm] = ns_vm
            results.append((src, dst))
        return results
    except Exception:
        # Remove any partially copied outputs so a failed batch leaves no clutter.
        for f in reversed(created):
            try:
                if os.path.exists(f):
                    os.remove(f)
            except OSError:
                pass
        raise


def move_files(paths: Iterable[str], dest_dir: str) -> list[tuple[str, str]]:
    """Move `paths` (and paired `.xmp` sidecars) into `dest_dir` with collision auto-rename.

    Returns a list of ``(src_path, dst_path)`` tuples for moved images.
    """
    os.makedirs(dest_dir, exist_ok=True)
    results: list[tuple[str, str]] = []
    reserved: set[str] = set()
    batch_companions: dict[str, str] = {}
    undo: list[tuple[str, str]] = []
    copied_outputs: list[str] = []
    shared_source_companions: list[str] = []
    src_list = [str(p) for p in paths]
    # Resolve companions before moving anything: RAW + JPEG pairs can share one
    # sidecar/WAV, and moving it with the first image must not hide it from the second.
    companions: dict[str, tuple[str | None, str | None]] = {}
    for src in src_list:
        if os.path.isfile(src):
            companions[_norm(src)] = (SC.find_sidecar(src), find_voice_memo(src))
    moved_sidecars: dict[str, str] = {}
    moved_voices: dict[str, str] = {}

    def _mv(src_p: str, dst_p: str) -> None:
        nd = _norm(dst_p)
        # If this destination was an earlier shared-companion copy, the move now
        # owns that file and rollback must restore it via undo instead of deleting it.
        if any(_norm(c) == nd for c in copied_outputs):
            copied_outputs[:] = [c for c in copied_outputs if _norm(c) != nd]
        if _norm(src_p) in {_norm(s) for s in shared_source_companions}:
            shared_source_companions[:] = [s for s in shared_source_companions if _norm(s) != _norm(src_p)]
        shutil.move(src_p, dst_p)
        undo.append((src_p, dst_p))

    try:
        for src in src_list:
            if not os.path.isfile(src):
                continue
            same_target = os.path.join(dest_dir, os.path.basename(src))
            if _norm(src) == _norm(same_target):
                results.append((src, src))
                continue
            sp, vm = companions.get(_norm(src), (None, None))
            dst = _unique_dest_with_companions(
                dest_dir, os.path.basename(src), src, sp, vm, reserved, batch_companions
            )
            reserved.add(_norm(dst))
            _mv(src, dst)
            if sp:
                dst_sp = _paired_sidecar_dest(src, sp, dst)
                n_sp, n_dst_sp = _norm(sp), _norm(dst_sp)
                sibling_remains = _other_image_with_same_stem(src)
                if os.path.isfile(sp):
                    if n_sp != n_dst_sp:
                        if n_sp == _norm(SC.sidecar_path(src)) and sibling_remains:
                            shutil.copy2(sp, dst_sp)
                            copied_outputs.append(dst_sp)
                            shared_source_companions.append(sp)
                        else:
                            _mv(sp, dst_sp)
                        reserved.add(n_dst_sp)
                        batch_companions[n_dst_sp] = n_sp
                        moved_sidecars[n_sp] = dst_sp
                    else:
                        moved_sidecars.setdefault(n_sp, sp)
                elif n_sp in moved_sidecars:
                    prior = moved_sidecars[n_sp]
                    if _norm(prior) != n_dst_sp and not os.path.exists(dst_sp) and n_dst_sp not in reserved:
                        shutil.copy2(prior, dst_sp)
                        copied_outputs.append(dst_sp)
                        reserved.add(n_dst_sp)
                        batch_companions[n_dst_sp] = n_sp
            if vm:
                dst_vm = _paired_voice_dest(vm, dst)
                n_vm, n_dst_vm = _norm(vm), _norm(dst_vm)
                sibling_remains = _other_image_with_same_stem(src)
                if os.path.isfile(vm):
                    if n_vm != n_dst_vm:
                        if sibling_remains:
                            shutil.copy2(vm, dst_vm)
                            copied_outputs.append(dst_vm)
                            shared_source_companions.append(vm)
                        else:
                            _mv(vm, dst_vm)
                        reserved.add(n_dst_vm)
                        batch_companions[n_dst_vm] = n_vm
                        moved_voices[n_vm] = dst_vm
                    else:
                        moved_voices.setdefault(n_vm, vm)
                elif n_vm in moved_voices:
                    prior = moved_voices[n_vm]
                    if _norm(prior) != n_dst_vm and not os.path.exists(dst_vm) and n_dst_vm not in reserved:
                        shutil.copy2(prior, dst_vm)
                        copied_outputs.append(dst_vm)
                        reserved.add(n_dst_vm)
                        batch_companions[n_dst_vm] = n_vm
            results.append((src, dst))
        for _old_c in set(shared_source_companions):
            _base = os.path.splitext(_old_c)[0]
            _img_stem = os.path.splitext(src_list[0])[0] if src_list else ""
            # Only remove an old shared companion if no image with its stem remains in its folder.
            _stem = os.path.basename(_base)
            _folder = os.path.dirname(_old_c)
            try:
                _still = any(
                    os.path.splitext(fn)[0].casefold() == _stem.casefold()
                    and os.path.isfile(os.path.join(_folder, fn))
                    for fn in os.listdir(_folder)
                )
                if not _still and os.path.exists(_old_c):
                    os.remove(_old_c)
            except OSError:
                pass
        return results
    except Exception:
        for f in reversed(copied_outputs):
            try:
                if os.path.exists(f):
                    os.remove(f)
            except OSError:
                pass
        for a, b in reversed(undo):
            try:
                shutil.move(b, a)
            except OSError:
                pass
        raise


def rename_file(path: str, new_stem_or_name: str) -> str:
    """Rename `path` (and its paired `.xmp` sidecar) within the same directory.

    If `new_stem_or_name` does not already end with the original file extension
    (case-insensitive), the original extension is appended automatically.
    Collisions are resolved by appending ``_1``, ``_2``, …
    Returns the new full path.
    """
    src = str(path)
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    folder = os.path.dirname(os.path.abspath(src))
    orig_base = os.path.basename(src)
    orig_stem, orig_ext = os.path.splitext(orig_base)

    cleaned = _sanitize_name(new_stem_or_name, fallback=orig_stem)
    if orig_ext and not cleaned.lower().endswith(orig_ext.lower()):
        new_name = cleaned + orig_ext
    else:
        new_name = cleaned

    target = os.path.join(folder, new_name)
    if target == os.path.abspath(src):
        return src

    undo: list[tuple[str, str]] = []

    def _mv(src_p: str, dst_p: str) -> None:
        os.rename(src_p, dst_p)
        undo.append((src_p, dst_p))

    def _rollback() -> None:
        for a, b in reversed(undo):
            try:
                os.rename(b, a)
            except OSError:
                pass

    sp = SC.find_sidecar(src)
    vm = find_voice_memo(src)
    shared_copies: list[str] = []
    try:
        # Case-only rename on Windows: direct os.rename works without collision suffix
        if _norm(target) == _norm(src):
            _mv(src, target)
            if sp and os.path.isfile(sp):
                dst_sp = _paired_sidecar_dest(src, sp, target)
                if sp != dst_sp:
                    _mv(sp, dst_sp)
            if vm and os.path.isfile(vm):
                dst_vm = _paired_voice_dest(vm, target)
                if vm != dst_vm:
                    _mv(vm, dst_vm)
            return target

        dst = _unique_dest_with_companions(folder, new_name, src, sp, vm)
        sibling_remains = _other_image_with_same_stem(src)
        _mv(src, dst)
        if sp and os.path.isfile(sp):
            dst_sp = _paired_sidecar_dest(src, sp, dst)
            if _norm(sp) != _norm(dst_sp):
                is_shared = (_norm(sp) == _norm(SC.sidecar_path(src))) and sibling_remains
                if is_shared:
                    shutil.copy2(sp, dst_sp)
                    shared_copies.append(dst_sp)
                else:
                    _mv(sp, dst_sp)
        if vm and os.path.isfile(vm):
            dst_vm = _paired_voice_dest(vm, dst)
            if _norm(vm) != _norm(dst_vm):
                if sibling_remains:
                    shutil.copy2(vm, dst_vm)
                    shared_copies.append(dst_vm)
                else:
                    _mv(vm, dst_vm)
        return dst
    except Exception:
        for _cp in shared_copies:
            try:
                if os.path.exists(_cp):
                    os.remove(_cp)
            except OSError:
                pass
        _rollback()
        raise


def preview_batch_rename(paths: Iterable[str], template: str, start_seq: int = 1) -> list[tuple[str, str]]:
    """Pure preview of batch rename: returns ``[(old_basename, new_basename), ...]``."""
    from ..engine.export import render_filename_template

    src_list = [str(p) for p in paths]
    out: list[tuple[str, str]] = []
    used_by_dir: dict[str, set[str]] = {}
    used_comp_by_dir: dict[str, dict[str, str]] = {}
    batch_norms = {_norm(p) for p in src_list}
    batch_comp_norms: set[str] = set()
    src_companions: list[tuple[str | None, str | None]] = []
    for p in src_list:
        sp = SC.find_sidecar(p) if os.path.isfile(p) else None
        vm = find_voice_memo(p) if os.path.isfile(p) else None
        src_companions.append((sp, vm))
        if sp:
            batch_comp_norms.add(_norm(sp))
        if vm:
            batch_comp_norms.add(_norm(vm))
    seq0 = max(1, int(start_seq))

    for i, src in enumerate(src_list):
        folder = os.path.dirname(os.path.abspath(src))
        dkey = _norm(folder)
        used = used_by_dir.setdefault(dkey, set())
        used_comp = used_comp_by_dir.setdefault(dkey, {})
        old_base = os.path.basename(src)
        orig_stem, orig_ext = os.path.splitext(old_base)
        rendered = render_filename_template(template or "{name}", src, index=(seq0 - 1) + i)
        stem = _sanitize_name(rendered, fallback=orig_stem)
        sp, vm = src_companions[i]

        def _collides(c_path: str) -> bool:
            if _norm(c_path) in used or (os.path.exists(c_path) and _norm(c_path) not in batch_norms):
                return True
            if sp:
                actual = _paired_sidecar_dest(src, sp, c_path)
                cands = [actual]
                for p in _sidecar_dest_candidates(c_path):
                    if _norm(p) != _norm(actual):
                        cands.append(p)
                nsp = _norm(sp)
                for cand_side in cands:
                    nds = _norm(cand_side)
                    if used_comp.get(nds) not in (None, nsp):
                        return True
                    if used_comp.get(nds) != nsp and os.path.exists(cand_side) and nds not in batch_comp_norms:
                        return True
            if vm:
                dvm = _paired_voice_dest(vm, c_path)
                ndvm, nvm = _norm(dvm), _norm(vm)
                if used_comp.get(ndvm) not in (None, nvm) or (os.path.exists(dvm) and ndvm not in batch_comp_norms):
                    return True
            return False

        cand_name = stem + orig_ext
        cand_path = os.path.join(folder, cand_name)
        n = 1
        while _collides(cand_path):
            cand_name = f"{stem}_{n}{orig_ext}"
            cand_path = os.path.join(folder, cand_name)
            n += 1
        used.add(_norm(cand_path))
        if sp:
            used_comp[_norm(_paired_sidecar_dest(src, sp, cand_path))] = _norm(sp)
        if vm:
            used_comp[_norm(_paired_voice_dest(vm, cand_path))] = _norm(vm)
        out.append((old_base, cand_name))
    return out


def batch_rename_files(paths: Iterable[str], template: str, start_seq: int = 1) -> list[tuple[str, str]]:
    """Batch-rename `paths` using `template` tokens (and update paired `.xmp` sidecars).

    Handles in-batch swaps/overlaps safely via a two-phase temporary rename.
    Returns ``[(old_path, new_path), ...]``.
    """
    src_list = [str(p) for p in paths if os.path.isfile(str(p))]
    if not src_list:
        return []
    preview = preview_batch_rename(src_list, template, start_seq=start_seq)
    planned: list[tuple[str, str]] = []
    for src, (_old_name, new_name) in zip(src_list, preview):
        folder = os.path.dirname(os.path.abspath(src))
        planned.append((src, os.path.join(folder, new_name)))

    # Phase 1: move changing files (and their sidecars / voice memos) to unique temporary names.
    # Every filesystem move is journaled so a mid-batch failure rolls back
    # instead of leaving files stranded under hidden .darkframe_ren_* names.
    tag = uuid.uuid4().hex[:8]
    staged: list[tuple[str, str, str, str | None, str | None, str | None, str | None]] = []
    undo: list[tuple[str, str]] = []
    copied_staged: list[str] = []
    shared_orig_companions: list[str] = []
    batch_norms = {_norm(p) for p in src_list}
    comp_counts: dict[str, int] = {}
    companions: dict[str, tuple[str | None, str | None]] = {}
    for _s in src_list:
        _sp = SC.find_sidecar(_s)
        _vm = find_voice_memo(_s)
        companions[_norm(_s)] = (_sp, _vm)
        for _c in (_sp, _vm):
            if _c:
                comp_counts[_norm(_c)] = comp_counts.get(_norm(_c), 0) + 1

    def _mv(src_p: str, dst_p: str) -> None:
        os.rename(src_p, dst_p)
        undo.append((src_p, dst_p))

    try:
        for i, (src, dst) in enumerate(planned):
            if os.path.abspath(src) == os.path.abspath(dst):
                staged.append((src, src, dst, None, None, None, None))
                continue
            folder = os.path.dirname(os.path.abspath(src))
            tmp_img = os.path.join(folder, f".darkframe_ren_{tag}_{i}{os.path.splitext(src)[1]}")
            sp, vm = companions.get(_norm(src), (None, None))
            tmp_sp = None
            tmp_vm = None
            _mv(src, tmp_img)
            if sp and os.path.isfile(sp):
                tmp_sp = os.path.join(folder, f".darkframe_ren_{tag}_{i}.xmp")
                _shared_sp = ((_norm(sp) == _norm(SC.sidecar_path(src)) and _other_image_with_same_stem(src))
                              or comp_counts.get(_norm(sp), 0) > 1)
                if _shared_sp:
                    shutil.copy2(sp, tmp_sp)
                    copied_staged.append(tmp_sp)
                    shared_orig_companions.append(sp)
                else:
                    _mv(sp, tmp_sp)
            if vm and os.path.isfile(vm):
                tmp_vm = os.path.join(folder, f".darkframe_ren_{tag}_{i}{os.path.splitext(vm)[1] or '.WAV'}")
                _shared_vm = (_other_image_with_same_stem(src) or comp_counts.get(_norm(vm), 0) > 1)
                if _shared_vm:
                    shutil.copy2(vm, tmp_vm)
                    copied_staged.append(tmp_vm)
                    shared_orig_companions.append(vm)
                else:
                    _mv(vm, tmp_vm)
            staged.append((src, tmp_img, dst, sp, tmp_sp, vm, tmp_vm))

        # Phase 2: move from temporary names to final destinations
        results: list[tuple[str, str]] = []
        for src, tmp_img, dst, orig_sp, tmp_sp, orig_vm, tmp_vm in staged:
            if tmp_img == src and os.path.abspath(src) == os.path.abspath(dst):
                results.append((src, dst))
                continue
            final_dst = dst
            sp_conflict = False
            vm_conflict = bool(tmp_vm and orig_vm and os.path.exists(_paired_voice_dest(orig_vm, final_dst)))
            if tmp_sp and orig_sp:
                actual = _paired_sidecar_dest(src, orig_sp, final_dst)
                for p in [actual, *_sidecar_dest_candidates(final_dst)]:
                    if os.path.exists(p) and _norm(p) != _norm(tmp_sp):
                        sp_conflict = True
                        break
            if os.path.exists(final_dst) or sp_conflict or vm_conflict:
                final_dst = _unique_dest_with_companions(
                    os.path.dirname(dst), os.path.basename(dst), src,
                    tmp_sp if (tmp_sp and orig_sp) else None,
                    tmp_vm if (tmp_vm and orig_vm) else None,
                    sidecar_naming_ref=orig_sp if (tmp_sp and orig_sp) else None,
                )
            _mv(tmp_img, final_dst)
            if tmp_sp and orig_sp and os.path.isfile(tmp_sp):
                dst_sp = _paired_sidecar_dest(src, orig_sp, final_dst)
                _mv(tmp_sp, dst_sp)
            if tmp_vm and orig_vm and os.path.isfile(tmp_vm):
                dst_vm = _paired_voice_dest(orig_vm, final_dst)
                _mv(tmp_vm, dst_vm)
            results.append((src, final_dst))
        # Remove old shared companions only if no image with that stem remains.
        try:
            from ..engine.rawio import IMAGE_EXTS as _IMG_EXTS
        except Exception:
            _IMG_EXTS = {".nef", ".nrw", ".dng", ".jpg", ".jpeg", ".png", ".tif", ".tiff",
                         ".webp", ".arw", ".cr2", ".cr3", ".raf", ".orf", ".rw2"}
        for _old_c in set(shared_orig_companions):
            _folder = os.path.dirname(_old_c)
            _stem = os.path.splitext(os.path.basename(_old_c))[0]
            try:
                _still = any(
                    os.path.splitext(fn)[0].casefold() == _stem.casefold()
                    and os.path.isfile(os.path.join(_folder, fn))
                    and os.path.splitext(fn)[1].lower() in _IMG_EXTS
                    for fn in os.listdir(_folder)
                )
                if not _still and os.path.exists(_old_c):
                    os.remove(_old_c)
            except OSError:
                pass
        return results
    except Exception:
        # Best-effort reverse journal restore first, then clean temporary copies
        # (undo may restore a temp path that is one of copied_staged).
        for a, b in reversed(undo):
            try:
                os.rename(b, a)
            except OSError:
                pass
        for _cp in copied_staged:
            try:
                if os.path.exists(_cp):
                    os.remove(_cp)
            except OSError:
                pass
        raise
