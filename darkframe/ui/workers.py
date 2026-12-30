"""Background QThread workers for Darkframe.

Keeps folder scanning, parallel multi-core batch export, HDR/Focus/Noise stack
merging, and batch Smart Auto-Edit cleanly decoupled from `main_window.py` and
strictly off the UI thread.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import copy
import json
import os

from PySide6.QtCore import QThread, Signal

from ..engine import auto_edit as AE
from ..engine import export as exporter
from ..engine import pipeline
from ..engine.rawio import IMAGE_EXTS, RAW_EXTS, load_embedded_preview, load_image, read_metadata
from ..logging_setup import get_logger
from ..model import adjustments as A
from ..model import sidecar as SC
from ..model.catalog import Catalog, FileRecord

_LOG = get_logger("ui.workers")


def build_file_record(path: str, cached: FileRecord | None = None) -> tuple[FileRecord | None, bool]:
    """Build or refresh a `FileRecord` for `path`.

    Skips EXIF re-parsing when ``cached`` has the same ``(size, mtime)``, while
    always re-reading any XMP sidecar so external edits remain synchronized.
    Returns ``(record, changed_or_new)``.
    """
    if not os.path.isfile(path):
        return None, False
    ext = os.path.splitext(path)[1].lower()
    if ext not in IMAGE_EXTS:
        return None, False
    try:
        st = os.stat(path)
    except OSError:
        return None, False

    reused_exif = False
    if cached is not None:
        try:
            reused_exif = (
                int(cached.size) == int(st.st_size)
                and abs(float(cached.mtime) - float(st.st_mtime)) < 1e-3
            )
        except (TypeError, ValueError, OverflowError):
            reused_exif = False
    if reused_exif and cached is not None:
        rec = FileRecord(
            path=path,
            folder=os.path.dirname(path),
            name=os.path.basename(path),
            ext=ext.lstrip("."),
            size=st.st_size,
            mtime=st.st_mtime,
            is_raw=ext in RAW_EXTS,
            width=cached.width,
            height=cached.height,
            camera=cached.camera,
            model=cached.model,
            lens=cached.lens,
            iso=cached.iso,
            shutter=cached.shutter,
            shutter_s=cached.shutter_s,
            aperture=cached.aperture,
            focal=cached.focal,
            shot_time=cached.shot_time,
            rating=0,
            label=0,
            protected=False,
            adjustments=None,
            iptc=None,
            gps_lat=None,
            gps_lon=None,
            gps_alt=None,
        )
    else:
        meta = read_metadata(path, 0, 0)
        rec = FileRecord(
            path=path,
            folder=os.path.dirname(path),
            name=os.path.basename(path),
            ext=ext.lstrip("."),
            size=st.st_size,
            mtime=st.st_mtime,
            is_raw=ext in RAW_EXTS,
            width=int(meta.get("width") or 0),
            height=int(meta.get("height") or 0),
            camera=meta.get("camera", ""),
            model=meta.get("model", ""),
            lens=meta.get("lens", ""),
            iso=meta.get("iso"),
            shutter=meta.get("shutter", ""),
            shutter_s=meta.get("shutter_s"),
            aperture=meta.get("aperture"),
            focal=meta.get("focal_mm"),
            shot_time=meta.get("datetime", ""),
            gps_lat=meta.get("gps_lat"),
            gps_lon=meta.get("gps_lon"),
            gps_alt=meta.get("gps_alt"),
        )

    side = SC.read_sidecar(path)
    # The XMP sidecar is the source of truth for rating/label/protected/IPTC/
    # adjustments.  Catalog values are only a cache, so missing sidecar fields
    # must fall back to original defaults instead of resurrecting stale cache.
    rec.rating = 0
    rec.label = 0
    rec.protected = False
    rec.iptc = None
    rec.adjustments = None
    if reused_exif:
        # GPS may also come from the image's own EXIF.  Only when the cache had
        # GPS and the sidecar does not supply it, re-read the embedded value so
        # a removed/edited sidecar cannot leave stale coordinates behind.
        if cached is not None and (cached.gps_lat is not None or cached.gps_lon is not None):
            if not (side and isinstance(side.get("gps"), dict)):
                try:
                    emb = read_metadata(path, 0, 0)
                    rec.gps_lat = emb.get("gps_lat")
                    rec.gps_lon = emb.get("gps_lon")
                    rec.gps_alt = emb.get("gps_alt")
                except Exception:  # noqa: BLE001
                    rec.gps_lat = rec.gps_lon = rec.gps_alt = None
    if side:
        if side.get("rating") is not None:
            rec.rating = side["rating"]
        if side.get("label") is not None:
            rec.label = side["label"]
        if side.get("protected") is not None:
            rec.protected = bool(side["protected"])
        if side.get("adjustments") is not None:
            rec.adjustments = A.adjustments_to_json(side["adjustments"])
        if side.get("iptc") is not None:
            rec.iptc = json.dumps(side["iptc"])
        if isinstance(side.get("gps"), dict):
            rec.gps_lat = side["gps"].get("lat")
            rec.gps_lon = side["gps"].get("lon")
            rec.gps_alt = side["gps"].get("alt")

    changed = (
        not reused_exif
        or cached is None
        or rec.rating != cached.rating
        or rec.label != cached.label
        or rec.protected != cached.protected
        or rec.adjustments != cached.adjustments
        or rec.iptc != cached.iptc
        or rec.gps_lat != cached.gps_lat
        or rec.gps_lon != cached.gps_lon
        or rec.gps_alt != cached.gps_alt
    )
    return rec, changed


class FolderScanWorker(QThread):
    """Cancellable incremental folder indexer streaming FileRecord batches."""

    batchReady = Signal(int, list)        # scan_id, list[FileRecord]
    progress = Signal(int, int, int)      # scan_id, done, total
    finishedScan = Signal(int, str, int)  # scan_id, folder, total_indexed

    def __init__(self, scan_id: int, folder: str, catalog_path: str,
                 batch_size: int = 32, parent=None):
        super().__init__(parent)
        self.scan_id = int(scan_id)
        self.folder = folder
        self.catalog_path = catalog_path
        self.batch_size = max(8, int(batch_size))
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        cat: Catalog | None = None
        indexed = 0

        def _finish():
            try:
                self.finishedScan.emit(self.scan_id, self.folder, indexed)
            except RuntimeError:
                pass

        try:
            cat = Catalog(self.catalog_path)
            try:
                entries = [
                    e.path for e in sorted(os.scandir(self.folder), key=lambda e: e.name.lower())
                    if e.is_file() and os.path.splitext(e.name)[1].lower() in IMAGE_EXTS
                ]
            except OSError as e:
                _LOG.warning("Folder scan failed for %s: %s", self.folder, e)
                _finish()
                return

            total = len(entries)
            cached_map = cat.get_folder_map(self.folder)
            existing = set(entries)
            batch: list[FileRecord] = []
            dirty_batch: list[FileRecord] = []

            for i, p in enumerate(entries, start=1):
                if self._cancel:
                    return
                try:
                    rec, changed = build_file_record(p, cached_map.get(p))
                except Exception as e:  # noqa: BLE001
                    _LOG.warning("Skipping unreadable file during folder scan %s: %s", p, e)
                    rec, changed = None, False
                if rec is not None:
                    batch.append(rec)
                    if changed:
                        dirty_batch.append(rec)
                    indexed += 1
                if len(batch) >= self.batch_size:
                    if dirty_batch:
                        cat.upsert_files_batch(dirty_batch)
                        dirty_batch.clear()
                    self.batchReady.emit(self.scan_id, list(batch))
                    batch.clear()
                    self.progress.emit(self.scan_id, i, total)

            if self._cancel:
                return
            if dirty_batch:
                cat.upsert_files_batch(dirty_batch)
            if batch:
                self.batchReady.emit(self.scan_id, list(batch))
            cat.remove_missing(self.folder, existing)
            self.progress.emit(self.scan_id, total, total)
            _finish()
        except Exception as e:  # noqa: BLE001
            _LOG.warning("Folder scan aborted for %s: %s", self.folder, e)
            _finish()
        finally:
            if cat is not None:
                try:
                    cat.close()
                except Exception:
                    pass


def _run_export_job(job: dict) -> tuple[bool, str]:
    try:
        res = exporter.export_image(
            job["path"], job["dest"], adj=job["adj"], fmt=job["fmt"],
            quality=job["quality"], bit_depth=job["bit_depth"],
            resize=job["resize"], apply_adjustments=job["apply"],
            dust_ref_path=job.get("dust_ref"),
            color_space=job.get("color_space", "srgb"),
            embed_icc=job.get("embed_icc", True),
            copy_exif=job.get("copy_exif", True),
            copy_gps=job.get("copy_gps", True),
            copy_iptc=job.get("copy_iptc", True),
            output_sharpen=job.get("output_sharpen", "none"),
            demosaic=job.get("demosaic", "default"),
            dpi=job.get("dpi", 300),
            jpeg_subsampling=job.get("jpeg_subsampling", 1),
            tiff_compression=job.get("tiff_compression", "lzw"),
            conflict=job.get("conflict", "overwrite"),
        )
        if res is None:
            # Destination appeared after pre-resolution and conflict='skip';
            # don't report a skipped file as exported.
            return False, f"{os.path.basename(job['path'])}: skipped (destination exists)"
        return True, ""
    except Exception as e:  # noqa: BLE001
        _LOG.warning("Export failed for %s: %s", job.get("path"), e)
        return False, f"{os.path.basename(job['path'])}: {e}"


def _auto_export_workers(n_jobs: int, cores: int | None = None,
                         avail_commit_bytes: int | None = None) -> int:
    """Choose a safe default worker count for batch export.

    Full-resolution RAW exports can peak at ~1.5-3 GB per worker (24 MP
    float32 frames plus pipeline temporaries).  Cap parallelism by available
    system commit charge so a batch export cannot push a low-memory machine
    into swapping/OOM while still using up to 4 workers on a healthy system.
    """
    cores = int(cores) if cores is not None else (os.cpu_count() or 2)
    workers = min(4, max(1, cores // 2))
    if avail_commit_bytes is None:
        try:
            from ..engine.pipeline import _memory_status
            avail_commit_bytes, _total = _memory_status()
        except Exception:  # pragma: no cover - non-Windows fallbacks
            avail_commit_bytes = None
    if avail_commit_bytes:
        # ~1.5 GB per worker budget + 1.5 GB headroom for UI/OS
        budget = int((int(avail_commit_bytes) - 1_500_000_000) // 1_500_000_000)
        workers = min(workers, max(1, budget))
    return max(1, min(workers, max(1, int(n_jobs))))


class BatchExportWorker(QThread):
    """Multi-core parallel batch export worker using a bounded thread pool."""

    progress = Signal(int)
    doneOk = Signal(int, list)

    def __init__(self, jobs: list[dict], max_workers: int | None = None, parent=None):
        super().__init__(parent)
        self.total_requested = len(jobs)
        self.jobs, self.skipped_count = self._pre_resolve_jobs(jobs)
        if max_workers is None:
            max_workers = _auto_export_workers(len(self.jobs))
        self.max_workers = max(1, min(int(max_workers), max(1, len(self.jobs))))
        self._cancel = False

    @staticmethod
    def _pre_resolve_jobs(jobs: list[dict]) -> tuple[list[dict], int]:
        """Pre-resolve colliding destination paths before parallel fan-out.

        Returns ``(resolved_jobs, skipped_count)``.
        """
        reserved: set[str] = set()
        resolved_jobs: list[dict] = []
        skipped = 0
        for raw_job in jobs:
            job = dict(raw_job)
            policy = job.get("conflict", "overwrite")
            dest = job["dest"]
            final_dest = exporter.resolve_conflict(dest, policy, reserved=reserved)
            if final_dest is None:
                skipped += 1
                continue
            key = exporter._norm_dest(final_dest)
            if key in reserved:
                final_dest = exporter.resolve_conflict(dest, "rename", reserved=reserved)
                if final_dest is None:
                    skipped += 1
                    continue
                key = exporter._norm_dest(final_dest)
            reserved.add(key)
            job["dest"] = final_dest
            resolved_jobs.append(job)
        return resolved_jobs, skipped

    def cancel(self):
        self._cancel = True

    def run(self):
        ok = 0
        errors: list[str] = []
        done = 0
        if self.max_workers == 1 or len(self.jobs) <= 1:
            for job in self.jobs:
                if self._cancel:
                    break
                good, err = _run_export_job(job)
                if good:
                    ok += 1
                else:
                    errors.append(err)
                done += 1
                self.progress.emit(done)
            self.doneOk.emit(ok, errors)
            return

        it = iter(self.jobs)
        in_flight = set()
        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="export") as pool:
            for _ in range(self.max_workers):
                if self._cancel:
                    break
                try:
                    in_flight.add(pool.submit(_run_export_job, next(it)))
                except StopIteration:
                    break
            while in_flight:
                finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in finished:
                    try:
                        good, err = fut.result()
                    except Exception as e:  # noqa: BLE001
                        good, err = False, str(e)
                    if good:
                        ok += 1
                    else:
                        errors.append(err)
                    done += 1
                    self.progress.emit(done)
                    if not self._cancel:
                        try:
                            in_flight.add(pool.submit(_run_export_job, next(it)))
                        except StopIteration:
                            pass
        self.doneOk.emit(ok, errors)


class MergeStackWorker(QThread):
    progress = Signal(int, int)
    doneOk = Signal(str, str)  # dest_path, error_msg

    def __init__(self, paths: list[str], dest_path: str, mode: str, align: bool,
                 color_space: str, parent=None):
        super().__init__(parent)
        self._paths = list(paths)
        self._dest_path = dest_path
        self._mode = mode
        self._align = align
        self._color_space = color_space

    def run(self):
        try:
            from ..engine import merge as merge_mod
            out = merge_mod.merge_stack(
                self._paths, self._dest_path, mode=self._mode, align=self._align,
                color_space=self._color_space,
                progress_cb=lambda cur, tot: self.progress.emit(int(cur), int(tot)),
            )
            self.doneOk.emit(str(out), "")
        except Exception as e:  # noqa: BLE001
            _LOG.exception("Merge stack failed (%s)", self._mode)
            self.doneOk.emit("", str(e))


AUTO_EDIT_MAX_SIDE = 1200


def _auto_edit_geometry(adj: dict):
    """Return (geometry-only default adj, has_geometry) for a proposal baseline."""
    geom = (adj.get("geometry") if isinstance(adj, dict) else None) or {}
    try:
        rot = int(geom.get("rotation", 0)) % 360
    except Exception:
        rot = 0
    has_geom = not (
        rot == 0 and not geom.get("flip_h") and not geom.get("flip_v")
        and geom.get("crop") is None
        and abs(float(geom.get("straighten", 0.0) or 0.0)) < 1e-4
        and abs(float(geom.get("perspective_h", 0.0) or 0.0)) < 1e-4
        and abs(float(geom.get("perspective_v", 0.0) or 0.0)) < 1e-4
    )
    geom_adj = A.default_adjustments()
    g = geom_adj["geometry"]
    g["rotation"] = rot
    g["flip_h"] = bool(geom.get("flip_h", False))
    g["flip_v"] = bool(geom.get("flip_v", False))
    g["include_no_data"] = bool(geom.get("include_no_data", False))
    g["crop"] = copy.deepcopy(geom.get("crop"))
    g["straighten"] = float(geom.get("straighten", 0.0) or 0.0)
    g["perspective_h"] = float(geom.get("perspective_h", 0.0) or 0.0)
    g["perspective_v"] = float(geom.get("perspective_v", 0.0) or 0.0)
    if geom.get("aspect") is not None:
        g["aspect"] = geom.get("aspect")
    if geom.get("custom_aspect") is not None:
        g["custom_aspect"] = copy.deepcopy(geom.get("custom_aspect"))
    return geom_adj, has_geom


def _auto_edit_baseline(path: str, base_adj: dict, max_side: int = AUTO_EDIT_MAX_SIDE):
    """Shared single/batch baseline: developed image + geometry, never the JPEG preview.

    Analysing the embedded camera preview while the applied result is rendered
    from the RAW made Auto-Edit recipes and renders disagree (RAW preview has a
    different tone curve, WB floor and blacks).  Both workers now use the same
    developed baseline and max_side so single/batch proposals agree.
    """
    geom_adj, has_geom = _auto_edit_geometry(base_adj)
    try:
        img = load_image(path, max_side=max_side)
        base_rgb = pipeline.develop(img, geom_adj if has_geom else None)
        meta = img.meta
    except Exception:
        # Optional RAW decoders (e.g. HE/HE* NEF without ticoraw) may still have
        # a usable embedded preview; fall back to it rather than failing the
        # whole Auto-Edit action.
        orig = load_embedded_preview(path, max_side=max_side)
        if orig is None:
            raise
        base_rgb = pipeline.develop(orig, geom_adj if has_geom else None)
        meta = orig.meta
    return base_rgb, meta, has_geom


class SingleAutoEditWorker(QThread):
    """Compute one Smart Auto-Edit proposal off the UI thread."""

    ready = Signal(int, str, object, str)  # request_gen, path, proposal or None, error

    def __init__(self, request_gen: int, path: str, adj: dict, meta: dict,
                 mode: str = "auto", strength: float = AE.DEFAULT_STRENGTH,
                 include_straighten: bool = False, include_card_crop: bool = False,
                 max_side: int = AUTO_EDIT_MAX_SIDE, parent=None,
                 ai_denoise: bool = False, ai_model: str = "nafnet"):
        super().__init__(parent)
        self.request_gen = int(request_gen)
        self.path = str(path)
        self.adj = adj
        self.meta = dict(meta or {})
        self.mode = str(mode or "auto")
        self.strength = float(strength)
        self.include_straighten = bool(include_straighten)
        self.include_card_crop = bool(include_card_crop)
        self.max_side = int(max_side)
        self.ai_denoise = bool(ai_denoise)
        self.ai_model = str(ai_model or "nafnet")

    def run(self):
        prop = None
        err = ""
        try:
            adj = A.normalize(self.adj)
            baseline, img_meta, has_geom = _auto_edit_baseline(
                self.path, adj, max_side=self.max_side)
            meta = dict(img_meta or {})
            meta.update(self.meta or {})
            prop = AE.propose_edits(
                baseline,
                mode=self.mode,
                strength=self.strength,
                include_straighten=self.include_straighten,
                meta=meta,
                base_adj=adj,
                include_card_crop=self.include_card_crop,
                ai_denoise=self.ai_denoise,
                ai_model=self.ai_model,
                geometry_applied=has_geom,
            )
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        try:
            self.ready.emit(self.request_gen, self.path, prop, err)
        except RuntimeError:
            pass


class BatchAutoEditWorker(QThread):
    """Run Smart Auto-Edit across multiple selected images off the UI thread."""

    progress = Signal(int, int)            # done, total
    itemUpdated = Signal(str, dict, str)   # path, new_adj, summary
    doneOk = Signal(int, list)             # ok_count, errors

    def __init__(self, paths: list[str], catalog_path: str, mode: str = "auto",
                 strength: float = AE.DEFAULT_STRENGTH, include_straighten: bool = False,
                 include_card_crop: bool = False, parent=None,
                 ai_denoise: bool = False, ai_model: str = "nafnet",
                 max_side: int = AUTO_EDIT_MAX_SIDE):
        super().__init__(parent)
        self.paths = list(paths)
        self.catalog_path = catalog_path
        self.mode = str(mode or "auto")
        self.strength = float(strength)
        self.include_straighten = bool(include_straighten)
        self.include_card_crop = bool(include_card_crop)
        self.ai_denoise = bool(ai_denoise)
        self.ai_model = str(ai_model or "nafnet")
        self.max_side = int(max_side)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        ok = 0
        errors: list[str] = []
        total = len(self.paths)
        cat: Catalog | None = None
        try:
            cat = Catalog(self.catalog_path)
            for i, p in enumerate(self.paths, start=1):
                if self._cancel:
                    break
                try:
                    rec = cat.get(p)
                    side = SC.read_sidecar(p)
                    # The XMP sidecar is the source of truth: when it exists its
                    # adjustments are authoritative, and a missing sidecar means the
                    # image is at its original state (never resurrect stale catalog JSON).
                    if side is not None:
                        base_adj = side.get("adjustments") or A.default_adjustments()
                    else:
                        base_adj = A.default_adjustments()
                    base_adj = A.normalize(base_adj)
                    base_rgb, img_meta, has_geom = _auto_edit_baseline(
                        p, base_adj, max_side=self.max_side)
                    prop = AE.propose_edits(
                        base_rgb,
                        mode=self.mode,
                        strength=self.strength,
                        include_straighten=self.include_straighten,
                        meta=img_meta,
                        base_adj=base_adj,
                        include_card_crop=self.include_card_crop,
                        ai_denoise=self.ai_denoise,
                        ai_model=self.ai_model,
                        geometry_applied=has_geom,
                    )
                    new_adj = A.normalize(prop.adjustments)
                    # Preserve rating/label/protected from the sidecar first (it is
                    # authoritative); fall back to the catalog row only for an image
                    # that has no sidecar yet.
                    if side is not None:
                        rating = side.get("rating")
                        label = side.get("label")
                        protected = side.get("protected")
                    else:
                        rating = rec.rating if rec is not None else None
                        label = rec.label if rec is not None else None
                        protected = rec.protected if rec is not None else None
                    SC.write_sidecar(
                        p,
                        adjustments=new_adj,
                        rating=rating,
                        label=label,
                        orientation=int(new_adj["geometry"].get("rotation", 0)),
                        protected=protected,
                    )
                    cat.update_meta(p, adjustments=A.adjustments_to_json(new_adj))
                    self.itemUpdated.emit(p, new_adj, prop.summary)
                    ok += 1
                except Exception as e:  # noqa: BLE001
                    _LOG.warning("Batch Auto-Edit failed for %s: %s", p, e)
                    errors.append(f"{os.path.basename(p)}: {e}")
                self.progress.emit(i, total)
        except Exception as e:  # noqa: BLE001
            _LOG.warning("Batch Auto-Edit aborted: %s", e)
            errors.append(str(e))
        finally:
            if cat is not None:
                try:
                    cat.close()
                except Exception:
                    pass
        try:
            self.doneOk.emit(ok, errors)
        except RuntimeError:
            pass


class PrintRenderWorker(QThread):
    """Render full-res print or contact-sheet frames off the GUI thread."""

    progress = Signal(int, int)       # done, total
    ready = Signal(list, str)         # list[(label, rgb_f32)], error_msg

    def __init__(self, jobs: list[dict], parent=None):
        """Each job dict has ``path``, ``label``, ``adj``, and optional ``resize``."""
        super().__init__(parent)
        self.jobs = list(jobs)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        items: list[tuple[str, object]] = []
        total = len(self.jobs)
        try:
            for i, job in enumerate(self.jobs, start=1):
                if self._cancel:
                    self.ready.emit([], "Cancelled")
                    return
                rgb = exporter.render_full(
                    job["path"],
                    job.get("adj"),
                    resize=job.get("resize"),
                )
                items.append((str(job.get("label") or os.path.basename(job["path"])), rgb))
                self.progress.emit(i, total)
            self.ready.emit(items, "")
        except Exception as e:  # noqa: BLE001
            _LOG.warning("Print render failed: %s", e)
            self.ready.emit([], str(e))
