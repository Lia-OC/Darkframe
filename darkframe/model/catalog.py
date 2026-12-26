"""SQLite catalog: indexed folders, files, ratings, labels, protection, favorites.

The catalogue is a local cache only - the truth for ratings/labels lives in the
XMP sidecar next to each image (so the library is portable and other editors
see the same metadata).  Editing adjustments are kept in the catalog
for quick access and in the sidecar for persistence.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import threading
import time
from dataclasses import dataclass

from ..logging_setup import get_logger

_LOG = get_logger("model.catalog")

SCHEMA = """
CREATE TABLE IF NOT EXISTS folders (
    path TEXT PRIMARY KEY,
    added REAL,
    favorite INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    folder TEXT,
    name TEXT,
    ext TEXT,
    size INTEGER,
    mtime REAL,
    is_raw INTEGER,
    width INTEGER,
    height INTEGER,
    camera TEXT,
    model TEXT,
    lens TEXT,
    iso INTEGER,
    shutter TEXT,
    shutter_s REAL,
    aperture REAL,
    focal REAL,
    shot_time TEXT,
    rating INTEGER DEFAULT 0,
    label INTEGER DEFAULT 0,
    protected INTEGER DEFAULT 0,
    adjustments TEXT,
    iptc TEXT,
    gps_lat REAL,
    gps_lon REAL,
    gps_alt REAL,
    indexed REAL
);
CREATE INDEX IF NOT EXISTS idx_files_folder ON files(folder);
CREATE TABLE IF NOT EXISTS albums (
    album_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    created REAL
);
CREATE TABLE IF NOT EXISTS album_files (
    album_id INTEGER NOT NULL,
    path TEXT NOT NULL,
    added REAL,
    PRIMARY KEY (album_id, path)
);
CREATE INDEX IF NOT EXISTS idx_album_files_album ON album_files(album_id);
CREATE TABLE IF NOT EXISTS smartlists (
    smartlist_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    filter_json TEXT NOT NULL,
    created REAL
);
"""

_FILE_COLUMNS = {
    "folder", "name", "ext", "size", "mtime", "is_raw", "width", "height",
    "camera", "model", "lens", "iso", "shutter", "shutter_s", "aperture",
    "focal", "shot_time", "rating", "label", "protected", "adjustments",
    "iptc", "gps_lat", "gps_lon", "gps_alt", "indexed",
}


@dataclass
class FileRecord:
    path: str
    folder: str
    name: str
    ext: str = ""
    size: int = 0
    mtime: float = 0.0
    is_raw: bool = False
    width: int = 0
    height: int = 0
    camera: str = ""
    model: str = ""
    lens: str = ""
    iso: int | None = None
    shutter: str = ""
    shutter_s: float | None = None
    aperture: float | None = None
    focal: float | None = None
    shot_time: str = ""
    rating: int = 0
    label: int = 0
    protected: bool = False
    adjustments: str | None = None
    iptc: str | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    gps_alt: float | None = None


def default_catalog_path() -> str:
    from ..app_paths import app_data_root
    d = app_data_root()
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return os.path.join(d, "catalog.db")


class Catalog:
    def __init__(self, path: str | None = None):
        self.path = path or default_catalog_path()
        self._lock = threading.RLock()
        self._local = threading.local()
        self._conns: list[tuple[int, sqlite3.Connection]] = []
        self._shared_conn: sqlite3.Connection | None = None
        if self.path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self.path))
            if parent:
                try:
                    os.makedirs(parent, exist_ok=True)
                except OSError as exc:
                    raise sqlite3.OperationalError(f"cannot create catalog directory {parent}: {exc}") from exc
        try:
            self._init_schema()
        except sqlite3.DatabaseError as exc:
            msg = str(exc).lower()
            corrupt = any(k in msg for k in ("not a database", "malformed", "corrupt", "encrypted"))
            if self.path == ":memory:" or not corrupt:
                raise
            # The catalog is a local cache; the sidecars are the source of truth.
            # Move a corrupt database aside and rebuild instead of failing startup.
            self._drop_connections()
            backup = self._quarantine_corrupt_db()
            _LOG.warning("Catalog database was corrupt (%s); moved to %s and rebuilt.", exc, backup)
            self._init_schema()

    def _init_schema(self) -> None:
        with self._conn() as con:
            con.executescript(SCHEMA)
            self._migrate(con)

    def _drop_connections(self) -> None:
        with self._lock:
            conns = list(self._conns)
            self._conns.clear()
        for _tid, con in conns:
            try:
                con.close()
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("SQLite connection close warning: %s", exc)
        self._shared_conn = None
        try:
            self._local.con = None
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Thread-local SQLite clear warning: %s", exc)

    def _quarantine_corrupt_db(self) -> str:
        base = f"{self.path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        backup = base
        n = 1
        while os.path.exists(backup):
            backup = f"{base}-{n}"
            n += 1
        moved_main = False
        for suffix in ("", "-wal", "-shm"):
            src = self.path + suffix
            if not os.path.exists(src):
                continue
            dst = backup + suffix
            last_exc: OSError | None = None
            for _attempt in range(3):
                try:
                    os.replace(src, dst)
                    last_exc = None
                    break
                except OSError as exc:
                    last_exc = exc
                    time.sleep(0.1)
            if last_exc is not None:
                # Sidecars belong to the moved DB; never leave an orphan WAL/SHM.
                if suffix != "":
                    try:
                        os.remove(src)
                    except OSError:
                        pass
                    continue
                try:
                    shutil.copy2(src, dst)
                    os.remove(src)
                    moved_main = True
                    continue
                except OSError as exc:
                    raise sqlite3.OperationalError(f"cannot move corrupt catalog aside: {exc}") from exc
            if suffix == "":
                moved_main = True
        if not moved_main:
            raise sqlite3.OperationalError("corrupt catalog database path could not be quarantined")
        return backup

    @staticmethod
    def _migrate(con):
        cols = {r["name"] for r in con.execute("PRAGMA table_info(files)").fetchall()}
        for name, coltype in (("shutter_s", "REAL"), ("iptc", "TEXT"),
                              ("gps_lat", "REAL"), ("gps_lon", "REAL"), ("gps_alt", "REAL")):
            if name not in cols:
                con.execute(f"ALTER TABLE files ADD COLUMN {name} {coltype}")

    def _get_thread_conn(self) -> sqlite3.Connection:
        if self.path == ":memory:":
            if self._shared_conn is None:
                con = sqlite3.connect(":memory:", timeout=20, check_same_thread=False)
                con.row_factory = sqlite3.Row
                self._shared_conn = con
                self._conns.append((0, con))
            return self._shared_conn
        con = getattr(self._local, "con", None)
        if con is not None:
            try:
                con.execute("SELECT 1")
                return con
            except sqlite3.Error:
                self._local.con = None
        con = sqlite3.connect(self.path, timeout=20, check_same_thread=False)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("PRAGMA temp_store=MEMORY")
            con.execute("PRAGMA cache_size=-16000")
            con.row_factory = sqlite3.Row
        except Exception:
            # Do not leak an untracked open connection when pragmas fail on a
            # corrupt database (Windows keeps the file locked otherwise).
            try:
                con.close()
            except Exception:  # noqa: BLE001
                pass
            raise
        self._local.con = con
        with self._lock:
            self._conns.append((threading.get_ident(), con))
            # Transient worker threads would otherwise leave one live SQLite
            # connection per thread until close(); prune ones whose thread exited.
            if len(self._conns) >= 8:
                alive = {t.ident for t in threading.enumerate()}
                keep = []
                for tid, c in self._conns:
                    if tid in alive or tid == threading.get_ident():
                        keep.append((tid, c))
                    else:
                        try:
                            c.close()
                        except Exception:  # noqa: BLE001
                            keep.append((tid, c))
                self._conns = keep
        return con

    @contextlib.contextmanager
    def _conn(self):
        con = self._get_thread_conn()
        with con:
            yield con

    def close(self) -> None:
        """Close all open SQLite connections held by this Catalog instance."""
        self._drop_connections()

    # -- folders ---------------------------------------------------------
    def add_folder(self, path: str, favorite: int = 0) -> None:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT path FROM folders WHERE path=? COLLATE NOCASE LIMIT 1",
                              (path,)).fetchone()
            if row is not None:
                if favorite:
                    con.execute("UPDATE folders SET favorite=? WHERE path=?",
                                (int(favorite), row["path"]))
                return
            con.execute("INSERT OR IGNORE INTO folders(path, added, favorite) VALUES (?,?,?)",
                        (path, time.time(), favorite))

    def set_favorite(self, path: str, fav: bool) -> None:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT path FROM folders WHERE path=? COLLATE NOCASE LIMIT 1",
                              (path,)).fetchone()
            if row is not None:
                con.execute("UPDATE folders SET favorite=? WHERE path=?",
                            (1 if fav else 0, row["path"]))
                return
            con.execute("INSERT OR IGNORE INTO folders(path, added, favorite) VALUES (?,?,?)",
                        (path, time.time(), 1 if fav else 0))

    def favorites(self) -> list[str]:
        with self._conn() as con:
            rows = con.execute("SELECT path FROM folders WHERE favorite=1 ORDER BY path").fetchall()
        seen: set[str] = set(); out = []
        for r in rows:
            key = os.path.normcase(os.path.normpath(r["path"]))
            if key not in seen:
                seen.add(key); out.append(r["path"])
        return out

    def recent_folders(self, limit: int = 20) -> list[str]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT path FROM folders ORDER BY added DESC LIMIT ?", (max(int(limit) * 2, int(limit)),)).fetchall()
        seen: set[str] = set(); out = []
        for r in rows:
            key = os.path.normcase(os.path.normpath(r["path"]))
            if key in seen:
                continue
            seen.add(key); out.append(r["path"])
            if len(out) >= limit:
                break
        return out

    # -- albums ----------------------------------------------------------
    def list_albums(self) -> list[dict]:
        with self._conn() as con:
            rows = con.execute("""
                SELECT a.album_id, a.name, COUNT(af.path) AS count
                FROM albums a
                LEFT JOIN album_files af ON af.album_id = a.album_id
                GROUP BY a.album_id
                ORDER BY a.name COLLATE NOCASE
            """).fetchall()
        return [{"id": int(r["album_id"]), "name": r["name"], "count": int(r["count"])} for r in rows]

    def create_album(self, name: str) -> int:
        name = str(name).strip()
        if not name:
            raise ValueError("Album name cannot be empty")
        with self._lock, self._conn() as con:
            con.execute("INSERT OR IGNORE INTO albums(name, created) VALUES (?,?)", (name, time.time()))
            row = con.execute("SELECT album_id FROM albums WHERE name=?", (name,)).fetchone()
            return int(row["album_id"])

    def rename_album(self, album_id: int, new_name: str) -> None:
        new_name = str(new_name).strip()
        if not new_name:
            raise ValueError("Album name cannot be empty")
        with self._lock, self._conn() as con:
            con.execute("UPDATE albums SET name=? WHERE album_id=?", (new_name, int(album_id)))

    def delete_album(self, album_id: int) -> None:
        with self._lock, self._conn() as con:
            con.execute("DELETE FROM album_files WHERE album_id=?", (int(album_id),))
            con.execute("DELETE FROM albums WHERE album_id=?", (int(album_id),))

    def add_to_album(self, album_id: int, paths: list[str]) -> int:
        now = time.time()
        n = 0
        with self._lock, self._conn() as con:
            for p in paths:
                p = str(p)
                frow = con.execute("SELECT path FROM files WHERE path=? COLLATE NOCASE LIMIT 1", (p,)).fetchone()
                arow = con.execute("SELECT path FROM album_files WHERE album_id=? AND path=? COLLATE NOCASE LIMIT 1",
                                   (int(album_id), p)).fetchone()
                if arow is not None:
                    continue
                canonical = frow["path"] if frow is not None else p
                cur = con.execute(
                    "INSERT OR IGNORE INTO album_files(album_id, path, added) VALUES (?,?,?)",
                    (int(album_id), canonical, now))
                n += cur.rowcount
        return n

    def remove_from_album(self, album_id: int, paths: list[str]) -> None:
        with self._lock, self._conn() as con:
            for p in paths:
                con.execute("DELETE FROM album_files WHERE album_id=? AND path=? COLLATE NOCASE",
                            (int(album_id), p))

    def album_paths(self, album_id: int) -> list[str]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT path FROM album_files WHERE album_id=? ORDER BY added ASC",
                (int(album_id),)).fetchall()
        return [r["path"] for r in rows]

    def albums_for_file(self, path: str) -> list[int]:
        with self._conn() as con:
            rows = con.execute("SELECT album_id FROM album_files WHERE path=? COLLATE NOCASE", (path,)).fetchall()
        return [int(r["album_id"]) for r in rows]

    # -- smart lists -----------------------------------------------------
    def list_smartlists(self) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT smartlist_id, name, filter_json FROM smartlists ORDER BY name COLLATE NOCASE"
            ).fetchall()
        out = []
        for r in rows:
            raw = r["filter_json"] or "{}"
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    parsed = {}
            except Exception:
                parsed = {}
            out.append({
                "id": int(r["smartlist_id"]),
                "name": r["name"],
                "filter": parsed,
                "filter_json": raw,
            })
        return out

    def save_smartlist(self, name: str, filter_data: dict | str) -> int:
        name = str(name).strip()
        if not name:
            raise ValueError("Smart list name cannot be empty")
        if isinstance(filter_data, str):
            try:
                parsed = json.loads(filter_data)
                fjson = json.dumps(parsed, sort_keys=True)
            except Exception:
                fjson = filter_data
        else:
            fjson = json.dumps(dict(filter_data or {}), sort_keys=True)
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO smartlists(name, filter_json, created) VALUES (?,?,?)
                ON CONFLICT(name) DO UPDATE SET filter_json=excluded.filter_json
                """,
                (name, fjson, now),
            )
            row = con.execute("SELECT smartlist_id FROM smartlists WHERE name=?", (name,)).fetchone()
            return int(row["smartlist_id"])

    def delete_smartlist(self, smartlist_id: int) -> None:
        with self._lock, self._conn() as con:
            con.execute("DELETE FROM smartlists WHERE smartlist_id=?", (int(smartlist_id),))

    # -- files -----------------------------------------------------------
    _UPSERT_SQL = """
        INSERT INTO files(path, folder, name, ext, size, mtime, is_raw, width, height,
                          camera, model, lens, iso, shutter, shutter_s, aperture, focal, shot_time,
                          rating, label, protected, adjustments, iptc, gps_lat, gps_lon, gps_alt, indexed)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(path) DO UPDATE SET
            folder=excluded.folder, name=excluded.name, ext=excluded.ext,
            size=excluded.size, mtime=excluded.mtime, is_raw=excluded.is_raw,
            width=excluded.width, height=excluded.height, camera=excluded.camera,
            model=excluded.model, lens=excluded.lens, iso=excluded.iso,
            shutter=excluded.shutter,
            shutter_s=excluded.shutter_s,
            aperture=excluded.aperture, focal=excluded.focal,
            shot_time=excluded.shot_time,
            rating=excluded.rating, label=excluded.label, protected=excluded.protected,
            adjustments=excluded.adjustments,
            iptc=excluded.iptc,
            gps_lat=excluded.gps_lat,
            gps_lon=excluded.gps_lon,
            gps_alt=excluded.gps_alt,
            indexed=excluded.indexed
    """

    @staticmethod
    def _rec_params(rec: FileRecord, now: float) -> tuple:
        return (
            rec.path, rec.folder, rec.name, rec.ext, rec.size, rec.mtime, int(rec.is_raw),
            rec.width, rec.height, rec.camera, rec.model, rec.lens, rec.iso, rec.shutter,
            rec.shutter_s, rec.aperture, rec.focal, rec.shot_time, rec.rating, rec.label,
            int(rec.protected), rec.adjustments, rec.iptc, rec.gps_lat, rec.gps_lon,
            rec.gps_alt, now,
        )

    def upsert_file(self, rec: FileRecord) -> None:
        now = time.time()
        with self._lock, self._conn() as con:
            row = con.execute("SELECT path FROM files WHERE path=? COLLATE NOCASE LIMIT 1",
                              (rec.path,)).fetchone()
            if row is not None and row["path"] != rec.path:
                rec = FileRecord(**{**rec.__dict__, "path": row["path"]})
            con.execute(self._UPSERT_SQL, self._rec_params(rec, now))

    def upsert_files_batch(self, records: list[FileRecord]) -> None:
        """Upsert a batch of FileRecords inside a single SQLite transaction."""
        if not records:
            return
        now = time.time()
        with self._lock, self._conn() as con:
            rows = []
            seen_norm: dict[str, str] = {}
            for rec in records:
                key = os.path.normcase(os.path.normpath(rec.path))
                if key in seen_norm:
                    if seen_norm[key] != rec.path:
                        rec = FileRecord(**{**rec.__dict__, "path": seen_norm[key]})
                else:
                    row = con.execute("SELECT path FROM files WHERE path=? COLLATE NOCASE LIMIT 1",
                                      (rec.path,)).fetchone()
                    if row is not None:
                        if row["path"] != rec.path:
                            rec = FileRecord(**{**rec.__dict__, "path": row["path"]})
                        seen_norm[key] = row["path"]
                    else:
                        seen_norm[key] = rec.path
                rows.append(self._rec_params(rec, now))
            con.executemany(self._UPSERT_SQL, rows)

    def get_folder_map(self, folder: str) -> dict[str, FileRecord]:
        """Return ``{path: FileRecord}`` for all currently indexed files in `folder`."""
        with self._conn() as con:
            rows = con.execute("SELECT * FROM files WHERE folder=? COLLATE NOCASE", (folder,)).fetchall()
        return {r["path"]: self._row_to_rec(r) for r in rows}

    def update_meta(self, path: str, **fields) -> None:
        clean = {k: v for k, v in fields.items() if k in _FILE_COLUMNS}
        if not clean:
            return
        cols = ", ".join(f"{k}=?" for k in clean)
        with self._lock, self._conn() as con:
            con.execute(f"UPDATE files SET {cols} WHERE path=? COLLATE NOCASE", (*clean.values(), path))

    def get(self, path: str) -> FileRecord | None:
        with self._conn() as con:
            r = con.execute("SELECT * FROM files WHERE path=? COLLATE NOCASE", (path,)).fetchone()
        return self._row_to_rec(r) if r else None

    def list_folder(self, folder: str) -> list[FileRecord]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM files WHERE folder=? COLLATE NOCASE ORDER BY name COLLATE NOCASE",
                               (folder,)).fetchall()
        return [self._row_to_rec(r) for r in rows]

    def all_with_adjustments(self) -> list[FileRecord]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM files WHERE adjustments IS NOT NULL").fetchall()
        return [self._row_to_rec(r) for r in rows]

    def remove_missing(self, folder: str, existing: set[str]) -> None:
        missing: list[str] = []
        existing_norm = {os.path.normcase(os.path.normpath(str(p))) for p in (existing or ())}
        with self._lock, self._conn() as con:
            rows = con.execute("SELECT path FROM files WHERE folder=? COLLATE NOCASE", (folder,)).fetchall()
            for r in rows:
                if os.path.normcase(os.path.normpath(r["path"])) not in existing_norm:
                    missing.append(r["path"])
                    con.execute("DELETE FROM files WHERE path=? COLLATE NOCASE", (r["path"],))
            for p in missing:
                con.execute("DELETE FROM album_files WHERE path=? COLLATE NOCASE", (p,))

    def rename_paths(self, mapping: dict[str, str]) -> int:
        """Update `files` and `album_files` after move / rename / batch-rename.

        Handles overlapping swap renames (e.g. ``a -> b`` and ``b -> a``) safely
        via two-phase temporary keys inside a single SQLite transaction.
        Returns the number of paths updated.
        """
        pairs = [(str(o), str(n)) for o, n in (mapping or {}).items() if o and n and str(o) != str(n)]
        if not pairs:
            return 0
        updated = 0
        with self._lock, self._conn() as con:
            # Phase 1: park old paths at unique temporary keys so swap cycles never collide
            staged: list[tuple[str, str, str]] = []
            for idx, (old_p, new_p) in enumerate(pairs):
                tmp_p = f"__darkframe_tmp_rename_{os.getpid()}_{idx}_{old_p}"
                c1 = con.execute("UPDATE files SET path=? WHERE path=? COLLATE NOCASE", (tmp_p, old_p))
                c2 = con.execute("UPDATE album_files SET path=? WHERE path=? COLLATE NOCASE", (tmp_p, old_p))
                if c1.rowcount or c2.rowcount:
                    staged.append((tmp_p, old_p, new_p))
            # Phase 2: move staged keys to final destinations (updating folder/name/ext too)
            for tmp_p, _old_p, new_p in staged:
                folder = os.path.dirname(new_p)
                name = os.path.basename(new_p)
                ext = os.path.splitext(name)[1].lstrip(".").lower()
                con.execute("DELETE FROM files WHERE path=? COLLATE NOCASE", (new_p,))
                con.execute(
                    "UPDATE files SET path=?, folder=?, name=?, ext=? WHERE path=? COLLATE NOCASE",
                    (new_p, folder, name, ext, tmp_p),
                )
                # Deduplicate album_files if destination already existed in the same album
                con.execute(
                    "DELETE FROM album_files WHERE path=? COLLATE NOCASE AND album_id IN "
                    "(SELECT album_id FROM album_files WHERE path=? COLLATE NOCASE)",
                    (new_p, tmp_p),
                )
                con.execute("UPDATE album_files SET path=? WHERE path=? COLLATE NOCASE", (new_p, tmp_p))
                updated += 1
        return updated

    def remove_paths(self, paths: list[str]) -> int:
        """Remove deleted file paths from both `files` and `album_files`."""
        clean = [str(p) for p in (paths or []) if p]
        if not clean:
            return 0
        removed = 0
        with self._lock, self._conn() as con:
            for p in clean:
                c1 = con.execute("DELETE FROM files WHERE path=? COLLATE NOCASE", (p,))
                c2 = con.execute("DELETE FROM album_files WHERE path=?", (p,))
                if c1.rowcount or c2.rowcount:
                    removed += 1
        return removed

    @staticmethod
    def _row_to_rec(r) -> FileRecord:
        keys = set(r.keys())
        return FileRecord(
            path=r["path"], folder=r["folder"], name=r["name"], ext=r["ext"] or "",
            size=r["size"] or 0, mtime=r["mtime"] or 0.0, is_raw=bool(r["is_raw"]),
            width=r["width"] or 0, height=r["height"] or 0, camera=r["camera"] or "",
            model=r["model"] or "", lens=r["lens"] or "", iso=r["iso"],
            shutter=r["shutter"] or "",
            shutter_s=r["shutter_s"] if "shutter_s" in keys else None,
            aperture=r["aperture"], focal=r["focal"],
            shot_time=r["shot_time"] or "", rating=r["rating"] or 0,
            label=r["label"] or 0, protected=bool(r["protected"]),
            adjustments=r["adjustments"],
            iptc=r["iptc"] if "iptc" in keys else None,
            gps_lat=r["gps_lat"] if "gps_lat" in keys else None,
            gps_lon=r["gps_lon"] if "gps_lon" in keys else None,
            gps_alt=r["gps_alt"] if "gps_alt" in keys else None,
        )
