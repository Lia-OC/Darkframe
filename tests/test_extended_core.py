"""Extended regression tests for model, persistence, logging and helpers."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from darkframe import logging_setup
from darkframe.app_paths import app_data_root
from darkframe.model import adjustments as A
from darkframe.model import catalog as CAT
from darkframe.model import fileops as FO
from darkframe.model import sidecar as SC


@pytest.fixture()
def appdata(tmp_path, monkeypatch):
    base = tmp_path / "appdata"
    monkeypatch.setenv("LOCALAPPDATA", str(base))
    monkeypatch.setenv("XDG_DATA_HOME", str(base))
    return base


def test_app_data_root_respects_environment(tmp_path, monkeypatch):
    base = tmp_path / "somewhere"
    monkeypatch.setenv("LOCALAPPDATA", str(base))
    root = app_data_root()
    assert root.startswith(str(base))
    assert root.endswith("Darkframe")


# ---------------------------------------------------------------------------
# Adjustment helpers
# ---------------------------------------------------------------------------

def test_adjustments_deep_merge_and_section_helpers():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": "keep"}
    A.deep_merge(base, {"a": {"x": 2, "z": 3}, "b": {"nested": True}})
    assert base["a"] == {"x": 2, "y": [1, 2], "z": 3}
    assert base["b"] == {"nested": True}

    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 1.25
    adj["light_color"]["brightness"] = 10.0
    adj["enabled"]["lens"] = False
    picked = A.extract_sections(adj, ["exposure", "lens"])
    assert picked["exposure"]["ev"] == 1.25
    assert picked["enabled"]["lens"] is False
    assert "light_color" not in picked

    merged = A.merge_selected_adjustments(A.default_adjustments(), adj, ["exposure"])
    assert merged["exposure"]["ev"] == 1.25
    assert merged["light_color"]["brightness"] == 0.0
    assert "lens" not in A.modified_sections(merged)

    ids = {A.new_id() for _ in range(100)}
    assert len(ids) == 100 and all(len(i) == 32 for i in ids)


def test_adjustments_describe_diff_covers_sections():
    d = A.default_adjustments()
    assert A.describe_diff(d, d) == "Adjustment"

    b = A.copy_adjustments(d); b["exposure"]["ev"] = 0.75
    assert A.describe_diff(d, b) == "Exposure +0.75 EV"

    b = A.copy_adjustments(d); b["white_balance"]["mode"] = "color_temperature"
    assert "Color Temperature" in A.describe_diff(d, b)
    b = A.copy_adjustments(d); b["white_balance"]["temp"] = 6200
    assert "6200 K" in A.describe_diff(d, b)

    b = A.copy_adjustments(d); b["white_balance"]["tint"] = 12
    assert A.describe_diff(d, b) == "White Balance Tint"

    b = A.copy_adjustments(d); b["picture_control"]["name"] = "vivid"
    assert "Picture Control" in A.describe_diff(d, b)

    b = A.copy_adjustments(d); b["active_dlighting"] = "high"
    assert "Active D-Lighting" in A.describe_diff(d, b)

    b = A.copy_adjustments(d); b["color_booster"]["amount"] = 30
    assert A.describe_diff(d, b) == "Color Booster 30"

    b = A.copy_adjustments(d); b["light_color"]["contrast"] = 15
    assert A.describe_diff(d, b) == "Contrast +15"

    b = A.copy_adjustments(d); b["geometry"]["rotation"] = 90
    assert A.describe_diff(d, b) == "Rotate 90°"
    b = A.copy_adjustments(d); b["geometry"]["flip_h"] = True
    assert A.describe_diff(d, b) == "Flip Horizontal"
    b = A.copy_adjustments(d); b["geometry"]["flip_v"] = True
    assert A.describe_diff(d, b) == "Flip Vertical"
    b = A.copy_adjustments(d); b["geometry"]["straighten"] = 2.5
    assert "Straighten" in A.describe_diff(d, b)
    b = A.copy_adjustments(d); b["geometry"]["crop"] = [0.1, 0.1, 0.5, 0.5]
    assert A.describe_diff(d, b) == "Crop"
    b = A.copy_adjustments(d); b["geometry"]["perspective_h"] = 10
    assert A.describe_diff(d, b) == "Perspective Keystone"

    b = A.copy_adjustments(d); b["retouch"]["spots"] = [{"x": 0.5, "y": 0.5, "r": 0.02}]
    assert "Retouch Brush" in A.describe_diff(d, b)
    b = A.copy_adjustments(d); b["portrait"]["skin_softening"] = "weak"
    assert "Skin Softening" in A.describe_diff(d, b)
    b = A.copy_adjustments(d); b["sharpness"]["amount"] = 25
    assert A.describe_diff(d, b) == "Sharpness 25"
    b = A.copy_adjustments(d); b["noise_reduction"]["luminance"] = 30
    assert A.describe_diff(d, b) == "Luminance NR 30"

    # Multi-section and section toggle paths.
    b = A.copy_adjustments(d)
    b["exposure"]["ev"] = 0.2; b["light_color"]["brightness"] = 5; b["sharpness"]["amount"] = 10
    assert "+1" in A.describe_diff(d, b)
    b = A.copy_adjustments(d); b["enabled"]["lens"] = False
    assert "Disable" in A.describe_diff(d, b) and "Lens" in A.describe_diff(d, b)
    b = A.copy_adjustments(d); b["exposure"]["ev"] = 0.2
    assert A.describe_diff(b, d) == "Reset All Adjustments"


def test_adjustments_presets_roundtrip_and_corrupt_files(appdata, tmp_path):
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = -0.6
    p = A.save_preset("My Preset/Test", adj, partial=True)
    listed = A.list_presets()
    assert any(x["path"] == str(p) and x["partial"] for x in listed)
    loaded = A.load_preset(str(p))
    assert loaded["exposure"]["ev"] == -0.6

    d = A.presets_dir()
    (d / "broken.json").write_text("{not json", encoding="utf-8")
    (d / "list.json").write_text("[1,2]", encoding="utf-8")
    (d / "noname.json").write_text(json.dumps({"adjustments": {}}), encoding="utf-8")
    names = [x["name"] for x in A.list_presets()]
    assert "noname" in names and "broken" not in names
    A.delete_preset(str(p))
    assert not p.exists()


def test_adjustments_presets_survive_unwritable_appdata(appdata, tmp_path, monkeypatch):
    bad = tmp_path / "not_a_dir"
    bad.write_text("x", encoding="utf-8")
    monkeypatch.setenv("LOCALAPPDATA", str(bad))
    assert A.list_presets() == []
    assert SC.list_iptc_presets() == []
    with pytest.raises(OSError):
        A.save_preset("x", A.default_adjustments())


def test_adjustments_normalize_fuzz_malformed_values():
    weird = {
        "enabled": {"exposure": "yes"},
        "exposure": {"ev": float("nan")},
        "white_balance": {"mode": 42, "temp": "hot", "gray_point": [float("inf"), 0.5]},
        "picture_control": {"name": None, "apply": 1e309, "grading": [], "blender": "bad"},
        "levels_curves": {"rgb": "bad", "in_black": "x"},
        "lch": {"master": [[0, 0], ["a", "b"]], "lightness": "bad"},
        "geometry": {"rotation": 1000000, "crop": "nope", "custom_aspect": ["a", 2]},
        "retouch": {"spots": "bad", "control_points": [{"x": "no"}], "dust_off": {"intensity": "x"}},
        "portrait": {"red_eye": {"regions": [{"x": "bad"}]}, "skin_softening": []},
        "noise_reduction": {"luminance": 999, "method": "???"},
        "sharpness": {"channels": {"red": "x", "blue": 1000}},
        "unknown_section": {"keep": 1},
    }
    out = A.normalize(weird)
    json.dumps(out, allow_nan=False)
    assert out["levels_curves"]["rgb"] == [[0, 0], [255, 255]]
    assert out["geometry"]["rotation"] in (-360, 0, 360)
    assert out["retouch"]["spots"] == []
    assert out["retouch"]["control_points"] == []
    assert json.loads(A.adjustments_to_json(weird)) == out
    assert A.adjustments_from_json("{bad") == A.default_adjustments()


# ---------------------------------------------------------------------------
# Sidecar / IPTC
# ---------------------------------------------------------------------------

def test_sidecar_iptc_normalization_and_has_iptc():
    assert SC.has_iptc(None) is False
    assert SC.has_iptc({}) is False
    assert SC.normalize_iptc("bad") == SC.empty_iptc()
    n = SC.normalize_iptc({"title": "  Hi ", "keywords": "a, b,, c "})
    assert n["title"] == "Hi" and n["keywords"] == ["a", "b", "c"]
    n2 = SC.normalize_iptc({"keywords": [1, " x ", "", None], "credit": 42})
    assert n2["keywords"] == ["1", "x"]
    assert n2["credit"] == "42"
    assert SC.has_iptc({"keywords": ["k"]}) is True


def test_sidecar_find_precedence_and_delete_variants(tmp_path):
    img = tmp_path / "shot.NEF"
    img.write_bytes(b"raw")
    assert SC.find_sidecar(str(img)) is None
    shared_upper = tmp_path / "shot.XMP"
    shared_upper.write_text("<x/>", encoding="utf-8")
    found = SC.find_sidecar(str(img))
    assert found is not None and os.path.normcase(os.path.basename(found)) == "shot.xmp"
    dedicated_upper = tmp_path / "shot.NEF.XMP"
    dedicated_upper.write_text("<x/>", encoding="utf-8")
    found = SC.find_sidecar(str(img))
    assert found is not None and os.path.normcase(os.path.basename(found)) == "shot.nef.xmp"
    assert SC.delete_sidecar(str(img)) is True
    assert not dedicated_upper.exists() and not shared_upper.exists()
    assert SC.delete_sidecar(str(img)) is False


def test_sidecar_iptc_presets_roundtrip_and_corrupt(appdata):
    SC.save_iptc_preset("Press/One", {"title": "T", "keywords": ["a", "b"]})
    items = SC.list_iptc_presets()
    assert len(items) == 1
    loaded = SC.load_iptc_preset(items[0]["path"])
    assert loaded["title"] == "T" and loaded["keywords"] == ["a", "b"]
    d = SC.iptc_presets_dir()
    (d / "broken.json").write_text("{", encoding="utf-8")
    (d / "plain.json").write_text(json.dumps({"iptc": {"title": "P"}}), encoding="utf-8")
    assert any(x["name"] == "plain" for x in SC.list_iptc_presets())
    SC.delete_iptc_preset(items[0]["path"])
    assert SC.list_iptc_presets() == [{"name": "plain", "path": str(d / "plain.json")}]


def test_sidecar_exchange_file_roundtrip_and_error(appdata, tmp_path):
    adj = A.default_adjustments(); adj["exposure"]["ev"] = 0.4
    out = tmp_path / "x.dfadj.json"
    SC.save_adjustment_file(str(out), adj)
    assert SC.load_adjustment_file(str(out))["exposure"]["ev"] == 0.4
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(adj), encoding="utf-8")
    assert SC.load_adjustment_file(str(raw))["exposure"]["ev"] == 0.4
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(Exception):
        SC.load_adjustment_file(str(bad))


def test_sidecar_snapshots_and_clear_fields(tmp_path):
    img = tmp_path / "s.NEF"; img.write_bytes(b"raw")
    snap = [{"id": "1", "label": "v1", "ts": 1.0, "adjustments": A.default_adjustments()}]
    SC.write_sidecar(str(img), rating=4, label=2, protected=True,
                     iptc={"title": "T"}, gps={"lat": 10.0, "lon": 20.0, "alt": 5.0}, snapshots=snap)
    r = SC.read_sidecar(str(img))
    assert r["rating"] == 4 and r["label"] == 2 and r["protected"] is True
    assert r["snapshots"] and r["snapshots"][0]["label"] == "v1"
    assert r["gps"]["lat"] == 10.0 and r["iptc"]["title"] == "T"
    # Explicit clears should overwrite stored values.
    SC.write_sidecar(str(img), rating=0, label=0, protected=False, iptc={}, gps={}, snapshots=[])
    r2 = SC.read_sidecar(str(img))
    assert r2["rating"] == 0 and r2["protected"] is False
    assert not r2.get("gps") and not r2.get("iptc") and not r2.get("snapshots")


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

def test_catalog_full_crud_and_queries(tmp_path):
    c = CAT.Catalog(str(tmp_path / "cat.db"))
    folder = str(tmp_path / "photos")
    c.add_folder(folder, favorite=1)
    c.add_folder(folder, favorite=1)
    c.set_favorite(folder, False)
    assert c.recent_folders() == [folder] and c.favorites() == []
    c.set_favorite(folder, True)
    assert c.favorites() == [folder]

    aid = c.create_album("Trip")
    assert c.create_album("Trip") == aid
    with pytest.raises(ValueError):
        c.create_album("  ")
    c.rename_album(aid, "Trip 2")
    with pytest.raises(ValueError):
        c.rename_album(aid, "")
    assert c.list_albums()[0]["name"] == "Trip 2"

    p1 = str(tmp_path / "photos" / "a.nef")
    p2 = str(tmp_path / "photos" / "b.jpg")
    rec1 = CAT.FileRecord(path=p1, folder=folder, name="a.nef", ext="nef")
    rec2 = CAT.FileRecord(path=p2, folder=folder, name="b.jpg", ext="jpg", rating=3)
    c.upsert_file(rec1)
    c.upsert_files_batch([rec2])
    assert c.get(p1).name == "a.nef"
    assert len(c.list_folder(folder)) == 2
    assert set(c.get_folder_map(folder)) == {p1, p2}
    c.update_meta(p1, rating=5, nonexistent="ignored")
    assert c.get(p1).rating == 5
    c.update_meta(p1, **{"bad column": 1})

    assert c.add_to_album(aid, [p1, p2]) == 2
    assert c.add_to_album(aid, [p1]) == 0
    assert c.albums_for_file(p1) == [aid]
    assert set(c.album_paths(aid)) == {p1, p2}
    c.remove_from_album(aid, [p1])
    assert c.album_paths(aid) == [p2]
    c.remove_missing(folder, {os.path.normcase(os.path.abspath(p2))})
    assert c.get(p1) is None and c.get(p2) is not None

    sid = c.save_smartlist("Best", {"min_rating": 4})
    assert c.list_smartlists()[0]["name"] == "Best"
    c.save_smartlist("Best", {"min_rating": 5})
    assert c.list_smartlists()[0]["filter"]["min_rating"] == 5
    c.delete_smartlist(sid)
    assert c.list_smartlists() == []
    c.delete_album(aid)
    assert c.list_albums() == []

    # remove_paths / rename_paths incl. swap
    c.upsert_files_batch([
        CAT.FileRecord(path=p1, folder=folder, name="a.nef", ext="nef", adjustments="{}"),
        CAT.FileRecord(path=p2, folder=folder, name="b.jpg", ext="jpg"),
    ])
    assert c.all_with_adjustments()[0].path == p1
    swapped = c.rename_paths({p1: p2, p2: p1})
    assert swapped == 2
    r1, r2 = c.get(p1), c.get(p2)
    assert r1 is not None and r2 is not None
    assert (r1.name, r1.rating) == ("a.nef", 0) and (r2.name, r2.rating) == ("b.jpg", 0)
    assert c.remove_paths([p1, p2, "missing"]) == 2
    assert c.get(p1) is None and c.get(p2) is None
    c.close()


def test_catalog_corrupt_database_is_quarantined(tmp_path):
    path = tmp_path / "cat.db"
    path.write_bytes(b"not a sqlite database at all" * 8)
    c = CAT.Catalog(str(path))
    c.add_folder("X")
    assert c.recent_folders() == ["X"]
    backups = list(tmp_path.glob("cat.db.corrupt-*"))
    assert backups, "corrupt catalog was not moved aside"
    c.close()


def test_catalog_invalid_path_and_default_path(tmp_path, monkeypatch, appdata):
    # default path lives under the isolated app-data directory
    p = CAT.default_catalog_path()
    assert p.startswith(str(appdata))
    c = CAT.Catalog(p)
    c.close()
    # a path that is an existing directory should fail with a sqlite error
    with pytest.raises(sqlite3.OperationalError):
        CAT.Catalog(str(tmp_path))


def test_catalog_concurrent_upserts_and_reads(tmp_path):
    c = CAT.Catalog(str(tmp_path / "thread.db"))
    errors = []

    def worker(i: int):
        try:
            for j in range(10):
                p = str(tmp_path / f"w{i}_{j}.jpg")
                c.upsert_file(CAT.FileRecord(path=p, folder=str(tmp_path), name=os.path.basename(p), ext="jpg"))
                c.get(p); c.list_folder(str(tmp_path)); c.recent_folders()
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert not errors
    assert len(c.list_folder(str(tmp_path))) == 40
    c.close()


# ---------------------------------------------------------------------------
# File operations
# ---------------------------------------------------------------------------

def test_fileops_helpers_and_rename_edge_cases(tmp_path):
    img = tmp_path / "photo.raw"
    img.write_bytes(b"1")
    assert FO._sanitize_name('a<>:"/\\|?*b') == "a_________b"
    assert FO._sanitize_name("   ", fallback="x") == "x"
    assert FO.rename_file(str(img), "photo") == str(img)
    new = FO.rename_file(str(img), "renamed")
    assert Path(new).name == "renamed.raw" and not img.exists()
    # collision auto-rename
    other = tmp_path / "other.raw"; other.write_bytes(b"2")
    new2 = FO.rename_file(str(other), "renamed")
    assert Path(new2).name == "renamed_1.raw"
    # unique destination reserved set
    d = FO._unique_dest(str(tmp_path), "renamed.raw", {FO._norm(str(tmp_path / "renamed.raw"))})
    assert d.endswith("renamed_2.raw")


def test_fileops_copy_files_rolls_back_on_failure(tmp_path, monkeypatch):
    src = tmp_path / "src"; dst = tmp_path / "dst"; src.mkdir(); dst.mkdir()
    a = src / "a.jpg"; b = src / "b.jpg"
    a.write_bytes(b"a"); b.write_bytes(b"b")
    real_copy = FO.shutil.copy2
    calls = {"n": 0}

    def flaky(s, d):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real_copy(s, d)

    monkeypatch.setattr(FO.shutil, "copy2", flaky)
    with pytest.raises(OSError):
        FO.copy_files([str(a), str(b)], str(dst))
    assert not list(dst.iterdir())


def test_fileops_batch_preview_and_noop(tmp_path):
    a = tmp_path / "a.jpg"; b = tmp_path / "b.jpg"
    a.write_bytes(b"a"); b.write_bytes(b"b")
    prev = FO.preview_batch_rename([str(a), str(b)], "same")
    assert [x[1] for x in prev] == ["same.jpg", "same_1.jpg"]
    assert FO.preview_batch_rename([], "x") == []
    assert FO.batch_rename_files([], "x") == []
    # invalid template falls back safely
    res = FO.batch_rename_files([str(a)], "{unknown}")
    assert len(res) == 1 and Path(res[0][1]).exists()


def test_fileops_trash_missing_and_protected_no_delete(tmp_path):
    protected = tmp_path / "p.jpg"; protected.write_bytes(b"p")
    SC.write_sidecar(str(protected), protected=True)
    missing = str(tmp_path / "missing.jpg")
    res = FO.trash_files([str(protected), missing], protected_paths=[])
    assert str(protected) in res["skipped_protected"]
    assert any("does not exist" in e for e in res["errors"])
    assert protected.exists()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def test_logging_paths_read_clear_and_unwritable(appdata, tmp_path, monkeypatch):
    p = logging_setup.log_file_path()
    assert str(p).startswith(str(appdata))
    parent = p.parent
    parent.mkdir(parents=True, exist_ok=True)
    p.write_text("hello log\n", encoding="utf-8")
    assert "hello log" in logging_setup.read_recent_log()
    assert logging_setup.clear_log() is True
    assert logging_setup.read_recent_log() == ""

    bad = tmp_path / "file_not_dir"
    bad.write_text("x", encoding="utf-8")
    monkeypatch.setenv("LOCALAPPDATA", str(bad))
    assert logging_setup.read_recent_log() == ""
    assert logging_setup.clear_log() is False
