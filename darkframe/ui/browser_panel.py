"""Left Browser Dock panel: Favorite Folders, Albums, Smart Lists, and Folders tree
with native drag-and-drop support for albums and file moves/copies."""
from __future__ import annotations

import json
import os
import time

from PySide6.QtCore import QDir, QModelIndex, QSize, Qt, Signal
from PySide6.QtWidgets import (QFileSystemModel, QHBoxLayout, QInputDialog, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QSplitter, QToolButton, QTreeView,
                               QVBoxLayout, QWidget)

from ..logging_setup import get_logger
from ..model.catalog import Catalog
from .theme import make_icon
from .thumb_view import MIME_DARKFRAME_PATHS

_LOG = get_logger("ui.browser_panel")


def _make_header_bar(title: str, icon_name: str, actions: list[tuple[str, str, object]]) -> QWidget:
    bar = QWidget()
    bar.setObjectName("browserSectionHeader")
    bar.setAttribute(Qt.WA_StyledBackground, True)
    bar.setFixedHeight(26)
    hl = QHBoxLayout(bar)
    hl.setContentsMargins(6, 2, 4, 2)
    hl.setSpacing(5)
    ic_lbl = QLabel()
    ic_lbl.setProperty("_glyph_name", icon_name)
    ic_lbl.setProperty("_glyph_size", 14)
    ic_lbl.setPixmap(make_icon(icon_name, 14).pixmap(14, 14))
    hl.addWidget(ic_lbl)
    t = QLabel(title)
    t.setObjectName("sectionTitle")
    hl.addWidget(t)
    hl.addStretch(1)
    for iname, tip, slot in actions:
        b = QToolButton()
        b.setObjectName("headerBtn")
        b.setProperty("_icon_name", iname)
        b.setProperty("_icon_size", 13)
        b.setIcon(make_icon(iname, 13))
        b.setIconSize(QSize(13, 13))
        b.setFixedSize(20, 20)
        b.setToolTip(tip)
        b.clicked.connect(slot)
        hl.addWidget(b)
    return bar


def _extract_dropped_paths(mime) -> list[str]:
    paths: list[str] = []
    if mime.hasFormat(MIME_DARKFRAME_PATHS):
        try:
            raw = bytes(mime.data(MIME_DARKFRAME_PATHS)).decode("utf-8", "replace")
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                paths.extend(str(p) for p in parsed if isinstance(p, str))
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Ignoring malformed drag mime payload: %s", exc)
    if not paths and mime.hasUrls():
        for u in mime.urls():
            if u.isLocalFile():
                paths.append(u.toLocalFile())
    # Normalize boundary paths so Explorer URL drops match native scanned paths.
    return [os.path.normpath(os.path.abspath(p)) if p else p for p in paths]


class _DropAlbumList(QListWidget):
    """Album list accepting dropped thumbnail paths to add images into an album."""

    filesDropped = Signal(int, list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        paths = [p for p in _extract_dropped_paths(event.mimeData()) if os.path.isfile(p)]
        if paths:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        it = self.itemAt(event.position().toPoint())
        if it is not None and it.data(Qt.UserRole) is not None:
            self.setCurrentItem(it)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        it = self.itemAt(event.position().toPoint())
        paths = [p for p in _extract_dropped_paths(event.mimeData()) if os.path.isfile(p)]
        if it is not None and it.data(Qt.UserRole) is not None and paths:
            event.acceptProposedAction()
            self.filesDropped.emit(int(it.data(Qt.UserRole)), paths)
        else:
            event.ignore()


class _DropFolderTree(QTreeView):
    """Folder tree accepting dropped thumbnail paths (Move by default, Copy when Ctrl held)."""

    filesDropped = Signal(str, list, bool)  # dest_dir, paths, is_copy

    def __init__(self, fs_model: QFileSystemModel, parent=None):
        super().__init__(parent)
        self._fs_model = fs_model
        self.setAcceptDrops(True)

    def _dir_at(self, pos) -> str | None:
        idx = self.indexAt(pos)
        if not idx.isValid():
            return None
        p = self._fs_model.filePath(idx)
        return p if (p and os.path.isdir(p)) else None

    def dragEnterEvent(self, event):
        paths = [p for p in _extract_dropped_paths(event.mimeData()) if os.path.isfile(p)]
        if paths:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        dest = self._dir_at(event.position().toPoint())
        if dest:
            event.setDropAction(Qt.CopyAction if (event.modifiers() & Qt.ControlModifier) else Qt.MoveAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        dest = self._dir_at(event.position().toPoint())
        paths = [p for p in _extract_dropped_paths(event.mimeData()) if os.path.isfile(p)]
        if dest and paths:
            is_copy = bool(event.modifiers() & Qt.ControlModifier)
            event.setDropAction(Qt.CopyAction if is_copy else Qt.MoveAction)
            event.accept()
            self.filesDropped.emit(dest, paths, is_copy)
        else:
            event.ignore()


class BrowserPanel(QWidget):
    """Left Browser Dock: Favorites, Albums, Smart Lists, and Folders inside a splitter."""

    folderSelected = Signal(str)
    albumSelected = Signal(int, str)
    smartlistSelected = Signal(dict, str)
    saveSmartlistRequested = Signal()
    filesDroppedOnAlbum = Signal(int, list)
    filesDroppedOnFolder = Signal(str, list, bool)
    albumDeleted = Signal(int)

    def __init__(self, catalog: Catalog, parent=None):
        super().__init__(parent)
        self.catalog = catalog
        self._current_folder: str | None = None
        self._last_emit: tuple[str, float] = ("", 0.0)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)

        # 1. Favorite Folders
        fav_box = QWidget()
        fv = QVBoxLayout(fav_box)
        fv.setContentsMargins(0, 0, 0, 0)
        fv.setSpacing(0)
        fv.addWidget(_make_header_bar("Favorite Folders", "favorite_star", [
            ("plus", "Add current folder to Favorites", self._add_favorite_current),
            ("minus", "Remove selected favorite", self._remove_favorite_selected),
        ]))
        self.fav_list = QListWidget()
        self.fav_list.setMinimumHeight(40)
        self.fav_list.itemClicked.connect(lambda it: self._emit_folder(it.data(Qt.UserRole)))
        self.fav_list.itemActivated.connect(lambda it: self._emit_folder(it.data(Qt.UserRole)))
        fv.addWidget(self.fav_list, 1)
        splitter.addWidget(fav_box)

        # 2. Albums
        alb_box = QWidget()
        av = QVBoxLayout(alb_box)
        av.setContentsMargins(0, 0, 0, 0)
        av.setSpacing(0)
        av.addWidget(_make_header_bar("Albums", "album_stack", [
            ("plus", "Create new album…", self._new_album),
            ("pencil", "Rename selected album…", self._rename_album),
            ("trash", "Delete selected album", self._delete_album),
        ]))
        self.album_list = _DropAlbumList()
        self.album_list.setMinimumHeight(40)
        self.album_list.itemClicked.connect(self._on_album_clicked)
        self.album_list.filesDropped.connect(self.filesDroppedOnAlbum)
        av.addWidget(self.album_list, 1)
        splitter.addWidget(alb_box)

        # 3. Smart Lists (saved filters)
        sm_box = QWidget()
        sv = QVBoxLayout(sm_box)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(0)
        sv.addWidget(_make_header_bar("Smart Lists", "smartlist_filter", [
            ("plus", "Save current filter as Smart List…", self.saveSmartlistRequested.emit),
            ("trash", "Delete selected Smart List", self._delete_smartlist),
        ]))
        self.smart_list = QListWidget()
        self.smart_list.setMinimumHeight(40)
        self.smart_list.itemClicked.connect(self._on_smartlist_clicked)
        sv.addWidget(self.smart_list, 1)
        splitter.addWidget(sm_box)

        # 4. Folders tree (rooted at Computer/Drives so all drives stay navigable)
        fld_box = QWidget()
        flv = QVBoxLayout(fld_box)
        flv.setContentsMargins(0, 0, 0, 0)
        flv.setSpacing(0)
        flv.addWidget(_make_header_bar("Folders", "folder_tree", [
            ("folder_open", "Go to parent folder", self._go_up_folder),
        ]))
        self.fs_model = QFileSystemModel(self)
        self.fs_model.setFilter(QDir.AllDirs | QDir.NoDotAndDotDot)
        self.fs_model.setRootPath("")
        self.tree = _DropFolderTree(self.fs_model)
        self.tree.setModel(self.fs_model)
        self.tree.filesDropped.connect(self.filesDroppedOnFolder)
        self.tree.setRootIndex(self.fs_model.index(""))
        self.tree.setHeaderHidden(True)
        for col in (1, 2, 3):
            self.tree.hideColumn(col)
        self.tree.setAnimated(True)
        self.tree.setIndentation(14)
        self.tree.clicked.connect(self._on_tree_clicked)
        self.tree.activated.connect(self._on_tree_clicked)
        flv.addWidget(self.tree, 1)
        splitter.addWidget(fld_box)

        splitter.setSizes([86, 94, 86, 520])
        lay.addWidget(splitter, 1)

        self.refresh_favorites()
        self.refresh_albums()
        self.refresh_smartlists()

    def _emit_folder(self, path: str | None):
        if not path or not os.path.isdir(str(path)):
            return
        p = str(path)
        now = time.monotonic()
        if self._last_emit[0] == p and (now - self._last_emit[1]) < 0.35:
            return
        self._last_emit = (p, now)
        self.folderSelected.emit(p)

    def _go_up_folder(self):
        if not self._current_folder:
            return
        parent = os.path.dirname(os.path.normpath(self._current_folder))
        if parent and parent != self._current_folder and os.path.isdir(parent):
            self._emit_folder(parent)

    def set_current_folder(self, path: str | None):
        self._current_folder = path

    def _add_favorite_current(self):
        if self._current_folder:
            self.catalog.set_favorite(self._current_folder, True)
            self.refresh_favorites()

    def _remove_favorite_selected(self):
        it = self.fav_list.currentItem()
        if it is not None:
            self.catalog.set_favorite(str(it.data(Qt.UserRole)), False)
            self.refresh_favorites()

    def refresh_favorites(self):
        self.fav_list.clear()
        for p in self.catalog.favorites():
            it = QListWidgetItem(make_icon("folder_tree", 13), os.path.basename(p) or p)
            it.setData(Qt.UserRole, p)
            it.setToolTip(p)
            self.fav_list.addItem(it)

    def refresh_albums(self):
        self.album_list.clear()
        for alb in self.catalog.list_albums():
            it = QListWidgetItem(make_icon("album_stack", 13), f"{alb['name']} ({alb['count']})")
            it.setData(Qt.UserRole, alb["id"])
            it.setData(Qt.UserRole + 1, alb["name"])
            self.album_list.addItem(it)

    def refresh_smartlists(self):
        self.smart_list.clear()
        if not hasattr(self.catalog, "list_smartlists"):
            return
        for sm in self.catalog.list_smartlists():
            it = QListWidgetItem(make_icon("smartlist_filter", 13), sm["name"])
            it.setData(Qt.UserRole, sm["id"])
            it.setData(Qt.UserRole + 1, sm.get("filter") or {})
            it.setData(Qt.UserRole + 2, sm["name"])
            self.smart_list.addItem(it)

    def _on_album_clicked(self, it: QListWidgetItem):
        aid = it.data(Qt.UserRole)
        name = it.data(Qt.UserRole + 1) or it.text()
        if aid is not None:
            self.albumSelected.emit(int(aid), str(name))

    def _on_smartlist_clicked(self, it: QListWidgetItem):
        flt = it.data(Qt.UserRole + 1)
        name = str(it.data(Qt.UserRole + 2) or it.text())
        if isinstance(flt, dict):
            self.smartlistSelected.emit(dict(flt), name)

    def _delete_smartlist(self):
        it = self.smart_list.currentItem()
        if it is None or not hasattr(self.catalog, "delete_smartlist"):
            return
        name = str(it.data(Qt.UserRole + 2) or it.text() or "this smart list")
        ans = QMessageBox.question(self, "Delete Smart List",
                                   f"Delete smart list '{name}'? This cannot be undone.",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        sid = int(it.data(Qt.UserRole))
        self.catalog.delete_smartlist(sid)
        self.refresh_smartlists()

    def _new_album(self):
        name, ok = QInputDialog.getText(self, "New Album", "Album name:")
        if ok and name.strip():
            self.catalog.create_album(name.strip())
            self.refresh_albums()

    def _rename_album(self):
        it = self.album_list.currentItem()
        if it is None:
            return
        aid = int(it.data(Qt.UserRole))
        old = str(it.data(Qt.UserRole + 1) or "")
        name, ok = QInputDialog.getText(self, "Rename Album", "New album name:", text=old)
        if ok and name.strip():
            try:
                self.catalog.rename_album(aid, name.strip())
                self.refresh_albums()
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "Rename Album", str(e))

    def _delete_album(self):
        it = self.album_list.currentItem()
        if it is None:
            return
        aid = int(it.data(Qt.UserRole))
        name = str(it.data(Qt.UserRole + 1) or "this album")
        ans = QMessageBox.question(self, "Delete Album",
                                   f"Delete album '{name}'? Images stay on disk, but the album cannot be restored.",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        self.catalog.delete_album(aid)
        self.refresh_albums()
        self.albumDeleted.emit(aid)

    def set_root(self, path: str):
        """Expand ancestor folders down to `path` while keeping the full drive tree visible."""
        idx = self.fs_model.index(path)
        if not idx.isValid():
            return
        root_idx = self.fs_model.index("")
        if self.tree.rootIndex() != root_idx:
            self.tree.setRootIndex(root_idx)
        ancestors = []
        p = idx.parent()
        while p.isValid() and p != root_idx:
            ancestors.append(p)
            p = p.parent()
        for anc in reversed(ancestors):
            self.tree.expand(anc)
        self.tree.setCurrentIndex(idx)
        self.tree.scrollTo(idx)
        for col in (1, 2, 3):
            self.tree.hideColumn(col)

    def _on_tree_clicked(self, idx: QModelIndex):
        p = self.fs_model.filePath(idx)
        if p and os.path.isdir(p):
            self._emit_folder(p)
