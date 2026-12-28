"""Auto-Edit (Smart Enhance) tab.

All automatic-editing functionality lives in this dedicated right-dock tab and
never runs on image load or preview: the user explicitly chooses Analyze or
Auto-Edit.  The Edit tab remains manual-only adjustments.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QRadioButton, QScrollArea, QVBoxLayout, QWidget)

from ..engine import auto_edit as AE
from .theme import make_icon
from .widgets import CollapsibleSection, SliderRow, TickCheckBox

_INITIAL_SUMMARY = (
    "Nothing is applied automatically. Click <b>Analyze</b> to inspect exposure, "
    "white balance, focus, noise &amp; card/text structure, or click "
    "<b>Auto-Edit</b> to apply proposed edits non-destructively."
)


class AutoEditPanel(QScrollArea):
    autoEditAnalyzeRequested = Signal(str, float, bool)
    autoEditApplyRequested = Signal(str, float, bool)
    autoEditBatchRequested = Signal(str, float, bool, bool)
    autoEditUndoRequested = Signal()
    aiDenoiseChanged = Signal(bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("editScroll")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        container = QWidget()
        container.setObjectName("sectionBody")
        self._vbox = QVBoxLayout(container)
        self._vbox.setContentsMargins(6, 6, 6, 8)
        self._vbox.setSpacing(6)

        self._section = self._build_auto_edit()
        self._vbox.addWidget(self._section)
        self._vbox.addStretch(1)
        self.setWidget(container)

    def _build_auto_edit(self) -> CollapsibleSection:
        sec = CollapsibleSection(
            "Auto-Edit (Smart Enhance)",
            checkable=False,
            expanded=True,
            icon_name="sec_auto",
        )

        note = QLabel(
            "Manual tools only — browsing and previewing never applies edits. "
            "Analyze previews a proposal without changing the image; Auto-Edit "
            "applies the proposed adjustments non-destructively."
        )
        note.setObjectName("dimLabel")
        note.setWordWrap(True)
        sec.add_row(note)

        mode_row = QWidget()
        ml = QHBoxLayout(mode_row)
        ml.setContentsMargins(2, 2, 2, 2)
        ml.setSpacing(6)
        mlbl = QLabel("Scene Mode")
        mlbl.setObjectName("sliderName")
        mlbl.setMinimumWidth(84)
        ml.addWidget(mlbl)
        self._auto_mode_combo = QComboBox()
        for key, label in AE.AUTO_MODES:
            self._auto_mode_combo.addItem(label, key)
        self._auto_mode_combo.setToolTip(
            "Auto Detect inspects tone, white balance, noise, focus, card/text structure,\n"
            "and outdoor sky/foliage/urban cues.\n"
            "Choose 'Card / Document / Text' to maximize readability on trading cards or printed text."
        )
        ml.addWidget(self._auto_mode_combo, 1)
        sec.add_row(mode_row)

        self._auto_strength = SliderRow(
            "Strength", 0.0, 100.0, AE.DEFAULT_STRENGTH, step=1.0, decimals=0, suffix="%",
            default=AE.DEFAULT_STRENGTH,
            tip="Overall strength of the proposed automatic edits.\n"
                "Default 60% keeps results natural; raise toward 100% for a bolder look."
        )
        sec.add_row(self._auto_strength)

        self._auto_ai_chk = TickCheckBox("AI Denoise (neural model)")
        self._auto_ai_chk.setChecked(False)
        self._auto_ai_chk.setToolTip(
            "Use a bundled neural denoiser when Auto-Edit detects noise.\n"
            "Runs locally with ONNX Runtime / DirectML (CPU fallback) at a 50% blend\n"
            "with the original pixels. Models: NAFNet width-32 (MIT) and NIND UNet (GPL-3.0).\n"
            "Off = classical noise reduction only."
        )
        self._auto_ai_chk.toggled.connect(self._emit_ai_changed)
        sec.add_row(self._auto_ai_chk)

        ai_model_row = QWidget()
        al = QHBoxLayout(ai_model_row)
        al.setContentsMargins(2, 0, 2, 2)
        al.setSpacing(8)
        ai_lbl = QLabel("Model")
        ai_lbl.setObjectName("sliderName")
        al.addWidget(ai_lbl)
        self._auto_ai_group = QButtonGroup(self)
        self._auto_ai_group.setExclusive(True)
        self._auto_ai_nafnet = QRadioButton("NAFNet width-32")
        self._auto_ai_nafnet.setToolTip(
            "NAFNet width-32 (MIT) — balanced neural denoise trained on SIDD real camera noise;\n"
            "credit: Megvii Research / darktable-ai model packaging."
        )
        self._auto_ai_nind = QRadioButton("NIND UNet")
        self._auto_ai_nind.setToolTip(
            "NIND UNet (GPL-3.0) — fast, stronger neural denoise trained on NIND real camera noise;\n"
            "credit: Benoit Brummer (UCLouvain)."
        )
        self._auto_ai_group.addButton(self._auto_ai_nafnet, 0)
        self._auto_ai_group.addButton(self._auto_ai_nind, 1)
        self._auto_ai_nafnet.setChecked(True)
        self._auto_ai_nafnet.toggled.connect(self._emit_ai_changed)
        self._auto_ai_nind.toggled.connect(self._emit_ai_changed)
        al.addWidget(self._auto_ai_nafnet)
        al.addWidget(self._auto_ai_nind)
        al.addStretch(1)
        sec.add_row(ai_model_row)

        self._auto_straighten_chk = TickCheckBox("Auto-straighten tilted cards / horizons")
        self._auto_straighten_chk.setChecked(False)
        sec.add_row(self._auto_straighten_chk)

        self._auto_crop_card_chk = TickCheckBox("Auto-crop & deskew detected card")
        self._auto_crop_card_chk.setChecked(False)
        self._auto_crop_card_chk.setToolTip(
            "When a rectangular trading card or document is detected, correct keystone skew and crop tightly to its frame"
        )
        sec.add_row(self._auto_crop_card_chk)

        btn_row = QWidget()
        bl = QHBoxLayout(btn_row)
        bl.setContentsMargins(2, 4, 2, 3)
        bl.setSpacing(5)
        self._auto_analyze_btn = QPushButton("Analyze")
        self._auto_analyze_btn.setToolTip("Inspect the current photo and preview proposed edits without applying")
        self._auto_analyze_btn.clicked.connect(self._emit_auto_analyze)
        self._auto_apply_btn = QPushButton("Auto-Edit")
        self._auto_apply_btn.setObjectName("primaryCta")
        self._auto_apply_btn.setIcon(make_icon("sec_auto", 14, "#ffffff"))
        self._auto_apply_btn.setToolTip(
            "Inspect the image and apply smart non-destructive edits (undoable with Ctrl+Z)"
        )
        self._auto_apply_btn.clicked.connect(self._emit_auto_apply)
        bl.addWidget(self._auto_analyze_btn)
        bl.addWidget(self._auto_apply_btn, 1)
        sec.add_row(btn_row)

        batch_row = QWidget()
        bbl = QHBoxLayout(batch_row)
        bbl.setContentsMargins(2, 0, 2, 4)
        bbl.setSpacing(5)
        self._auto_batch_btn = QPushButton("Batch Auto-Edit Selected…")
        self._auto_batch_btn.setToolTip(
            "Analyze and auto-edit every selected photo in the background, saving non-destructive XMP sidecars"
        )
        self._auto_batch_btn.clicked.connect(self._emit_auto_batch)
        bbl.addWidget(self._auto_batch_btn)
        sec.add_row(batch_row)

        self._auto_undo_btn = QPushButton("Undo Auto-Edit")
        self._auto_undo_btn.setEnabled(False)
        self._auto_undo_btn.setToolTip(
            "Restore the adjustments from before the last Auto-Edit and remove the XMP\n"
            "sidecar created by Auto-Edit. Enabled while the image still matches the\n"
            "applied Auto-Edit result."
        )
        self._auto_undo_btn.clicked.connect(self.autoEditUndoRequested.emit)
        sec.add_row(self._auto_undo_btn)

        self._auto_summary_lbl = QLabel(_INITIAL_SUMMARY)
        self._auto_summary_lbl.setObjectName("autoSummaryBox")
        self._auto_summary_lbl.setWordWrap(True)
        self._auto_summary_lbl.setTextFormat(Qt.TextFormat.RichText)
        sec.add_row(self._auto_summary_lbl)
        return sec

    def auto_crop_card_enabled(self) -> bool:
        return bool(getattr(self, "_auto_crop_card_chk", None) and self._auto_crop_card_chk.isChecked())

    # ---- AI denoise selection (Auto-Edit) ----
    def ai_denoise_enabled(self) -> bool:
        return bool(getattr(self, "_auto_ai_chk", None) and self._auto_ai_chk.isChecked())

    def ai_model(self) -> str:
        if getattr(self, "_auto_ai_nind", None) is not None and self._auto_ai_nind.isChecked():
            return "nind"
        return "nafnet"

    def set_ai_denoise(self, enabled: bool, model: str = "nafnet") -> None:
        model = str(model or "nafnet").strip().lower()
        if model not in ("nafnet", "nind"):
            model = "nafnet"
        chk = getattr(self, "_auto_ai_chk", None)
        if chk is not None:
            chk.blockSignals(True)
            chk.setChecked(bool(enabled))
            chk.blockSignals(False)
        r_nf = getattr(self, "_auto_ai_nafnet", None)
        r_ni = getattr(self, "_auto_ai_nind", None)
        if r_nf is not None and r_ni is not None:
            for r in (r_nf, r_ni):
                r.blockSignals(True)
            r_nf.setChecked(model == "nafnet")
            r_ni.setChecked(model == "nind")
            for r in (r_nf, r_ni):
                r.blockSignals(False)

    def _emit_ai_changed(self, *_args):
        self.aiDenoiseChanged.emit(self.ai_denoise_enabled(), self.ai_model())

    def _emit_auto_analyze(self):
        mode = str(self._auto_mode_combo.currentData() or "auto")
        self.autoEditAnalyzeRequested.emit(
            mode, float(self._auto_strength.value()), bool(self._auto_straighten_chk.isChecked())
        )

    def _emit_auto_apply(self):
        mode = str(self._auto_mode_combo.currentData() or "auto")
        self.autoEditApplyRequested.emit(
            mode, float(self._auto_strength.value()), bool(self._auto_straighten_chk.isChecked())
        )

    def _emit_auto_batch(self):
        mode = str(self._auto_mode_combo.currentData() or "auto")
        self.autoEditBatchRequested.emit(
            mode,
            float(self._auto_strength.value()),
            bool(self._auto_straighten_chk.isChecked()),
            self.auto_crop_card_enabled(),
        )

    def set_auto_undo_enabled(self, enabled: bool) -> None:
        btn = getattr(self, "_auto_undo_btn", None)
        if btn is not None:
            btn.setEnabled(bool(enabled))

    def set_auto_edit_undone_message(self, removed_sidecar: bool = False,
                                     restored_previous: bool = False) -> None:
        lbl = getattr(self, "_auto_summary_lbl", None)
        if lbl is None:
            return
        if removed_sidecar:
            msg = ("<b>Auto-Edit undone.</b><br>Original adjustments restored and the "
                   "XMP sidecar created by Auto-Edit was removed.")
        elif restored_previous:
            msg = ("<b>Auto-Edit undone.</b><br>Adjustments from before Auto-Edit were "
                   "restored and the previous XMP sidecar state was put back.")
        else:
            msg = ("<b>Auto-Edit undone.</b><br>Adjustments from before Auto-Edit were restored.")
        lbl.setText(msg)

    def set_auto_edit_proposal(self, proposal: AE.AutoEditProposal, applied: bool = False):
        a = proposal.analysis
        from .theme import current_theme
        t = current_theme()
        ac = t["accent"]
        scene_lbl = AE.MODE_LABELS.get(proposal.used_mode, proposal.used_mode)
        det_lbl = AE.MODE_LABELS.get(proposal.detected_scene, proposal.detected_scene)
        hdr = f"<b style='color:{ac};'>{scene_lbl}</b>"
        if proposal.used_mode != proposal.detected_scene:
            hdr += f" <span style='opacity:0.8;'>(detected: {det_lbl})</span>"
        status_tag = "Applied" if applied else "Proposed"
        meta_line = (
            f"Focus: <b>{a.focus_label}</b> ({int(round(a.sharpness_score))}) · "
            f"Noise: <b>{a.noise_label}</b>"
            + (f" (ISO {a.iso})" if a.iso else "")
        )
        _nr = (proposal.adjustments or {}).get("noise_reduction") or {}
        _ai_mid = str(_nr.get("ai_model", "") or "")
        if _ai_mid in ("nafnet", "nind"):
            try:
                _ai_blend = float(_nr.get("ai_blend", 50.0))
            except (TypeError, ValueError):
                _ai_blend = 50.0
            _ai_lbl = "NAFNet width-32" if _ai_mid == "nafnet" else "NIND UNet"
            meta_line += f" · AI Denoise: <b>{_ai_lbl}</b> ({int(round(_ai_blend))}%)"
        f_html = "<br>".join(f"• {x}" for x in proposal.findings[:4])
        c_html = "<br>".join(f"→ {x}" for x in proposal.changes_summary[:7])
        html = (
            f"{hdr}<br>{meta_line}"
            f"<br><br><b>Inspection:</b><br>{f_html}"
            f"<br><br><b>{status_tag} Edits ({int(round(proposal.strength))}%):</b><br>{c_html}"
        )
        self._auto_summary_lbl.setText(html)
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, self, self._scroll_auto_summary)

    def _scroll_auto_summary(self):
        if hasattr(self, "_auto_summary_lbl"):
            self.ensureWidgetVisible(self._auto_summary_lbl, 0, 16)

    def clear_auto_edit_proposal(self):
        if hasattr(self, "_auto_summary_lbl"):
            self._auto_summary_lbl.setText(_INITIAL_SUMMARY)

    def refresh_theme(self):
        if hasattr(self, "_auto_apply_btn"):
            self._auto_apply_btn.setIcon(make_icon("sec_auto", 14, "#ffffff"))
        if hasattr(self, "_auto_strength"):
            self._auto_strength.slider.update()
        if hasattr(self, "_section"):
            self._section.refresh_theme()
        self.update()
