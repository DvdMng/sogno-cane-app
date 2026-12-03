"""STAMPA 3D: printable plates whose relief is drawn by EEG waves.

On the left, the model in four steps, top to bottom: where the waves come
from (simulated EEG, a recording or session of the archive, an EEG file),
how they cross the plate, how high the relief is, the plate's shape. On
the right, the model as it will be printed, on the chosen printer's bed,
the checks (size, volume, thinnest point, closed solid, fits the bed) and
the export (STL, 3MF, OBJ).

Every change rebuilds the preview a moment later, in the background, at a
coarser resolution; the export rebuilds the model at the chosen one and
writes it only if it passes the checks. The parameters are kept at the
next start and can be saved to a file, or read back from a .json or from
a .3mf written here.
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import zipfile

from PySide6.QtCore import QObject, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from sogno_cane.io.loaders import SUPPORTED_EXTENSIONS
from sogno_cane.print3d import sources
from sogno_cane.print3d.export import FORMATS, write_model
from sogno_cane.print3d.relief import BANDS, ReliefParams, compute_field
from sogno_cane.print3d.solid import (
    build_mesh,
    estimate_triangles,
    report,
)
from sogno_cane.ui.model_view import NAVIGATION_HINT, VIEWS, make_model_view
from sogno_cane.ui.style_controls import SliderRow, number
from sogno_cane.ui.theme import (
    ACCENT_CYAN,
    ACCENT_PINK,
    NEON_LIME,
    TEXT_DIM,
)
from sogno_cane.ui.wrap_row import WrapRow

# Printers' beds (mm), as the checks and the preview use them.
BEDS = (
    ("nessuno (senza controllo)", None),
    ("180 × 180 mm — Prusa MINI, Bambu Lab A1 mini", (180.0, 180.0)),
    ("220 × 220 mm — Creality Ender-3", (220.0, 220.0)),
    ("250 × 210 mm — Prusa MK4", (250.0, 210.0)),
    ("256 × 256 mm — Bambu Lab X1, P1, A1", (256.0, 256.0)),
    ("300 × 300 mm — Creality K1 Max, CR-10", (300.0, 300.0)),
    ("350 × 350 mm — Voron 2.4 350", (350.0, 350.0)),
)
DEFAULT_BED = 0

FORMAT_NOTES = {
    "stl": "Letto da tutti gli slicer. Le misure sono in millimetri.",
    "3mf": "Formato consigliato per PrusaSlicer, Bambu Studio, OrcaSlicer "
           "e Cura: contiene l'unità di misura e i parametri del modello, "
           "che si possono ricaricare qui.",
    "obj": "Per programmi di modellazione (Blender, Rhino). I parametri "
           "sono scritti in testa al file.",
}

_PREVIEW_TRIANGLES = 70000       # the preview stays around this size
_DEBOUNCE_MS = 140


def mm(v: float, digits: int = 1) -> str:
    return number(v, digits) + " mm"


def _thousands(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def _megabytes(n: float) -> str:
    return number(n / 1e6, 1) + " MB"


def estimate_bytes(fmt: str, triangles: int) -> int:
    """Rough file size: exact for STL, typical for the others."""
    vertices = triangles // 2 + 2
    if fmt == "stl":
        return 84 + 50 * triangles
    if fmt == "obj":
        return 34 * vertices + 22 * triangles
    return int((60 * vertices + 50 * triangles) * 0.28)


# name, caption, units per unit of value, how the value reads, tip
_WAVE_ROWS = (
    ("field_s", "campo", 10, lambda v: number(v, 1) + " s",
     "Quanti secondi di EEG attraversano il modello nel senso della\n"
     "lunghezza. Più secondi: onde più fitte e sottili. Meno secondi:\n"
     "onde larghe e distese."),
    ("direction_deg", "direzione", 1, lambda v: f"{v:.0f}°",
     "La direzione media delle onde: 90° lungo la lunghezza della lastra,\n"
     "0° lungo la larghezza."),
    ("cross_deg", "incrocio", 1, lambda v: f"{v:.0f}°",
     "L'angolo fra le due famiglie di onde. A 0° vanno nella stessa\n"
     "direzione e formano creste parallele; a 90° si incrociano ad\n"
     "angolo retto."),
    ("fan_deg", "ventaglio", 1, lambda v: f"{v:.0f}°",
     "Quanto i canali di una famiglia si aprono a ventaglio attorno alla\n"
     "sua direzione. Più apertura: creste più spezzate e nodi più fitti."),
    ("balance", "equilibrio", 100, None,
     "Il peso delle due famiglie di onde. Al centro pesano uguale; a un\n"
     "estremo l'altra famiglia scompare."),
    ("warp_mm", "irregolarità", 10,
     lambda v: "onde rette" if v <= 0 else mm(v),
     "Quanto le onde si piegano lungo la lastra. A zero sono rette."),
)
_RELIEF_ROWS = (
    ("mean_mm", "quota media", 10, mm,
     "L'altezza del rilievo a metà fra cime e valli, misurata dal piano\n"
     "di appoggio."),
    ("peaks_mm", "cime", 10, lambda v: "+ " + mm(v),
     "Quanto salgono le cime più alte sopra la quota media."),
    ("valleys_mm", "valli", 10, lambda v: "− " + mm(v),
     "Quanto scendono le valli più profonde sotto la quota media."),
    ("character", "profilo creste", 100, None,
     "Verso «piene» le creste diventano larghe e arrotondate; verso\n"
     "«aguzze» il rilievo si abbassa e restano in evidenza le creste più\n"
     "alte, strette."),
    ("smooth_mm", "levigatura", 10,
     lambda v: "nessuna" if v <= 0 else mm(v),
     "Ammorbidisce la superficie: i dettagli più piccoli di questa misura\n"
     "si attenuano."),
)
_SHAPE_ROWS = (
    ("width_mm", "larghezza", 1, lambda v: mm(v, 0),
     "La misura del modello lungo X."),
    ("length_mm", "lunghezza", 1, lambda v: mm(v, 0),
     "La misura del modello lungo Y."),
    ("squareness", "contorno", 10, None,
     "Da ellisse (o cerchio, a lati uguali) a rettangolo con gli angoli\n"
     "arrotondati."),
    ("rim_mm", "spessore al bordo", 10, mm,
     "Lo spessore della lastra lungo il contorno."),
    ("fade_mm", "raccordo al bordo", 1,
     lambda v: "nessuno" if v <= 0 else mm(v, 0),
     "La fascia lungo il contorno in cui il rilievo scende allo spessore\n"
     "del bordo. A zero il rilievo arriva fino al contorno."),
    ("min_mm", "spessore minimo", 10, mm,
     "Nessun punto è più sottile di così: le valli più profonde si\n"
     "appiattiscono dolcemente su questo valore."),
)


def _character_text(v: float) -> str:
    if abs(v) < 0.05:
        return "naturali"
    word = "aguzze" if v > 0 else "piene"
    return f"{word} {abs(v) * 100:.0f} %"


def _contour_text(v: float) -> str:
    share = (v - 2.0) / 8.0
    if share < 0.02:
        return "ellisse"
    if share > 0.98:
        return "rettangolo"
    return f"{share * 100:.0f} % verso il rettangolo"


class _Job:
    def __init__(self, serial: int, params: ReliefParams, bed,
                 resolution: float | None, export: tuple | None) -> None:
        self.serial = serial
        self.params = params
        self.bed = bed
        self.resolution = resolution
        self.export = export          # (path, fmt) or None
        self.mesh = None
        self.report = None
        self.error = ""
        self.size = 0
        self.seconds = 0.0
        self.source_label = ""
        self.source_seconds = 0.0


class PrintPanel(QWidget):
    """The STAMPA 3D tab."""

    _done = Signal(object)            # a finished _Job, from its thread
    status = Signal(str)

    # Tests: compute on the calling thread (no waiting for a worker).
    synchronous_default = False

    def __init__(self, archive, settings=None,
                 parent: QWidget | None = None,
                 synchronous: bool | None = None) -> None:
        super().__init__(parent)
        self._archive = archive
        self._settings = settings
        self.synchronous = (self.synchronous_default if synchronous is None
                            else bool(synchronous))
        self._serial = 0
        self._busy_export = False
        self._waves_cache: dict = {}
        self._waves_lock = threading.Lock()
        self._choices: list[sources.ArchiveChoice] = []
        self._file_path = ""
        self._mesh = None
        self._report = None
        self._last_export = ""
        self._params = ReliefParams()
        self._bed_index = DEFAULT_BED
        self._format = "stl"
        self._export_dir = ""
        self._source_seconds = sources.SIM_SECONDS
        self._source_label = ""
        self._loading = False
        self._done.connect(self._on_done)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_DEBOUNCE_MS)
        self._timer.timeout.connect(self.regenerate)

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(14)
        root.addWidget(self._build_controls())
        root.addWidget(self._build_preview(), 1)

        self._restore()
        self._sync_all()
        self._fit_pages(self._pages.currentIndex())
        self.regenerate()

    # ------------------------------------------------------------------ #
    # Left: the parameters                                               #
    # ------------------------------------------------------------------ #
    def _build_controls(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumWidth(470)
        scroll.setMaximumWidth(540)
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 10, 0)
        col.setSpacing(6)

        title = QLabel("STAMPA 3D")
        title.setObjectName("SubHeader")
        col.addWidget(title)
        intro = QLabel(
            "Lastre in rilievo disegnate dalle onde dell'EEG, pronte per la "
            "stampa: base piana, nessun supporto, solido chiuso. Ogni canale "
            "attraversa la lastra come un'onda; due famiglie di onde, con "
            "direzioni diverse, si incrociano e formano il rilievo.")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {TEXT_DIM};")
        col.addWidget(intro)

        col.addWidget(self._build_source())
        self.rows: dict[str, SliderRow] = {}
        waves = self._group("2 · ONDE")
        band = QComboBox()
        for key, (caption, _lo, _hi) in BANDS.items():
            band.addItem(caption, key)
        band.setToolTip(
            "La banda di frequenze dell'EEG che disegna le onde. Le bande\n"
            "lente danno onde larghe, le veloci onde fitte.")
        band.currentIndexChanged.connect(
            lambda _i: self._set("band", band.currentData()))
        self._band = band
        waves.layout().addRow("banda", band)
        self._add_rows(waves.layout(), _WAVE_ROWS)
        col.addWidget(waves)
        relief = self._group("3 · RILIEVO")
        self._add_rows(relief.layout(), _RELIEF_ROWS)
        col.addWidget(relief)
        shape = self._group("4 · FORMA")
        self._add_rows(shape.layout(), _SHAPE_ROWS)
        col.addWidget(shape)

        tools_box = QWidget()
        tools = WrapRow(tools_box)
        reset = QPushButton("VALORI INIZIALI")
        reset.setToolTip("Onde, rilievo e forma come all'inizio; la sorgente "
                         "resta quella scelta.")
        reset.clicked.connect(self.reset_params)
        load = QPushButton("CARICA PARAMETRI…")
        load.setToolTip("Riprende i parametri da un file .json salvato qui o "
                        "da un modello .3mf esportato da SOGNO_CANE.")
        load.clicked.connect(self._ask_load_params)
        save = QPushButton("SALVA PARAMETRI…")
        save.setToolTip("Salva tutti i parametri in un file .json, per "
                        "ritrovare o rifare questo modello.")
        save.clicked.connect(self._ask_save_params)
        for b in (reset, load, save):
            tools.addWidget(b)
        col.addWidget(tools_box)
        col.addStretch(1)
        scroll.setWidget(body)
        return scroll

    def _group(self, title: str) -> QGroupBox:
        box = QGroupBox(title)
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)
        return box

    def _add_rows(self, form: QFormLayout, specs) -> None:
        texts = {"balance": self._balance_text,
                 "character": _character_text,
                 "squareness": _contour_text}
        for name, caption, units, show, tip in specs:
            lo, hi = ReliefParams.RANGES[name]
            row = SliderRow(lo, hi, units, show or texts[name], tip, self)
            row.moved.connect(lambda v, n=name: self._set(n, v))
            form.addRow(caption, row.field)
            self.rows[name] = row

    def _build_source(self) -> QWidget:
        box = self._group("1 · SORGENTE DELLE ONDE")
        form: QFormLayout = box.layout()

        modes = QWidget()
        row = QHBoxLayout(modes)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self._mode_group = QButtonGroup(self)
        self._mode_buttons: dict[str, QPushButton] = {}
        for key, text, tip in (
                ("sim", "EEG SIMULATO",
                 "Onde di un EEG simulato: ogni variante è diversa e si "
                 "ritrova sempre uguale."),
                ("archive", "ARCHIVIO",
                 "Le registrazioni fatte con SOGNO_CANE (scheda ARCHIVIO)."),
                ("file", "FILE",
                 "Un file EEG esterno: EDF/BDF, CSV/TXT, NPZ/NPY, file del\n"
                 "Recorder g.tec. Viene letto dove si trova.")):
            b = QPushButton(text)
            b.setObjectName("ModeButton")
            b.setCheckable(True)
            b.setToolTip(tip)
            self._mode_group.addButton(b)
            self._mode_buttons[key] = b
            row.addWidget(b)
            b.clicked.connect(lambda _c=False, k=key: self._choose_mode(k))
        row.addStretch(1)
        form.addRow(modes)

        self._pages = QStackedWidget()
        # Simulated.
        sim = QWidget()
        sf = QFormLayout(sim)
        sf.setContentsMargins(0, 0, 0, 0)
        self._sim_combo = QComboBox()
        for key, caption, _tip in sources.SIM_CHOICES:
            self._sim_combo.addItem(caption, key)
        for i, (_k, _c, tip) in enumerate(sources.SIM_CHOICES):
            self._sim_combo.setItemData(i, tip, Qt.ItemDataRole.ToolTipRole)
        self._sim_combo.currentIndexChanged.connect(
            lambda _i: self._set_source(self._sim_combo.currentData()))
        sf.addRow("onde di", self._sim_combo)
        vr = QWidget()
        vrow = QHBoxLayout(vr)
        vrow.setContentsMargins(0, 0, 0, 0)
        self._variant = QSpinBox()
        self._variant.setRange(*ReliefParams.RANGES["variant"])
        self._variant.setToolTip("Il numero della variante: lo stesso numero "
                                 "dà sempre lo stesso EEG.")
        self._variant.valueChanged.connect(
            lambda v: self._set("variant", int(v)))
        new = QPushButton("NUOVA VARIANTE")
        new.setToolTip("Un altro EEG simulato, scelto a caso.")
        new.clicked.connect(self.new_variant)
        vrow.addWidget(self._variant)
        vrow.addWidget(new)
        vrow.addStretch(1)
        sf.addRow("variante", vr)
        self._pages.addWidget(sim)

        # Archive.
        arch = QWidget()
        av = QVBoxLayout(arch)
        av.setContentsMargins(0, 0, 0, 0)
        av.setSpacing(4)
        self._list = QListWidget()
        self._list.setMinimumHeight(150)
        self._list.setWordWrap(True)
        self._list.itemSelectionChanged.connect(self._on_archive_pick)
        av.addWidget(self._list)
        self._empty = QLabel(
            "L'archivio non contiene registrazioni. Si registra dalla scheda "
            "STUDIO (● REGISTRA o ● REGISTRA UOMO+CANE); un file EEG esterno "
            "si apre con FILE.")
        self._empty.setWordWrap(True)
        self._empty.setStyleSheet(f"color: {TEXT_DIM};")
        av.addWidget(self._empty)
        arow = QHBoxLayout()
        note = QLabel("Le sessioni uomo + cane incrociano le onde dei due; "
                      "una registrazione singola incrocia i suoi elettrodi "
                      "frontali con i posteriori.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {TEXT_DIM};")
        refresh = QPushButton("AGGIORNA")
        refresh.setToolTip("Rilegge l'archivio.")
        refresh.clicked.connect(self.refresh_archive)
        arow.addWidget(note, 1)
        arow.addWidget(refresh, 0, Qt.AlignmentFlag.AlignTop)
        av.addLayout(arow)
        self._pages.addWidget(arch)

        # File.
        fil = QWidget()
        fv = QVBoxLayout(fil)
        fv.setContentsMargins(0, 0, 0, 0)
        frow = QHBoxLayout()
        pick = QPushButton("SCEGLI FILE EEG…")
        pick.clicked.connect(self._ask_file)
        frow.addWidget(pick)
        frow.addStretch(1)
        fv.addLayout(frow)
        self._file_label = QLabel()
        self._file_label.setWordWrap(True)
        fv.addWidget(self._file_label)
        self._pages.addWidget(fil)
        self._pages.currentChanged.connect(self._fit_pages)
        form.addRow(self._pages)

        lo, hi = ReliefParams.RANGES["start_s"]
        self._start = SliderRow(lo, hi, 10, self._start_text,
                                "Da quale punto del segnale si prendono le "
                                "onde.", self)
        self._start.moved.connect(lambda v: self._set("start_s", v))
        form.addRow("inizio", self._start.field)
        self._source_info = QLabel()
        self._source_info.setWordWrap(True)
        self._source_info.setStyleSheet(f"color: {TEXT_DIM};")
        form.addRow(self._source_info)
        return box

    # ------------------------------------------------------------------ #
    # Right: preview, checks, export                                     #
    # ------------------------------------------------------------------ #
    def _build_preview(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        top_box = QWidget()
        top = WrapRow(top_box)
        self._view_group = QButtonGroup(self)
        self._view_buttons: dict[str, QPushButton] = {}
        for name in VIEWS:
            b = QPushButton(name.upper())
            b.setObjectName("ModeButton")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, n=name: self._set_view(n))
            self._view_group.addButton(b)
            self._view_buttons[name] = b
            top.addWidget(b)
        self._view_buttons["tre quarti"].setChecked(True)
        self._busy = QLabel("")
        self._busy.setStyleSheet(f"color: {ACCENT_CYAN};")
        top.addWidget(self._busy)
        v.addWidget(top_box)

        self.view = make_model_view()
        v.addWidget(self.view, 1)
        hint = QLabel(NAVIGATION_HINT)
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {TEXT_DIM};")
        v.addWidget(hint)

        checks = QGroupBox("VERIFICA PER LA STAMPA")
        cv = QVBoxLayout(checks)
        self._report_label = QLabel()
        self._report_label.setWordWrap(True)
        self._report_label.setTextFormat(Qt.TextFormat.RichText)
        cv.addWidget(self._report_label)
        v.addWidget(checks)

        export = QGroupBox("ESPORTAZIONE")
        ef = QFormLayout(export)
        ef.setHorizontalSpacing(12)
        self._bed = QComboBox()
        for caption, _size in BEDS:
            self._bed.addItem(caption)
        self._bed.setToolTip("Il piano della stampante: l'anteprima lo "
                             "disegna e la verifica dice se il modello ci "
                             "entra.")
        self._bed.currentIndexChanged.connect(self._on_bed)
        ef.addRow("piano di stampa", self._bed)
        lo, hi = ReliefParams.RANGES["resolution_mm"]
        self._res = SliderRow(
            lo, hi, 10, self._resolution_text,
            "La distanza fra i punti della superficie nel file esportato.\n"
            "Più fine: più dettaglio e file più pesanti. Per un ugello da\n"
            "0,4 mm bastano 0,6–1 mm.", self)
        self._res.slider.setMinimumWidth(140)
        self._res.moved.connect(self._on_resolution)
        self.rows["resolution_mm"] = self._res
        ef.addRow("risoluzione", self._res.field)
        fmts = QWidget()
        frow = QHBoxLayout(fmts)
        frow.setContentsMargins(0, 0, 0, 0)
        frow.setSpacing(4)
        self._fmt_group = QButtonGroup(self)
        self._fmt_buttons: dict[str, QPushButton] = {}
        for key, (caption, _ext) in FORMATS.items():
            b = QPushButton(caption.upper())
            b.setObjectName("ModeButton")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, k=key: self._set_format(k))
            self._fmt_group.addButton(b)
            self._fmt_buttons[key] = b
            frow.addWidget(b)
        frow.addStretch(1)
        ef.addRow("formato", fmts)
        self._fmt_note = QLabel()
        self._fmt_note.setWordWrap(True)
        self._fmt_note.setStyleSheet(f"color: {TEXT_DIM};")
        ef.addRow(self._fmt_note)
        act_box = QWidget()
        act = WrapRow(act_box)
        self._export_btn = QPushButton("ESPORTA MODELLO…")
        self._export_btn.setObjectName("PrimaryButton")
        self._export_btn.clicked.connect(self._ask_export)
        act.addWidget(self._export_btn)
        self._open_dir = QPushButton("APRI CARTELLA")
        self._open_dir.setToolTip("Apre la cartella dell'ultimo modello "
                                  "esportato.")
        self._open_dir.clicked.connect(self._open_folder)
        self._open_dir.setVisible(False)
        act.addWidget(self._open_dir)
        ef.addRow(act_box)
        self._export_info = QLabel()
        self._export_info.setWordWrap(True)
        self._export_info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        ef.addRow(self._export_info)
        v.addWidget(export)
        return w

    # ------------------------------------------------------------------ #
    # Values                                                             #
    # ------------------------------------------------------------------ #
    @property
    def params(self) -> ReliefParams:
        return self._params

    def bed(self):
        return BEDS[self._bed_index][1]

    def _pair_source(self) -> bool:
        s = self._params.source
        return s == "sim:uomo+cane" or s.startswith("session:")

    def _balance_text(self, v: float) -> str:
        a, b = ("uomo", "cane") if self._pair_source() else \
            ("frontali", "posteriori")
        if abs(v) < 0.02:
            return f"{a} = {b}"
        wa, wb = min(1.0, 1.0 + v), min(1.0, 1.0 - v)
        return f"{a} {wa * 100:.0f} % · {b} {wb * 100:.0f} %"

    def _start_text(self, v: float) -> str:
        return number(v, 1) + " s"

    def _resolution_text(self, v: float) -> str:
        return mm(v)

    def _set(self, name: str, value) -> None:
        if self._loading:
            return
        setattr(self._params, name, value)
        self._params = self._params.clamped()
        if name in ("width_mm", "length_mm", "squareness"):
            self._res.show_value(self._params.resolution_mm)
        self._schedule()

    def _set_source(self, source: str) -> None:
        if self._loading or not source:
            return
        self._params.source = source
        self._sync_source()
        self._schedule()

    def _schedule(self) -> None:
        self._update_export_info()
        if self.synchronous:
            self.regenerate()
        else:
            self._timer.start()

    def reset_params(self) -> None:
        source, variant, start = (self._params.source, self._params.variant,
                                  self._params.start_s)
        res = self._params.resolution_mm
        self._params = ReliefParams(source=source, variant=variant,
                                    start_s=start, resolution_mm=res)
        self._sync_all()
        self._schedule()

    def new_variant(self) -> None:
        current = self._params.variant
        value = current
        while value == current:
            value = random.randint(1, 9999)
        self._variant.setValue(value)      # -> _set("variant")

    def set_params(self, params: ReliefParams) -> None:
        self._params = params.clamped()
        if self._params.source.startswith("file:"):
            self._file_path = self._params.source[5:]
        self._sync_all()
        self._schedule()

    # ------------------------------------------------------------------ #
    # Sources                                                            #
    # ------------------------------------------------------------------ #
    def _mode(self) -> str:
        s = self._params.source
        if s.startswith("sim:"):
            return "sim"
        if s.startswith("file:"):
            return "file"
        return "archive"

    def _choose_mode(self, mode: str) -> None:
        """A source button: the page, and the last choice of that kind."""
        if mode == self._mode() and not self._loading:
            self._pages.setCurrentIndex(("sim", "archive", "file")
                                        .index(mode))
            return
        if mode == "sim":
            self._set_source(self._sim_combo.currentData()
                             or "sim:uomo+cane")
        elif mode == "archive":
            self.refresh_archive()
            if self._choices:
                self._set_source(self._choices[0].key)
            else:
                self._pages.setCurrentIndex(1)
                self._mode_buttons["archive"].setChecked(True)
        else:
            if self._file_path and os.path.exists(self._file_path):
                self._set_source("file:" + self._file_path)
            else:
                self._pages.setCurrentIndex(2)
                self._mode_buttons["file"].setChecked(True)
                self._file_label.setText(
                    "Nessun file scelto. Formati: "
                    + ", ".join(e.lstrip(".").upper()
                                for e in SUPPORTED_EXTENSIONS) + ".")

    def refresh_archive(self) -> None:
        self._choices = sources.archive_choices(self._archive)
        self._list.blockSignals(True)
        self._list.clear()
        for c in self._choices:
            item = QListWidgetItem(f"{c.title}\n{c.detail}")
            item.setData(Qt.ItemDataRole.UserRole, c.key)
            item.setToolTip(c.detail)
            self._list.addItem(item)
        self._list.blockSignals(False)
        self._list.setVisible(bool(self._choices))
        self._empty.setVisible(not self._choices)
        self._select_archive_item()

    def _select_archive_item(self) -> None:
        self._list.blockSignals(True)
        self._list.clearSelection()
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == self._params.source:
                item.setSelected(True)
                self._list.scrollToItem(item)
        self._list.blockSignals(False)

    def _on_archive_pick(self) -> None:
        items = self._list.selectedItems()
        if items:
            self._set_source(items[0].data(Qt.ItemDataRole.UserRole))

    def show_recording(self, rec_id: str) -> None:
        """From the archive tab: this recording (its session, if it has a
        complete one)."""
        self.refresh_archive()
        key = f"rec:{rec_id}"
        try:
            meta = next(m for m in self._archive.list() if m.rec_id == rec_id)
            session_key = f"session:{meta.session}"
            if meta.session and any(c.key == session_key
                                    for c in self._choices):
                key = session_key
        except StopIteration:
            pass
        self._set_source(key)

    def _ask_file(self) -> None:
        start = os.path.dirname(self._file_path) if self._file_path else ""
        if not start and self._settings is not None:
            start = self._settings.get("last_file_dir", default="") or ""
        patterns = " ".join("*" + e for e in SUPPORTED_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self, "Scegli un file EEG", start,
            f"File EEG ({patterns});;Tutti i file (*)")
        if path:
            self.open_file(path)

    def open_file(self, path: str) -> None:
        self._file_path = path
        self._waves_cache.pop("file:" + path, None)
        self._set_source("file:" + path)

    def _waves(self, source: str, variant: int):
        """The waves of a source (cached; simulated ones per variant)."""
        key = source if not source.startswith("sim:") \
            else f"{source}#{variant}"
        if key in self._waves_cache:
            return self._waves_cache[key]
        if source.startswith("sim:"):
            waves = sources.sim_waves(source, variant)
        elif source.startswith("file:"):
            waves = sources.file_waves(source[5:])
        else:
            waves = sources.archive_waves(self._archive, source)
        if len(self._waves_cache) > 6:
            self._waves_cache.clear()
        self._waves_cache[key] = waves
        return waves

    # ------------------------------------------------------------------ #
    # Showing the values                                                 #
    # ------------------------------------------------------------------ #
    def _sync_all(self) -> None:
        self._loading = True
        try:
            p = self._params
            for name, row in self.rows.items():
                row.set_value(getattr(p, name))
            self._band.setCurrentIndex(max(0, self._band.findData(p.band)))
            self._variant.setValue(p.variant)
            self._bed.setCurrentIndex(self._bed_index)
            for key, b in self._fmt_buttons.items():
                b.setChecked(key == self._format)
            self._fmt_note.setText(FORMAT_NOTES[self._format])
        finally:
            self._loading = False
        self._sync_source()
        self._update_export_info()

    def _sync_source(self) -> None:
        self._loading = True
        try:
            mode = self._mode()
            self._mode_buttons[mode].setChecked(True)
            self._pages.setCurrentIndex(("sim", "archive", "file")
                                        .index(mode))
            src = self._params.source
            if mode == "sim":
                self._sim_combo.setCurrentIndex(
                    max(0, self._sim_combo.findData(src)))
            elif mode == "archive":
                if not self._choices:
                    self._choices = sources.archive_choices(self._archive)
                    self.refresh_archive()
                self._select_archive_item()
            else:
                self._file_label.setText(os.path.basename(src[5:]))
            self.rows["balance"].show_value(self._params.balance)
            self._start.set_value(self._params.start_s)
        finally:
            self._loading = False

    def _fit_pages(self, index: int) -> None:
        """The source pages take the height of the one shown, not of the
        tallest."""
        from PySide6.QtWidgets import QSizePolicy
        for i in range(self._pages.count()):
            policy = (QSizePolicy.Policy.Preferred if i == index
                      else QSizePolicy.Policy.Ignored)
            self._pages.widget(i).setSizePolicy(
                QSizePolicy.Policy.Preferred, policy)
        self._pages.adjustSize()

    def _show_source_info(self, label: str, seconds: float) -> None:
        self._source_label, self._source_seconds = label, seconds
        field = self._params.field_s
        top = max(0.0, seconds - field)
        self._start.slider.blockSignals(True)
        self._start.slider.setRange(0, max(1, int(top * 10)))
        self._start.slider.blockSignals(False)
        self._start.set_value(min(self._params.start_s, top))
        text = f"{label} · {number(seconds, 0)} s di segnale"
        if seconds < field:
            text += (f" — più corto del campo ({number(field, 1)} s): il "
                     "segnale si ripete")
        self._source_info.setText(text)
        if self._mode() == "file":
            self._file_label.setText(label)

    # ------------------------------------------------------------------ #
    # Building                                                           #
    # ------------------------------------------------------------------ #
    def preview_resolution(self) -> float:
        """Coarse enough for a quick rebuild, never finer than the
        export."""
        p = self._params
        res = max(p.resolution_mm, 0.6)
        while estimate_triangles(p, res) > _PREVIEW_TRIANGLES and res < 5.0:
            res *= 1.15
        return res

    def regenerate(self) -> None:
        self._timer.stop()
        self._serial += 1
        job = _Job(self._serial, ReliefParams(**self._params.to_dict()),
                   self.bed(), self.preview_resolution(), None)
        self._busy.setText("calcolo dell'anteprima…")
        self._run(job)

    def _run(self, job: _Job) -> None:
        if self.synchronous:
            self._compute(job)
            self._on_done(job)
            return
        threading.Thread(target=self._work, args=(job,), daemon=True,
                         name="print3d").start()

    def _work(self, job: _Job) -> None:
        self._compute(job)
        self._done.emit(job)

    def _compute(self, job: _Job) -> None:
        t0 = time.perf_counter()
        try:
            p = job.params
            waves = self._waves(p.source, p.variant)
            job.source_label = waves.label
            job.source_seconds = waves.seconds
            fld = compute_field(p, waves)
            job.mesh = build_mesh(p, waves, resolution_mm=job.resolution,
                                  field_=fld)
            job.report = report(job.mesh, job.bed)
            if job.export is not None:
                if not job.report.watertight:
                    job.error = ("il modello non ha superato la verifica del "
                                 "solido chiuso: il file non è stato scritto")
                else:
                    path, fmt = job.export
                    job.size = write_model(
                        job.mesh, path, fmt,
                        name=os.path.splitext(os.path.basename(path))[0],
                        params=p.to_dict())
        except Exception as exc:  # noqa: BLE001 - shown to the user
            job.error = str(exc) or exc.__class__.__name__
        job.seconds = time.perf_counter() - t0

    def _on_done(self, job: _Job) -> None:
        if job.export is not None:
            self._finish_export(job)
            return
        if job.serial != self._serial:
            return                     # a newer change is on its way
        self._busy.setText("")
        if job.error:
            self._report_label.setText(
                f"<span style='color:{ACCENT_PINK}'>Impossibile costruire il "
                f"modello: {_esc(job.error)}</span>")
            self.view.set_mesh(None, self.bed())
            self._mesh, self._report = None, None
            return
        self._mesh, self._report = job.mesh, job.report
        self._show_source_info(job.source_label, job.source_seconds)
        self.view.set_mesh(job.mesh, self.bed())
        self._show_report()

    # ------------------------------------------------------------------ #
    # Checks                                                             #
    # ------------------------------------------------------------------ #
    def _show_report(self) -> None:
        r = self._report
        if r is None:
            return
        sx, sy, sz = r.size_mm
        lines = [
            f"Ingombro {number(sx, 0)} × {number(sy, 0)} × "
            f"{number(sz, 1)} mm · volume {number(r.volume_cm3, 0)} cm³, "
            f"circa {number(r.mass_pla_g, 0)} g di PLA a riempimento pieno.",
            f"Spessore minimo {mm(r.thinnest_mm)} · pendenza massima della "
            f"superficie {r.steepest_deg:.0f}° · base piana: nessun supporto.",
        ]
        if r.watertight:
            lines.append(f"<span style='color:{NEON_LIME}'>Solido chiuso e "
                         "manifold: lo slicer lo legge senza riparazioni."
                         "</span>")
        else:
            lines.append(f"<span style='color:{ACCENT_PINK}'>Il solido non "
                         "supera la verifica (bordi aperti o piegati): "
                         "l'esportazione è bloccata.</span>")
        bed = r.bed
        if bed is not None:
            size = f"{number(bed[0], 0)} × {number(bed[1], 0)} mm"
            if r.bed_fit == "dritto":
                lines.append(f"Entra nel piano {size}.")
            elif r.bed_fit == "ruotato":
                lines.append(f"Entra nel piano {size} ruotato di "
                             f"{r.bed_angle_deg:.0f}° nello slicer.")
            else:
                lines.append(
                    f"<span style='color:{ACCENT_PINK}'>Non entra nel piano "
                    f"{size} (5 mm di margine per lato): ridurre larghezza o "
                    "lunghezza, o scegliere un piano più grande.</span>")
        self._report_label.setText("<br>".join(lines))

    @property
    def report(self):
        return self._report

    @property
    def mesh(self):
        return self._mesh

    # ------------------------------------------------------------------ #
    # Export                                                             #
    # ------------------------------------------------------------------ #
    def _on_bed(self, index: int) -> None:
        if self._loading:
            return
        self._bed_index = max(0, index)
        if self._mesh is not None:
            self._report = report(self._mesh, self.bed())
            self.view.set_mesh(self._mesh, self.bed())
            self._show_report()

    def _on_resolution(self, value: float) -> None:
        self._params.resolution_mm = value
        self._params = self._params.clamped()
        self._update_export_info()

    def _set_format(self, fmt: str) -> None:
        self._format = fmt
        self._fmt_note.setText(FORMAT_NOTES[fmt])
        self._update_export_info()

    def _update_export_info(self) -> None:
        if self._busy_export:
            return
        tri = estimate_triangles(self._params)
        size = estimate_bytes(self._format, tri)
        prefix = "" if self._format == "stl" else "circa "
        text = (f"Il file avrà {_thousands(tri)} triangoli, "
                f"{prefix}{_megabytes(size)}.")
        if self._last_export:
            text = (f"Ultimo modello salvato: {_esc(self._last_export)}"
                    f"<br>{text}")
        self._export_info.setText(text)

    def default_name(self) -> str:
        p = self._params
        src = p.source
        if src.startswith("sim:"):
            base = f"sogno_cane_{src[4:].replace('+', '-')}_v{p.variant}"
        else:
            base = "sogno_cane_" + re.sub(
                r"[^A-Za-z0-9_-]+", "_", self._source_label or "modello")
        return f"{base[:60].strip('_')}_{p.width_mm:.0f}x{p.length_mm:.0f}"

    def _ask_export(self) -> None:
        start = self._export_dir or _downloads()
        ext = FORMATS[self._format][1]
        filters = ";;".join(f"{caption} (*{e})"
                            for caption, e in FORMATS.values())
        chosen = f"{FORMATS[self._format][0]} (*{ext})"
        path, selected = QFileDialog.getSaveFileName(
            self, "Esporta il modello 3D",
            os.path.join(start, self.default_name() + ext), filters, chosen)
        if path:
            self.export_to(path)

    def export_to(self, path: str, fmt: str | None = None) -> None:
        """Rebuild at the export resolution, check, write."""
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        if fmt is None:
            fmt = ext if ext in FORMATS else self._format
        if ext not in FORMATS:
            path += FORMATS[fmt][1]
        self._export_dir = os.path.dirname(path)
        self._busy_export = True
        self._export_btn.setEnabled(False)
        self._export_btn.setText("ESPORTAZIONE IN CORSO…")
        self._export_info.setText(
            f"Costruzione del modello a {mm(self._params.resolution_mm)} "
            "e verifica…")
        job = _Job(0, ReliefParams(**self._params.to_dict()), self.bed(),
                   None, (path, fmt))
        self._run(job)

    def _finish_export(self, job: _Job) -> None:
        self._busy_export = False
        self._export_btn.setEnabled(True)
        self._export_btn.setText("ESPORTA MODELLO…")
        path = job.export[0]
        if job.error:
            self._export_info.setText(
                f"<span style='color:{ACCENT_PINK}'>Esportazione non riuscita:"
                f" {_esc(job.error)}</span>")
            self.status.emit("esportazione non riuscita: " + job.error)
            return
        r = job.report
        self._last_export = path
        self._open_dir.setVisible(True)
        self._export_info.setText(
            f"<span style='color:{NEON_LIME}'>Salvato:</span> "
            f"{_esc(path)}<br>{_thousands(r.triangles)} triangoli · "
            f"{_megabytes(job.size)} · solido chiuso e manifold · "
            f"{number(job.seconds, 1)} s")
        self.status.emit(f"modello 3D salvato in {path}")
        self._save_state()

    def _open_folder(self) -> None:
        if self._last_export:
            QDesktopServices.openUrl(QUrl.fromLocalFile(
                os.path.dirname(self._last_export)))

    # ------------------------------------------------------------------ #
    # Parameter files                                                    #
    # ------------------------------------------------------------------ #
    def _ask_save_params(self) -> None:
        start = self._export_dir or _downloads()
        path, _ = QFileDialog.getSaveFileName(
            self, "Salva i parametri del modello",
            os.path.join(start, self.default_name() + ".json"),
            "Parametri (*.json)")
        if path:
            self.save_params(path)

    def save_params(self, path: str) -> None:
        data = {"sogno_cane_modello_3d": 1,
                "parametri": self._params.to_dict(),
                "piano": BEDS[self._bed_index][0]}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        self.status.emit(f"parametri salvati in {path}")

    def _ask_load_params(self) -> None:
        start = self._export_dir or _downloads()
        path, _ = QFileDialog.getOpenFileName(
            self, "Carica i parametri di un modello", start,
            "Parametri o modello (*.json *.3mf)")
        if not path:
            return
        try:
            self.load_params(path)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            QMessageBox.warning(self, "Parametri non letti",
                                f"Dal file non si leggono parametri di "
                                f"SOGNO_CANE.\n\n{exc}")

    def load_params(self, path: str) -> None:
        data = read_params_file(path)
        params = ReliefParams.from_dict(data)
        src = params.source
        if src.startswith("file:") and not os.path.exists(src[5:]):
            params.source = ReliefParams.source
            self.status.emit("il file EEG di quel modello non c'è più: "
                             "onde dall'EEG simulato")
        elif (src.startswith("rec:") or src.startswith("session:")) and \
                not any(c.key == src for c in
                        sources.archive_choices(self._archive)):
            params.source = ReliefParams.source
            self.status.emit("la registrazione di quel modello non è "
                             "nell'archivio: onde dall'EEG simulato")
        self.set_params(params)

    # ------------------------------------------------------------------ #
    # Kept between starts                                                #
    # ------------------------------------------------------------------ #
    def state(self) -> dict:
        return {"params": self._params.to_dict(),
                "bed": self._bed_index, "format": self._format,
                "export_dir": self._export_dir, "file": self._file_path}

    def _restore(self) -> None:
        if self._settings is None:
            return
        data = self._settings.get("print3d", default={}) or {}
        self._params = ReliefParams.from_dict(data.get("params", {}))
        try:
            self._bed_index = min(len(BEDS) - 1,
                                  max(0, int(data.get("bed", DEFAULT_BED))))
        except (TypeError, ValueError):
            self._bed_index = DEFAULT_BED
        fmt = data.get("format", "stl")
        self._format = fmt if fmt in FORMATS else "stl"
        self._export_dir = str(data.get("export_dir", "") or "")
        self._file_path = str(data.get("file", "") or "")
        src = self._params.source
        if src.startswith("file:") and not os.path.exists(src[5:]):
            self._params.source = ReliefParams.source
        if src.startswith(("rec:", "session:")) and not any(
                c.key == src for c in sources.archive_choices(self._archive)):
            self._params.source = ReliefParams.source

    def _save_state(self) -> None:
        if self._settings is not None:
            self._settings.set("print3d", self.state())

    def save_state(self) -> None:
        self._save_state()

    def _set_view(self, name: str) -> None:
        self.view.set_view(name)


def read_params_file(path: str) -> dict:
    """The parameters in a .json saved here or a .3mf exported here."""
    if path.lower().endswith(".3mf"):
        with zipfile.ZipFile(path) as z:
            text = z.read("3D/3dmodel.model").decode("utf-8")
        m = re.search(r'<metadata name="sogno_cane:parametri">(.*?)'
                      r'</metadata>', text, re.S)
        if not m:
            raise ValueError("il modello non è stato esportato da SOGNO_CANE")
        from xml.sax.saxutils import unescape
        return json.loads(unescape(m.group(1), {"&quot;": '"'}))
    with open(path, "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and "parametri" in data:
        data = data["parametri"]
    if not isinstance(data, dict):
        raise ValueError("formato non riconosciuto")
    return data


def _esc(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def _downloads() -> str:
    home = os.path.expanduser("~")
    d = os.path.join(home, "Downloads")
    return d if os.path.isdir(d) else home


__all__ = ["BEDS", "FORMAT_NOTES", "PrintPanel", "estimate_bytes",
           "read_params_file"]
