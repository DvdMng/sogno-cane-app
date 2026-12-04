"""STAMPA 3D: printable plates whose relief is drawn by EEG waves.

The model is made in six steps, one page each on the left:

1. ORIGINE: where the waves come from (simulated EEG, a recording or a
   session of the archive, an EEG file) and which stretch of the signal;
2. ONDE: how the two families of waves lie on the plate (a map of the
   plate with each family's direction and position, and exact sliders);
3. RILIEVO: how high the crests rise and how deep the valleys go (the
   model's section, with a handle for every level);
4. FORMA: the plate's outline (ellipse, rectangle or polygon, with
   corner radius and taper) and size, on the printer's bed;
5. BORDO: the edge's profile (fillet, elliptical fillet, bevel), the
   bevel at the foot, the rim, the flat border and the transition;
6. STAMPA: printer, resolution, file format, the full check.

On the right: starting points with a picture of each, the model in 3D,
and a bar with the state of the model and the export, always at hand.

Everything is live: while a control moves, a draft of the model follows
it (the heights cost about a millisecond, the waves some 25 ms, because
each stage is kept while its inputs stay the same; see
``print3d.builder``); when it stops, the model is refined and checked in
the background. Every gesture is one step of the history (ANNULLA /
RIPETI, Ctrl+Z / Ctrl+Y). The export rebuilds the model at the chosen
resolution and writes it only if it passes the complete check.
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import zipfile

import numpy as np
from PySide6.QtCore import QTimer, QUrl, Qt, Signal
from PySide6.QtGui import (
    QDesktopServices,
    QGuiApplication,
    QKeySequence,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from sogno_cane.io.loaders import SUPPORTED_EXTENSIONS
from sogno_cane.print3d import sources
from sogno_cane.print3d.builder import DRAFT, PREVIEW, Builder
from sogno_cane.print3d.export import FORMATS, write_model
from sogno_cane.print3d.relief import (
    BANDS,
    ReliefParams,
    _segment,
    bandpass,
    compute_field,
    edge_height,
    edge_profile_dims,
    effective_chamfer,
    heights_from,
    round_edge,
)
from sogno_cane.print3d.shape import max_corner, outline_for
from sogno_cane.print3d.solid import build_mesh, estimate_triangles, report
from sogno_cane.ui.model_view import (
    NAVIGATION_HINT,
    VIEWS,
    make_model_view,
    top_image,
)
from sogno_cane.ui.print_widgets import (
    DirectionDial,
    EdgeDetail,
    HelpBox,
    PlanView,
    PresetStrip,
    SectionProfile,
    SignalTimeline,
)
from sogno_cane.ui.style_controls import SliderRow, number
from sogno_cane.ui.theme import ACCENT_PINK, NEON_LIME, TEXT_DIM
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

# Starting points: they set the waves and the relief; source, variant,
# shape and resolution stay as they are.
PRESETS = (
    ("riferimento", "Riferimento",
     "Creste diagonali incrociate e nodi fitti, come il modello di "
     "partenza.", {}),
    ("trama", "Trama fitta",
     "Molti secondi di segnale sulla lastra: una trama minuta e regolare.",
     dict(band="ampia", field_s=7.0, fan_deg=26.0, warp_mm=6.0,
          peaks_mm=3.5, valleys_mm=3.5, smooth_mm=0.8, character=0.0)),
    ("onde", "Onde lunghe",
     "Poco segnale, onde larghe e piegate, con valli ampie.",
     dict(band="theta", field_s=1.3, cross_deg=30.0, fan_deg=10.0,
          warp_mm=16.0, peaks_mm=7.0, valleys_mm=6.0, smooth_mm=2.5,
          character=-0.3)),
    ("creste", "Creste acute",
     "Il rilievo si abbassa e restano in evidenza le creste più alte.",
     dict(band="theta-alfa", field_s=2.5, peaks_mm=10.0, valleys_mm=3.0,
          character=0.8, smooth_mm=1.0, fan_deg=14.0)),
    ("tessuto", "Tessuto",
     "Due famiglie ad angolo retto, rette: un intreccio ordinato.",
     dict(band="alfa", field_s=4.0, cross_deg=90.0, direction_deg=90.0,
          fan_deg=0.0, warp_mm=2.0, peaks_mm=4.5, valleys_mm=4.5,
          character=-0.4, smooth_mm=1.2)),
    ("dune", "Dune",
     "Famiglie quasi parallele e molto piegate: dune morbide.",
     dict(band="delta", field_s=3.0, cross_deg=18.0, fan_deg=8.0,
          warp_mm=24.0, peaks_mm=8.0, valleys_mm=8.0, mean_mm=15.0,
          character=-0.6, smooth_mm=3.0)),
)
_PRESET_KEYS = ("band", "field_s", "direction_deg", "cross_deg", "fan_deg",
                "balance", "warp_mm", "shift_a_mm", "shift_b_mm", "mean_mm",
                "peaks_mm", "valleys_mm", "character", "smooth_mm")

def _shape(kind: str, width: float, length: float, squareness=2.0,
           corner=20.0, sides=6, taper=0.0) -> dict:
    return dict(outline_kind=kind, width_mm=width, length_mm=length,
                squareness=squareness, corner_mm=corner, sides=sides,
                taper=taper)


SHAPES = (
    ("ELLISSE 180 × 300", _shape("ellisse", 180.0, 300.0)),
    ("CERCHIO Ø 160", _shape("ellisse", 160.0, 160.0)),
    ("OVOIDE 150 × 210", _shape("ellisse", 150.0, 210.0, taper=0.22)),
    ("RETTANGOLO 200 × 280", _shape("rettangolo", 200.0, 280.0,
                                    corner=12.0)),
    ("A4 210 × 297", _shape("rettangolo", 210.0, 297.0, corner=3.0)),
    ("TRAPEZIO 200 × 240", _shape("rettangolo", 200.0, 240.0, corner=8.0,
                                  taper=0.25)),
    ("ESAGONO 200", _shape("poligono", 200.0, 231.0, corner=6.0,
                           sides=6)),
)

OUTLINE_BUTTONS = (
    ("ellisse", "ELLISSE",
     "Ellisse o cerchio; con il contorno si avvicina al rettangolo con "
     "angoli morbidi (superellisse)."),
    ("rettangolo", "RETTANGOLO",
     "Rettangolo con angoli raccordati: il raggio degli angoli si sceglie "
     "in millimetri, fino al profilo a pista."),
    ("poligono", "POLIGONO",
     "Poligono regolare da 3 a 12 lati, con un vertice verso l'alto, "
     "adattato a larghezza e lunghezza, angoli raccordati."),
)

EDGE_BUTTONS = (
    ("vivo", "SPIGOLO VIVO",
     "Lo spigolo superiore resta a 90°."),
    ("raccordo", "RACCORDO",
     "Raccordo circolare: un quarto di cerchio del raggio scelto."),
    ("ellittico", "RACCORDO ELLITTICO",
     "Un quarto di ellisse: larghezza e altezza si scelgono separatamente. "
     "Largo e basso dà un bordo che scende dolcemente; stretto e alto, un "
     "bordo pieno e tondo."),
    ("bisello", "FACCIA INCLINATA",
     "Lo spigolo tagliato da una faccia piana: larghezza e altezza ne "
     "danno l'inclinazione (uguali: 45°)."),
)

POLYGON_NAMES = {3: "triangolo", 4: "rombo", 5: "pentagono", 6: "esagono",
                 7: "ettagono", 8: "ottagono", 9: "ennagono", 10: "decagono",
                 11: "endecagono", 12: "dodecagono"}

STEPS = ("ORIGINE", "ONDE", "RILIEVO", "FORMA", "BORDO", "STAMPA")
STEP_HELP = (
    ("Origine delle onde",
     "Scegli da dove vengono le onde: un EEG simulato, una registrazione "
     "dell'archivio o un file. Nella striscia del segnale trascina la "
     "finestra chiara per scegliere il tratto che disegna il modello; il "
     "bordo destro la allarga o la stringe."),
    ("Disposizione delle onde",
     "La lastra in scala, con le due famiglie di onde e i loro fronti alla "
     "distanza reale delle creste. Quadrati alle estremità: ruotano una "
     "famiglia. Rombo: sposta le creste della famiglia lungo la sua "
     "direzione (doppio clic: al centro). Cerchio sul ventaglio: lo apre o "
     "lo chiude. Altrove: ruota entrambe. Gradi interi, a passi di 15° con "
     "Maiusc; la rotella regola di un grado o di un millimetro."),
    ("Altezze del rilievo",
     "La sezione è il modello tagliato lungo la lunghezza. Le maniglie a "
     "destra alzano le creste, abbassano le valli, spostano la quota media "
     "e lo spessore minimo; quella a sinistra regola lo spessore al bordo, "
     "quella in basso la transizione verso il bordo."),
    ("Forma della lastra",
     "Scegli il tipo di contorno e un formato, poi rifinisci sulla pianta: "
     "maniglie azzurre per larghezza e lunghezza, rosa per gli angoli, "
     "bianca per la rastremazione verso l'estremità superiore."),
    ("Bordo della lastra",
     "Il bordo in sezione, in scala 1:1. Scegli il profilo dello spigolo "
     "superiore; la maniglia quadrata azzurra ne regola la larghezza, "
     "quella tonda l'altezza, la rosa il rientro alla base. Sotto: spessore "
     "al bordo, cornice piana, transizione del rilievo, spessore minimo."),
    ("Stampa",
     "Scegli la stampante per sapere se il modello entra nel piano, poi la "
     "risoluzione e il formato del file, ed esporta."),
)

SOURCE_KEYS = {"source", "variant"}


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


def _character_text(v: float) -> str:
    if abs(v) < 0.05:
        return "naturale"
    word = "acute" if v > 0 else "ampie"
    return f"{word} {abs(v) * 100:.0f} %"


def _shift_text(v: float) -> str:
    if abs(v) < 0.25:
        return "al centro"
    return ("+ " if v > 0 else "− ") + mm(abs(v))


def _taper_text(v: float) -> str:
    if abs(v) < 0.005:
        return "nessuna"
    where = "verso l'alto" if v > 0 else "verso il basso"
    return f"{abs(v) * 100:.0f} % {where}"


def _sides_text(v: float) -> str:
    n = int(round(v))
    return f"{n} · {POLYGON_NAMES.get(n, '')}"


def _contour_text(v: float) -> str:
    share = (v - 2.0) / 8.0
    if share < 0.02:
        return "ellisse"
    if share > 0.98:
        return "rettangolo"
    return f"{share * 100:.0f} % verso il rettangolo"


# name -> (caption, units per unit, how it reads, help). A caption with
# {a} or {b} takes the name of the first or second family; a value read
# by None is read by the panel (it depends on other values).
ROWS = {
    "field_s": ("finestra temporale", 10, lambda v: number(v, 1) + " s",
                "Quanti secondi di EEG attraversano la lastra nel senso "
                "della lunghezza. Più secondi: onde più fitte e sottili. "
                "Meno secondi: onde larghe e distese. Si regola anche "
                "trascinando il bordo destro della finestra nel passo "
                "ORIGINE."),
    "direction_deg": ("direzione media", 1, lambda v: f"{v:.0f}°",
                      "La direzione a metà fra le due famiglie, dall'asse "
                      "della larghezza in senso antiorario: 90° è lungo la "
                      "lunghezza della lastra."),
    "cross_deg": ("angolo di incrocio", 1, lambda v: f"{v:.0f}°",
                  "L'angolo fra le due famiglie. A 0° sono parallele e si "
                  "sommano; a 90° si incrociano ad angolo retto in una "
                  "trama a scacchiera."),
    "shift_a_mm": ("posizione {a}", 2, _shift_text,
                   "Sposta le creste della prima famiglia lungo la sua "
                   "direzione: decide dove cadono sulla lastra senza "
                   "cambiarne la forma."),
    "shift_b_mm": ("posizione {b}", 2, _shift_text,
                   "Sposta le creste della seconda famiglia lungo la sua "
                   "direzione: decide dove cadono sulla lastra senza "
                   "cambiarne la forma."),
    "fan_deg": ("apertura a ventaglio", 1, lambda v: f"{v:.0f}°",
                "Quanto i canali di una famiglia si aprono a ventaglio "
                "attorno alla sua direzione. Più apertura: creste più "
                "spezzate e nodi più fitti. A zero le creste sono "
                "parallele."),
    "balance": ("bilanciamento", 100, None,
                "Il peso delle due famiglie di onde. Al centro pesano "
                "uguale; a un estremo l'altra famiglia scompare e restano "
                "creste in una sola direzione."),
    "warp_mm": ("curvatura delle onde", 10,
                lambda v: "onde rette" if v <= 0 else mm(v),
                "Quanto le onde si incurvano lungo la lastra. A zero sono "
                "rette; con valori alti diventano curve morbide."),
    "mean_mm": ("quota media", 10, mm,
                "L'altezza del rilievo a metà fra creste e valli, misurata "
                "dal piano di appoggio."),
    "peaks_mm": ("altezza delle creste", 10, lambda v: "+ " + mm(v),
                 "Quanto salgono le creste più alte sopra la quota media."),
    "valleys_mm": ("profondità delle valli", 10, lambda v: "− " + mm(v),
                   "Quanto scendono le valli più profonde sotto la quota "
                   "media. Non scendono mai sotto lo spessore minimo."),
    "character": ("profilo delle creste", 100, _character_text,
                  "Verso «ampie» le creste diventano larghe e arrotondate; "
                  "verso «acute» il rilievo si abbassa e restano in "
                  "evidenza le creste più alte, strette."),
    "smooth_mm": ("levigatura", 10,
                  lambda v: "nessuna" if v <= 0 else mm(v),
                  "Ammorbidisce il segnale prima del rilievo: i dettagli più "
                  "piccoli di questa misura si attenuano."),
    "width_mm": ("larghezza", 1, lambda v: mm(v, 0),
                 "La misura del modello lungo X, nel punto più largo."),
    "length_mm": ("lunghezza", 1, lambda v: mm(v, 0),
                  "La misura del modello lungo Y."),
    "squareness": ("contorno", 10, _contour_text,
                   "Da ellisse (o cerchio, a lati uguali) a rettangolo con "
                   "gli angoli morbidi (superellisse)."),
    "corner_mm": ("raggio degli angoli", 2, None,
                  "Il raggio dei raccordi negli angoli del contorno. Il "
                  "massimo è metà del lato più corto: un rettangolo diventa "
                  "una pista, un poligono un cerchio."),
    "sides": ("numero di lati", 1, _sides_text,
              "I lati del poligono regolare, con un vertice verso l'alto; "
              "il poligono è adattato a larghezza e lunghezza."),
    "taper": ("rastremazione", 100, _taper_text,
              "Restringe la lastra verso un'estremità: l'ellisse diventa un "
              "ovoide, il rettangolo un trapezio. La larghezza resta quella "
              "del punto più largo."),
    "rim_mm": ("spessore al bordo", 10, mm,
               "Lo spessore della lastra lungo il contorno, prima del "
               "profilo dello spigolo."),
    "border_mm": ("cornice piana", 2,
                  lambda v: "nessuna" if v <= 0 else mm(v),
                  "Una fascia lungo il contorno che resta piana, allo "
                  "spessore del bordo: incornicia il rilievo."),
    "fade_mm": ("transizione al bordo", 1,
                lambda v: "nessuna" if v <= 0 else mm(v, 0),
                "La fascia in cui il rilievo scende dolcemente allo "
                "spessore del bordo (dopo la cornice, se c'è). A zero il "
                "rilievo arriva fino al contorno."),
    "edge_round_mm": ("raggio del raccordo", 10, None,
                      "La misura del profilo dello spigolo superiore, in "
                      "orizzontale. Il raccordo circolare non supera lo "
                      "spessore al bordo meno lo spessore minimo: per un "
                      "raggio più ampio, alzare lo spessore al bordo."),
    "edge_drop_mm": ("altezza del profilo", 10, None,
                     "Di quanto il profilo scende lungo la parete. Non "
                     "supera lo spessore al bordo meno lo spessore "
                     "minimo."),
    "base_chamfer_mm": ("rientro alla base", 10,
                        lambda v: "nessuno" if v <= 0 else mm(v) + " a 45°",
                        "Lo spigolo appoggiato al piano di stampa rientra a "
                        "45° di questa misura: compensa lo schiacciamento "
                        "del primo strato "
                        "(«piede d'elefante»): di solito bastano "
                        "0,4–0,8 mm."),
    "subdivision": ("suddivisione", 1,
                    lambda v: "nessuna" if v < 0.5 else
                    f"{int(round(v))} · maglia "
                    + mm({1: 1.2, 2: 2.0, 3: 3.0}[int(round(v))]),
                    "Come la Subdivision Surface di Blender: la superficie "
                    "diventa il limite di Catmull-Clark di una maglia di "
                    "controllo regolare, continua e arrotondata in ogni "
                    "punto. Le forme grandi restano, i dettagli più piccoli "
                    "della maglia si fondono. A differenza della levigatura, "
                    "che ammorbidisce il segnale e lascia le altezze "
                    "massime, agisce sulla superficie finita. Il numero di "
                    "triangoli non cambia."),
    "min_mm": ("spessore minimo", 10, mm,
               "Nessun punto è più sottile di così: le valli più profonde "
               "si appiattiscono dolcemente su questo valore."),
    "resolution_mm": ("risoluzione", 10, mm,
                      "La distanza fra i punti della superficie nel file "
                      "esportato. Più fine: più dettaglio e file più "
                      "pesanti. Per un ugello da 0,4 mm bastano 0,6–1 mm."),
    "start_s": ("inizio", 10, lambda v: number(v, 1) + " s",
                "Da quale punto del segnale si prendono le onde."),
}

SHAPE_ROWS = {"ellisse": ("squareness",),
              "rettangolo": ("corner_mm",),
              "poligono": ("sides", "corner_mm")}


class _Job:
    def __init__(self, serial: int, params: ReliefParams, bed,
                 export: tuple | None = None) -> None:
        self.serial = serial
        self.params = params
        self.bed = bed
        self.export = export          # (path, fmt) or None
        self.mesh = None
        self.report = None
        self.error = ""
        self.size = 0
        self.seconds = 0.0
        self.source_label = ""
        self.source_seconds = 0.0
        self.section = None
        self.plan = None
        self.envelopes = None
        self.traces = None
        self.thumbs = None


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
        self._env_cache: dict = {}
        self._live = Builder()
        self._bg = Builder()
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
        self._history: list[dict] = []
        self._hist_at = -1
        self._thumb_source = None
        self._done.connect(self._on_done)

        self._draft_timer = QTimer(self)
        self._draft_timer.setSingleShot(True)
        self._draft_timer.setInterval(0)
        self._draft_timer.timeout.connect(self._draft)
        self._refine_timer = QTimer(self)
        self._refine_timer.setSingleShot(True)
        self._refine_timer.setInterval(260)
        self._refine_timer.timeout.connect(self.regenerate)
        self._commit_timer = QTimer(self)
        self._commit_timer.setSingleShot(True)
        self._commit_timer.setInterval(600)
        self._commit_timer.timeout.connect(self._commit)

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(14)
        self.rows: dict[str, SliderRow] = {}
        self._forms: dict[str, QFormLayout] = {}
        self._last_round = 3.0
        root.addWidget(self._build_left())
        root.addWidget(self._build_right(), 1)

        for keys, slot in ((QKeySequence.StandardKey.Undo, self.undo),
                           (QKeySequence.StandardKey.Redo, self.redo)):
            sc = QShortcut(QKeySequence(keys), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

        self._restore()
        self._sync_all()
        self._fit_pages(self._pages.currentIndex())
        self._commit()
        self.show_step(0)
        self.regenerate()

    # ------------------------------------------------------------------ #
    # Left: the steps                                                    #
    # ------------------------------------------------------------------ #
    def _build_left(self) -> QWidget:
        left = QWidget()
        left.setMinimumWidth(440)
        left.setMaximumWidth(500)
        v = QVBoxLayout(left)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        title = QLabel("STAMPA 3D")
        title.setObjectName("SubHeader")
        v.addWidget(title)

        nav_box = QWidget()
        nav = QHBoxLayout(nav_box)
        nav.setContentsMargins(0, 0, 0, 0)
        nav.setSpacing(4)
        self._step_group = QButtonGroup(self)
        self._step_buttons: list[QPushButton] = []
        for i, name in enumerate(STEPS):
            b = QPushButton(name)
            b.setObjectName("ModeButton")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, k=i: self.show_step(k))
            self._step_group.addButton(b)
            self._step_buttons.append(b)
            nav.addWidget(b)
        nav.addStretch(1)
        v.addWidget(nav_box)

        self.help = HelpBox()
        self._steps = QStackedWidget()
        for build in (self._page_source, self._page_waves,
                      self._page_relief, self._page_shape,
                      self._page_edge, self._page_print):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            page = QWidget()
            build(page)
            scroll.setWidget(page)
            self._steps.addWidget(scroll)
        v.addWidget(self._steps, 1)
        v.addWidget(self.help)
        return left

    def show_step(self, index: int) -> None:
        index = max(0, min(len(STEPS) - 1, index))
        self._steps.setCurrentIndex(index)
        self._step_buttons[index].setChecked(True)
        self.help.set_default(*STEP_HELP[index])

    def _page_layout(self, page: QWidget) -> QVBoxLayout:
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 4, 8, 4)
        v.setSpacing(8)
        return v

    def _form(self) -> QFormLayout:
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)
        return form

    def _reader(self, name: str):
        """How a row's value reads."""
        show = ROWS[name][2]
        return show or {"balance": self._balance_text,
                        "edge_round_mm": self._round_text,
                        "edge_drop_mm": self._drop_text,
                        "corner_mm": self._corner_text}[name]

    def _caption(self, name: str) -> str:
        caption = ROWS[name][0]
        if name == "edge_round_mm" and self._params.edge_profile != \
                "raccordo":
            caption = "larghezza del profilo"
        a, b = self.family_names()
        return caption.format(a=a, b=b)

    def _row(self, form: QFormLayout, name: str) -> SliderRow:
        _caption, units, _show, tip = ROWS[name]
        caption = self._caption(name)
        lo, hi = ReliefParams.RANGES[name]
        row = SliderRow(lo, hi, units, self._reader(name), "", self)
        row.moved.connect(lambda v, n=name: self._set(n, v))
        form.addRow(caption, row.field)
        self.rows[name] = row
        self._forms[name] = form
        label = form.labelForField(row.field)
        self.help.watch(row.field, caption, tip)
        if label is not None:
            self.help.watch(label, caption, tip)
        return row

    def _choice_row(self, items, slot, group_name: str) -> tuple:
        """A row of checkable buttons, one of them on."""
        box = QWidget()
        row = WrapRow(box, spacing=4, pin_last=False)
        group = QButtonGroup(self)
        buttons = {}
        for key, text, tip in items:
            b = QPushButton(text)
            b.setObjectName("ModeButton")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, k=key: slot(k))
            group.addButton(b)
            buttons[key] = b
            row.addWidget(b)
            self.help.watch(b, f"{group_name}: {text.lower()}", tip)
        return box, buttons

    def _dim(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet(f"color: {TEXT_DIM};")
        return label

    def _page_source(self, page: QWidget) -> None:
        v = self._page_layout(page)
        modes = QWidget()
        row = QHBoxLayout(modes)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self._mode_group = QButtonGroup(self)
        self._mode_buttons: dict[str, QPushButton] = {}
        for key, text, tip in (
                ("sim", "EEG SIMULATO",
                 "Onde di un EEG simulato: ogni variante è diversa e si "
                 "ritrova sempre uguale con lo stesso numero."),
                ("archive", "ARCHIVIO",
                 "Le registrazioni fatte con SOGNO_CANE (scheda ARCHIVIO). "
                 "Le sessioni uomo + cane incrociano le onde dei due."),
                ("file", "FILE",
                 "Un file EEG esterno: EDF/BDF, CSV/TXT, NPZ/NPY, file del "
                 "Recorder g.tec. Viene letto dove si trova, senza copiarlo "
                 "nell'archivio.")):
            b = QPushButton(text)
            b.setObjectName("ModeButton")
            b.setCheckable(True)
            self._mode_group.addButton(b)
            self._mode_buttons[key] = b
            row.addWidget(b)
            b.clicked.connect(lambda _c=False, k=key: self._choose_mode(k))
            self.help.watch(b, text.lower(), tip)
        row.addStretch(1)
        v.addWidget(modes)

        self._pages = QStackedWidget()
        # Simulated.
        sim = QWidget()
        sf = self._form()
        sim.setLayout(sf)
        sf.setContentsMargins(0, 0, 0, 0)
        self._sim_combo = QComboBox()
        for key, caption, _tip in sources.SIM_CHOICES:
            self._sim_combo.addItem(caption, key)
        self._sim_combo.currentIndexChanged.connect(
            lambda _i: self._set_source(self._sim_combo.currentData()))
        sf.addRow("onde di", self._sim_combo)
        self.help.watch(self._sim_combo, "onde di",
                        "Uomo e cane: le onde dell'uomo incrociano quelle "
                        "del cane. Solo uomo o solo cane: gli elettrodi "
                        "frontali incrociano quelli posteriori.")
        vr = QWidget()
        vrow = QHBoxLayout(vr)
        vrow.setContentsMargins(0, 0, 0, 0)
        self._variant = QSpinBox()
        self._variant.setRange(*ReliefParams.RANGES["variant"])
        self._variant.valueChanged.connect(
            lambda val: self._set("variant", int(val)))
        new = QPushButton("NUOVA VARIANTE")
        new.clicked.connect(self.new_variant)
        vrow.addWidget(self._variant)
        vrow.addWidget(new)
        vrow.addStretch(1)
        sf.addRow("variante", vr)
        self.help.watch(vr, "variante",
                        "Il numero dell'EEG simulato: lo stesso numero dà "
                        "sempre lo stesso modello. NUOVA VARIANTE ne sceglie "
                        "uno a caso.")
        self._pages.addWidget(sim)

        # Archive.
        arch = QWidget()
        av = QVBoxLayout(arch)
        av.setContentsMargins(0, 0, 0, 0)
        av.setSpacing(4)
        self._list = QListWidget()
        self._list.setMinimumHeight(120)
        self._list.setMaximumHeight(190)
        self._list.setWordWrap(True)
        self._list.itemSelectionChanged.connect(self._on_archive_pick)
        av.addWidget(self._list)
        self._empty = self._dim(
            "L'archivio non contiene registrazioni. Si registra dalla scheda "
            "STUDIO (● REGISTRA o ● REGISTRA UOMO+CANE); un file EEG esterno "
            "si apre con FILE.")
        av.addWidget(self._empty)
        arow = QHBoxLayout()
        arow.addWidget(self._dim("Sessione uomo + cane: onde dell'uomo "
                                 "contro quelle del cane. Registrazione "
                                 "singola: elettrodi frontali contro "
                                 "posteriori."), 1)
        refresh = QPushButton("AGGIORNA")
        refresh.clicked.connect(self.refresh_archive)
        arow.addWidget(refresh, 0, Qt.AlignmentFlag.AlignTop)
        av.addLayout(arow)
        self.help.watch(self._list, "archivio",
                        "Scegli una registrazione o una sessione: il "
                        "modello si ridisegna con le sue onde.")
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
        v.addWidget(self._pages)

        v.addWidget(self._dim("SEGNALE"))
        self.timeline = SignalTimeline()
        self.timeline.changed.connect(self._set)
        self.timeline.finished.connect(self._commit_now)
        v.addWidget(self.timeline)
        self.help.watch(self.timeline, "segnale",
                        "In alto il segnale intero: la finestra chiara è il "
                        "tratto che disegna il modello. Trascinala per "
                        "spostarla, trascina il suo bordo destro per "
                        "allargarla. In basso le onde della finestra: "
                        "azzurro la prima famiglia, rosa la seconda.")
        self._source_info = self._dim("")
        v.addWidget(self._source_info)
        form = self._form()
        self._start = self._row(form, "start_s")
        v.addLayout(form)
        v.addStretch(1)

    def _page_waves(self, page: QWidget) -> None:
        v = self._page_layout(page)
        self.dial = DirectionDial()
        self.dial.changed.connect(self._set)
        self.dial.finished.connect(self._commit_now)
        v.addWidget(self.dial)
        self.help.watch(self.dial, "disposizione delle onde",
                        STEP_HELP[1][1])
        form = self._form()
        for name in ("direction_deg", "cross_deg", "shift_a_mm",
                     "shift_b_mm"):
            self._row(form, name)
        v.addLayout(form)
        centre = QPushButton("RIPORTA AL CENTRO")
        centre.clicked.connect(
            lambda: self._apply({"shift_a_mm": 0.0, "shift_b_mm": 0.0},
                                caption="posizioni al centro"))
        self.help.watch(centre, "riporta al centro",
                        "Entrambe le famiglie tornano nella posizione di "
                        "partenza, con il centro delle onde al centro della "
                        "lastra.")
        crow = QHBoxLayout()
        crow.addWidget(centre)
        crow.addStretch(1)
        v.addLayout(crow)
        form = self._form()
        band = QComboBox()
        for key, (caption, _lo, _hi) in BANDS.items():
            band.addItem(caption, key)
        band.currentIndexChanged.connect(
            lambda _i: self._set("band", band.currentData()))
        self._band = band
        form.addRow("banda", band)
        self.help.watch(band, "banda",
                        "La banda di frequenze dell'EEG che disegna le "
                        "onde. Le bande lente (delta, theta) danno onde "
                        "larghe, le veloci (beta) onde fitte; la banda "
                        "ampia le mescola.")
        for name in ("field_s", "fan_deg", "balance", "warp_mm"):
            self._row(form, name)
        v.addLayout(form)
        self._crests = self._dim("")
        v.addWidget(self._crests)
        v.addStretch(1)

    def _page_relief(self, page: QWidget) -> None:
        v = self._page_layout(page)
        self.section = SectionProfile()
        self.section.changed.connect(self._set)
        self.section.finished.connect(self._commit_now)
        v.addWidget(self.section)
        self.help.watch(self.section, "sezione",
                        "Il modello tagliato lungo la lunghezza, con le "
                        "altezze ingrandite. Trascina le maniglie: a destra "
                        "creste, quota media, valli e spessore minimo; a "
                        "sinistra lo spessore al bordo; in basso la "
                        "larghezza della transizione verso il bordo.")
        form = self._form()
        for name in ("mean_mm", "peaks_mm", "valleys_mm", "character",
                     "smooth_mm", "subdivision"):
            self._row(form, name)
        v.addLayout(form)
        v.addStretch(1)

    def _page_shape(self, page: QWidget) -> None:
        v = self._page_layout(page)
        v.addWidget(self._dim("CONTORNO"))
        box, self._kind_buttons = self._choice_row(
            OUTLINE_BUTTONS, self._set_kind, "contorno")
        v.addWidget(box)
        v.addWidget(self._dim("FORMATI"))
        box = QWidget()
        shapes = WrapRow(box, spacing=4, pin_last=False)
        for caption, values in SHAPES:
            b = QPushButton(caption)
            b.clicked.connect(lambda _c=False, vals=values, c=caption:
                              self._apply(vals, caption=c.lower()))
            shapes.addWidget(b)
            self.help.watch(b, "formato",
                            "Porta la lastra a questo formato; il rilievo "
                            "resta lo stesso.")
        v.addWidget(box)
        self.plan = PlanView()
        self.plan.changed.connect(self._set)
        self.plan.finished.connect(self._commit_now)
        v.addWidget(self.plan)
        self.help.watch(self.plan, "pianta",
                        "La lastra vista dall'alto sul piano della "
                        "stampante (se scelta nel passo STAMPA). Maniglie "
                        "azzurre: larghezza e lunghezza. Rosa: gli angoli. "
                        "Bianca: la rastremazione verso l'estremità "
                        "superiore.")
        form = self._form()
        for name in ("width_mm", "length_mm", "squareness", "sides",
                     "corner_mm", "taper"):
            self._row(form, name)
        v.addLayout(form)
        v.addStretch(1)

    def _page_edge(self, page: QWidget) -> None:
        v = self._page_layout(page)
        v.addWidget(self._dim("PROFILO DELLO SPIGOLO SUPERIORE"))
        box, self._profile_buttons = self._choice_row(
            EDGE_BUTTONS, self._set_profile, "profilo")
        v.addWidget(box)
        self.edge = EdgeDetail()
        self.edge.changed.connect(self._set)
        self.edge.finished.connect(self._commit_now)
        v.addWidget(self.edge)
        self.help.watch(self.edge, "sezione del bordo",
                        "Il bordo della lastra in sezione, in scala 1:1. "
                        "Maniglia quadrata azzurra: larghezza del profilo "
                        "superiore; tonda: la sua altezza (raccordo "
                        "ellittico e faccia inclinata); rosa: il rientro alla base. "
                        "Fra i due profili resta sempre almeno mezzo "
                        "millimetro di parete verticale.")
        form = self._form()
        for name in ("edge_round_mm", "edge_drop_mm", "base_chamfer_mm",
                     "rim_mm", "border_mm", "fade_mm", "min_mm"):
            self._row(form, name)
        v.addLayout(form)
        v.addStretch(1)

    def _page_print(self, page: QWidget) -> None:
        v = self._page_layout(page)
        form = self._form()
        self._bed = QComboBox()
        for caption, _size in BEDS:
            self._bed.addItem(caption)
        self._bed.currentIndexChanged.connect(self._on_bed)
        form.addRow("stampante", self._bed)
        self.help.watch(self._bed, "stampante",
                        "Il piano della stampante: l'anteprima e la pianta "
                        "lo disegnano e la verifica dice se il modello ci "
                        "entra, dritto o ruotato.")
        self._res = self._row(form, "resolution_mm")
        self._res.moved.disconnect()
        self._res.moved.connect(self._on_resolution)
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
            self.help.watch(b, caption, FORMAT_NOTES[key])
        frow.addStretch(1)
        form.addRow("formato", fmts)
        v.addLayout(form)
        self._fmt_note = self._dim("")
        v.addWidget(self._fmt_note)
        v.addWidget(self._dim("VERIFICA PER LA STAMPA"))
        self._report_label = QLabel()
        self._report_label.setWordWrap(True)
        self._report_label.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self._report_label)
        v.addWidget(self._dim("PARAMETRI"))
        box = QWidget()
        tools = WrapRow(box, spacing=6, pin_last=False)
        reset = QPushButton("VALORI INIZIALI")
        reset.clicked.connect(self.reset_params)
        self.help.watch(reset, "valori iniziali",
                        "Onde, rilievo e forma come all'inizio; la sorgente "
                        "resta quella scelta. Si può annullare.")
        load = QPushButton("CARICA PARAMETRI…")
        load.clicked.connect(self._ask_load_params)
        self.help.watch(load, "carica parametri",
                        "Riprende i parametri da un file .json salvato qui "
                        "o da un modello .3mf esportato da SOGNO_CANE.")
        save = QPushButton("SALVA PARAMETRI…")
        save.clicked.connect(self._ask_save_params)
        self.help.watch(save, "salva parametri",
                        "Salva tutti i parametri in un file .json, per "
                        "ritrovare o rifare questo modello.")
        for b in (reset, load, save):
            tools.addWidget(b)
        v.addWidget(box)
        v.addStretch(1)

    # ------------------------------------------------------------------ #
    # Right: starting points, the model, the state, the export           #
    # ------------------------------------------------------------------ #
    def _build_right(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        bar_box = QWidget()
        bar = WrapRow(bar_box, spacing=6)
        self._undo_btn = QPushButton("↶ ANNULLA")
        self._undo_btn.setToolTip("Annulla l'ultima modifica (Ctrl+Z).")
        self._undo_btn.clicked.connect(self.undo)
        self._redo_btn = QPushButton("↷ RIPETI")
        self._redo_btn.setToolTip("Ripete la modifica annullata (Ctrl+Y).")
        self._redo_btn.clicked.connect(self.redo)
        variant = QPushButton("NUOVA VARIANTE")
        variant.setToolTip("Un altro EEG simulato, scelto a caso (con le "
                           "sorgenti simulate), o un altro tratto del "
                           "segnale (con registrazioni e file).")
        variant.clicked.connect(self.new_variant)
        for b in (self._undo_btn, self._redo_btn, variant):
            bar.addWidget(b)
        spacer = QLabel("   ")
        bar.addWidget(spacer)
        self._view_group = QButtonGroup(self)
        self._view_buttons: dict[str, QPushButton] = {}
        for name in VIEWS:
            b = QPushButton(name.upper())
            b.setObjectName("ModeButton")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, n=name: self._set_view(n))
            self._view_group.addButton(b)
            self._view_buttons[name] = b
            bar.addWidget(b)
        self._view_buttons["tre quarti"].setChecked(True)
        self._iso_btn = QPushButton("ISOLINEE")
        self._iso_btn.setObjectName("ModeButton")
        self._iso_btn.setCheckable(True)
        self._iso_btn.setToolTip("Linee di livello sulla superficie: "
                                 "aiutano a leggere le altezze.")
        self._iso_btn.toggled.connect(lambda on: self.view.set_isolines(on))
        bar.addWidget(self._iso_btn)
        v.addWidget(bar_box)

        v.addWidget(self._dim("PUNTI DI PARTENZA — un clic applica onde e "
                              "rilievo; sorgente e forma restano"))
        self.presets = PresetStrip([(k, c, t) for k, c, t, _o in PRESETS])
        self.presets.chosen.connect(self.apply_preset)
        v.addWidget(self.presets)

        self.view = make_model_view()
        v.addWidget(self.view, 1)
        v.addWidget(self._dim(NAVIGATION_HINT))

        bottom = QHBoxLayout()
        bottom.setSpacing(12)
        self._status = QLabel()
        self._status.setWordWrap(True)
        self._status.setTextFormat(Qt.TextFormat.RichText)
        self._status.setSizePolicy(QSizePolicy.Policy.Expanding,
                                   QSizePolicy.Policy.Preferred)
        bottom.addWidget(self._status, 1)
        self._open_dir = QPushButton("APRI CARTELLA")
        self._open_dir.setToolTip("Apre la cartella dell'ultimo modello "
                                  "esportato.")
        self._open_dir.clicked.connect(self._open_folder)
        self._open_dir.setVisible(False)
        bottom.addWidget(self._open_dir, 0, Qt.AlignmentFlag.AlignBottom)
        self._export_btn = QPushButton("ESPORTA MODELLO…")
        self._export_btn.setObjectName("PrimaryButton")
        self._export_btn.clicked.connect(self._ask_export)
        bottom.addWidget(self._export_btn, 0, Qt.AlignmentFlag.AlignBottom)
        v.addLayout(bottom)
        self._export_info = QLabel()
        self._export_info.setWordWrap(True)
        self._export_info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self._export_info)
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

    def family_names(self) -> tuple[str, str]:
        return ("uomo", "cane") if self._pair_source() else \
            ("frontali", "posteriori")

    def _balance_text(self, v: float) -> str:
        a, b = self.family_names()
        if abs(v) < 0.02:
            return f"{a} = {b}"
        wa, wb = min(1.0, 1.0 + v), min(1.0, 1.0 - v)
        return f"{a} {wa * 100:.0f} % · {b} {wb * 100:.0f} %"

    def _probe(self, name: str, v: float) -> tuple[float, float]:
        probe = ReliefParams(**self._params.to_dict())
        setattr(probe, name, v)
        return edge_profile_dims(probe.clamped())

    def _round_text(self, v: float) -> str:
        """The top profile's width (a fillet's radius); when the rim is too
        thin for it, the size actually made."""
        if v <= 0.0:
            return "spigolo vivo"
        made, _h = self._probe("edge_round_mm", v)
        if made < v - 0.05:
            return f"{mm(made)} (massimo con questo bordo)"
        return mm(v)

    def _drop_text(self, v: float) -> str:
        _w, made = self._probe("edge_drop_mm", v)
        if made < v - 0.05:
            return f"{mm(made)} (massimo con questo bordo)"
        return mm(v)

    def _corner_text(self, v: float) -> str:
        top = max_corner(self._params)
        if v > top + 0.25:
            return f"{mm(top)} (massimo con queste misure)"
        if v < 1.0:
            return "minimo, 1 mm"
        return mm(v)

    def _caption_value(self, name: str, value) -> str:
        if name in ROWS:
            return f"{self._caption(name)}  {self._reader(name)(value)}"
        if name == "band":
            return "banda  " + BANDS[value][0]
        return ""

    def _set(self, name: str, value) -> None:
        """A control moved: the value, a draft at once, the refined model
        when the hand stops, one history step per gesture."""
        if self._loading:
            return
        setattr(self._params, name, value)
        self._params = self._params.clamped()
        text = self._caption_value(name, getattr(self._params, name))
        if text:
            self.view.flash(text)
        self._sync_controls()
        if name in SOURCE_KEYS:
            self._sync_source()
        self._changed()

    def _apply(self, values: dict, caption: str | None = None) -> None:
        for k, val in values.items():
            setattr(self._params, k, val)
        self._params = self._params.clamped()
        if caption:
            self.view.flash(caption)
        self._sync_all()
        self._changed(reframe=True)
        self._commit_now()

    def _set_kind(self, kind: str) -> None:
        """A kind of outline: the plate keeps its size."""
        self._apply({"outline_kind": kind}, caption=f"contorno: {kind}")

    def edge_mode(self) -> str:
        p = self._params
        return "vivo" if p.edge_round_mm <= 0.0 else p.edge_profile

    def _set_profile(self, mode: str) -> None:
        """A profile of the top edge. A sharp edge keeps the last width,
        to come back to it."""
        p = self._params
        if mode == "vivo":
            if p.edge_round_mm > 0:
                self._last_round = p.edge_round_mm
            self._apply({"edge_round_mm": 0.0}, caption="spigolo vivo")
            return
        values = {"edge_profile": mode}
        if p.edge_round_mm <= 0.0:
            values["edge_round_mm"] = self._last_round
        caption = {"raccordo": "raccordo circolare",
                   "ellittico": "raccordo ellittico",
                   "bisello": "faccia inclinata"}[mode]
        self._apply(values, caption=caption)

    def _set_source(self, source: str) -> None:
        if self._loading or not source:
            return
        self._params.source = source
        self._sync_source()
        self._sync_controls()
        self._changed(reframe=True)
        self._commit_now()

    def _changed(self, reframe: bool = False) -> None:
        self._update_export_info()
        self._reframe_next = reframe or getattr(self, "_reframe_next", False)
        if self.synchronous:
            self._draft()
            self.regenerate()
            self._commit()
            return
        self._draft_timer.start()
        self._refine_timer.start()
        self._commit_timer.start()

    # ------------------------------------------------------------------ #
    # History                                                            #
    # ------------------------------------------------------------------ #
    def _in_gesture(self) -> bool:
        """A control is still in the hand."""
        if any(w._grab for w in (self.dial, self.section, self.plan,
                                 self.timeline, self.edge)):
            return True
        return any(r.slider.isSliderDown() for r in self.rows.values())

    def _commit(self) -> None:
        if self._in_gesture() or (
                not self.synchronous
                and QGuiApplication.mouseButtons() != Qt.MouseButton.NoButton):
            self._commit_timer.start()          # still dragging
            return
        state = self._params.to_dict()
        if self._hist_at >= 0 and self._history[self._hist_at] == state:
            return
        del self._history[self._hist_at + 1:]
        self._history.append(state)
        if len(self._history) > 200:
            self._history.pop(0)
        self._hist_at = len(self._history) - 1

    def _commit_now(self) -> None:
        self._commit_timer.stop()
        self._commit()

    def undo(self) -> None:
        self._commit_now()
        if self._hist_at <= 0:
            self.status.emit("niente da annullare")
            return
        self._hist_at -= 1
        self._restore_history()

    def redo(self) -> None:
        if self._hist_at >= len(self._history) - 1:
            self.status.emit("niente da ripetere")
            return
        self._hist_at += 1
        self._restore_history()

    def _restore_history(self) -> None:
        self._params = ReliefParams.from_dict(self._history[self._hist_at])
        if self._params.source.startswith("file:"):
            self._file_path = self._params.source[5:]
        self._sync_all()
        self._update_export_info()
        if self.synchronous:
            self._draft()
            self.regenerate()
        else:
            self._draft_timer.start()
            self._refine_timer.start()

    # ------------------------------------------------------------------ #
    # Actions                                                            #
    # ------------------------------------------------------------------ #
    def reset_params(self) -> None:
        keep = {k: getattr(self._params, k)
                for k in ("source", "variant", "start_s", "resolution_mm")}
        self._params = ReliefParams(**keep)
        self._sync_all()
        self._changed(reframe=True)
        self._commit_now()

    def new_variant(self) -> None:
        """Simulated: another variant. Recordings and files: another
        stretch of the signal."""
        if self._params.source.startswith("sim:"):
            current = self._params.variant
            value = current
            while value == current:
                value = random.randint(1, 9999)
            self._apply({"variant": value}, caption=f"variante {value}")
        else:
            top = max(0.0, self._source_seconds - self._params.field_s)
            start = round(random.uniform(0.0, top), 1) if top > 0 else 0.0
            self._apply({"start_s": start},
                        caption=f"inizio {number(start, 1)} s")

    def apply_preset(self, key: str) -> None:
        for k, caption, _tip, overrides in PRESETS:
            if k == key:
                values = {n: getattr(ReliefParams, n) for n in _PRESET_KEYS}
                values.update(overrides)
                self._apply(values, caption=caption)
                return

    def current_preset(self) -> str | None:
        for k, _c, _t, overrides in PRESETS:
            values = {n: getattr(ReliefParams, n) for n in _PRESET_KEYS}
            values.update(overrides)
            if all(abs(getattr(self._params, n) - v) < 1e-6
                   if isinstance(v, float) else getattr(self._params, n) == v
                   for n, v in values.items()):
                return k
        return None

    def set_params(self, params: ReliefParams) -> None:
        self._params = params.clamped()
        if self._params.source.startswith("file:"):
            self._file_path = self._params.source[5:]
        self._sync_all()
        self._changed(reframe=True)
        self._commit_now()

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
        """A source button: its page, and the last choice of that kind."""
        if mode == self._mode():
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
        meta = next((m for m in self._archive.list()
                     if m.rec_id == rec_id), None)
        if meta is not None and meta.session:
            session_key = f"session:{meta.session}"
            if any(c.key == session_key for c in self._choices):
                key = session_key
        self.show_step(0)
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
        with self._waves_lock:
            self._waves_cache.pop("file:" + path, None)
        self._set_source("file:" + path)

    def _wave_key(self, source: str, variant: int) -> str:
        return source if not source.startswith("sim:") \
            else f"{source}#{variant}"

    def _cached_waves(self):
        with self._waves_lock:
            return self._waves_cache.get(
                self._wave_key(self._params.source, self._params.variant))

    def _waves(self, source: str, variant: int):
        """The waves of a source (cached; simulated ones per variant)."""
        key = self._wave_key(source, variant)
        with self._waves_lock:
            if key in self._waves_cache:
                return self._waves_cache[key]
        if source.startswith("sim:"):
            waves = sources.sim_waves(source, variant)
        elif source.startswith("file:"):
            waves = sources.file_waves(source[5:])
        else:
            waves = sources.archive_waves(self._archive, source)
        with self._waves_lock:
            if len(self._waves_cache) > 6:
                self._waves_cache.clear()
            self._waves_cache[key] = waves
        return waves

    # ------------------------------------------------------------------ #
    # Showing the values                                                 #
    # ------------------------------------------------------------------ #
    def _sync_controls(self) -> None:
        """Every control to the parameters (the one in the hand too: it
        already shows the same value)."""
        p = self._params
        self._loading = True
        try:
            for name, row in self.rows.items():
                if name == "start_s":
                    continue
                row.set_value(getattr(p, name))
            self._start.set_value(p.start_s)
            self._band.setCurrentIndex(max(0, self._band.findData(p.band)))
            self._variant.setValue(p.variant)
        finally:
            self._loading = False
        shape = outline_for(p).points(200)
        self.dial.set_values(p.direction_deg, p.cross_deg, p.fan_deg,
                             p.width_mm, p.length_mm, p.squareness,
                             self.family_names(), shape=shape,
                             shifts=(p.shift_a_mm, p.shift_b_mm),
                             spacing=self._crest_spacing())
        self.section.set_values(length_mm=p.length_mm, mean_mm=p.mean_mm,
                                peaks_mm=p.peaks_mm,
                                valleys_mm=p.valleys_mm, min_mm=p.min_mm,
                                rim_mm=p.rim_mm, fade_mm=p.fade_mm,
                                border_mm=p.border_mm,
                                base_chamfer_mm=effective_chamfer(p))
        fits = True
        if self._report is not None and self.bed() is not None:
            fits = self._report.bed_fit != "no"
        self.plan.set_values(p, self.bed(), fits)
        self._sync_choices()
        self.timeline.set_window(p.start_s, p.field_s)
        self._crests.setText(self._crest_text())
        self.presets.set_current(self.current_preset())

    def _crest_spacing(self) -> float:
        p = self._params
        _c, lo, hi = BANDS[p.band]
        crests = max(1.0, (lo + hi) / 2.0 * p.field_s)
        return max(p.width_mm, p.length_mm) / crests

    def _crest_text(self) -> str:
        p = self._params
        _c, lo, hi = BANDS[p.band]
        crests = max(1.0, (lo + hi) / 2.0 * p.field_s)
        return (f"Circa {crests:.0f} creste per famiglia lungo la lastra, "
                f"una ogni {mm(self._crest_spacing(), 0)} circa.")

    def _sync_choices(self) -> None:
        """The kind and profile buttons, the rows that act (the others are
        hidden, never shown switched off) and the captions that depend on
        other values."""
        p = self._params
        for key, b in self._kind_buttons.items():
            b.setChecked(key == p.outline_kind)
        mode = self.edge_mode()
        for key, b in self._profile_buttons.items():
            b.setChecked(key == mode)
        shown = set(SHAPE_ROWS[p.outline_kind])
        state = {name: name in shown
                 for name in ("squareness", "corner_mm", "sides")}
        state["edge_round_mm"] = mode != "vivo"
        state["edge_drop_mm"] = mode in ("ellittico", "bisello")
        captions = {name: self._caption(name)
                    for name in ("edge_round_mm", "shift_a_mm",
                                 "shift_b_mm")}
        # Only what changed: a new layout at every step of a drag costs.
        if (state, captions) == getattr(self, "_choices_shown", None):
            return
        self._choices_shown = (state, captions)
        for name, on in state.items():
            self._forms[name].setRowVisible(self.rows[name].field, on)
        for name, text in captions.items():
            label = self._forms[name].labelForField(self.rows[name].field)
            if label is not None:
                label.setText(text)

    def _sync_all(self) -> None:
        self._loading = True
        try:
            self._bed.setCurrentIndex(self._bed_index)
            for key, b in self._fmt_buttons.items():
                b.setChecked(key == self._format)
            self._fmt_note.setText(FORMAT_NOTES[self._format])
        finally:
            self._loading = False
        self._sync_source()
        self._sync_controls()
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
                    self.refresh_archive()
                self._select_archive_item()
            else:
                self._file_label.setText(os.path.basename(src[5:]))
        finally:
            self._loading = False

    def _fit_pages(self, index: int) -> None:
        """The source pages take the height of the one shown."""
        for i in range(self._pages.count()):
            policy = (QSizePolicy.Policy.Preferred if i == index
                      else QSizePolicy.Policy.Ignored)
            self._pages.widget(i).setSizePolicy(
                QSizePolicy.Policy.Preferred, policy)
        self._pages.adjustSize()

    def _show_source_info(self, label: str, seconds: float) -> None:
        self._source_label, self._source_seconds = label, seconds
        top = max(0.0, seconds - self._params.field_s)
        self._start.slider.blockSignals(True)
        self._start.slider.setRange(0, max(1, int(top * 10)))
        self._start.slider.blockSignals(False)
        self._start.set_value(min(self._params.start_s, top))
        text = f"{label} · {number(seconds, 0)} s di segnale"
        if seconds < self._params.field_s:
            text += (f" — più corto del campo "
                     f"({number(self._params.field_s, 1)} s): il segnale "
                     "si ripete")
        self._source_info.setText(text)
        if self._mode() == "file":
            self._file_label.setText(label)

    # ------------------------------------------------------------------ #
    # Building                                                           #
    # ------------------------------------------------------------------ #
    def _draft(self) -> None:
        """The model at once, coarse, while a control moves (only when the
        source is already loaded; otherwise the refined build loads it)."""
        waves = self._cached_waves()
        if waves is None:
            return
        p = ReliefParams(**self._params.to_dict())
        try:
            mesh, _key = self._live.build(p, waves, DRAFT)
            section = self._section(self._live, p, waves, DRAFT)
            traces = self._traces(p, waves)
        except Exception:  # noqa: BLE001 - the refined build reports it
            return
        self.view.set_mesh(mesh, self.bed(), reframe=False)
        self.view.dims = self._dims_text(mesh)
        self.view.badge = "bozza"
        self._show_section(*section)
        self.timeline.set_traces(*traces)

    def _show_section(self, s: np.ndarray, z: np.ndarray) -> None:
        """The section, and its end at the outline for the edge detail."""
        self.section.set_section(s, z)
        b = self._params.length_mm / 2.0
        p = self._params.clamped()
        sel = s <= 0.0
        w, h = edge_profile_dims(p)
        self.edge.set_profile(s[sel] + b, z[sel], p.edge_round_mm, w,
                              p.base_chamfer_mm, effective_chamfer(p),
                              profile=p.edge_profile, drop_mm=p.edge_drop_mm,
                              drop_made=h, edge_top=edge_height(p))

    def _section(self, builder: Builder, p: ReliefParams, waves, quality):
        """The model cut along its length (x = 0), with the rounded edge
        and the subdivided surface as the model has them."""
        from sogno_cane.print3d.builder import quality_step
        p = p.clamped()
        b = p.length_mm / 2.0
        near = np.linspace(0.0, min(50.0, b / 2.0), 240)
        s = np.unique(np.concatenate([np.linspace(-b, b, 360),
                                      -b + near, b - near]))
        edge = outline_for(p).edge_distance(np.zeros_like(s), s)
        if p.subdivision > 0:
            net = builder.net(p, waves, quality)
            z = net.evaluate(p, np.zeros_like(s), s)
        else:
            _k, fld = builder.field(p, waves, quality_step(p, quality))
            z = heights_from(p, fld.sample(np.zeros_like(s), s), edge)
        return s, round_edge(p, z, edge)

    def _traces(self, p: ReliefParams, waves) -> tuple:
        lo, hi = BANDS[p.band][1], BANDS[p.band][2]
        out = []
        for fam in (waves.family_a, waves.family_b):
            seg = _segment(fam, waves.rate, p.start_s, p.field_s, (lo, hi))
            tr = seg.sum(axis=1)
            step = max(1, len(tr) // 600)
            out.append(tr[::step])
        return tuple(out)

    def _envelopes(self, p: ReliefParams, waves) -> tuple:
        key = (self._wave_key(p.source, p.variant), p.band)
        if key in self._env_cache:
            return self._env_cache[key]
        lo, hi = BANDS[p.band][1], BANDS[p.band][2]
        out = []
        for fam in (waves.family_a, waves.family_b):
            sig = bandpass(fam, waves.rate, lo, hi).sum(axis=1)
            bins = 240
            n = len(sig) // bins * bins
            if n == 0:
                out.append(np.abs(sig))
                continue
            out.append(np.sqrt((sig[:n].reshape(bins, -1) ** 2).mean(1)))
        result = (out[0], out[1], waves.seconds)
        if len(self._env_cache) > 8:
            self._env_cache.clear()
        self._env_cache[key] = result
        return result

    def regenerate(self) -> None:
        self._refine_timer.stop()
        self._serial += 1
        job = _Job(self._serial, ReliefParams(**self._params.to_dict()),
                   self.bed())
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
            if job.export is not None:
                fld = compute_field(p, waves)
                job.mesh = build_mesh(p, waves, field_=fld)
                job.report = report(job.mesh, job.bed)
                if not job.report.watertight:
                    job.error = ("il modello non ha superato la verifica del "
                                 "solido chiuso: il file non è stato scritto")
                else:
                    path, fmt = job.export
                    job.size = write_model(
                        job.mesh, path, fmt,
                        name=os.path.splitext(os.path.basename(path))[0],
                        params=p.to_dict())
            else:
                job.mesh, key = self._bg.build(p, waves, PREVIEW)
                job.report = self._bg.report(job.mesh, key, job.bed)
                job.section = self._section(self._bg, p, waves, PREVIEW)
                job.envelopes = self._envelopes(p, waves)
                job.traces = self._traces(p, waves)
                job.plan = top_image(job.mesh, 1.2)
                src = (p.source, p.variant)
                if src != self._thumb_source:
                    job.thumbs = self._thumbnails(p, waves)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            job.error = str(exc) or exc.__class__.__name__
        job.seconds = time.perf_counter() - t0

    def _thumbnails(self, p: ReliefParams, waves) -> dict:
        """A picture of each starting point, with this source."""
        out = {}
        builder = Builder(keep=2)
        turn = QTransform().rotate(-90)
        for key, _c, _t, overrides in PRESETS:
            q = ReliefParams(**p.to_dict())
            for n in _PRESET_KEYS:
                setattr(q, n, getattr(ReliefParams, n))
            for n, val in overrides.items():
                setattr(q, n, val)
            q.width_mm, q.length_mm, q.squareness = 180.0, 300.0, 2.0
            q.outline_kind, q.taper = "ellisse", 0.0
            q.resolution_mm = 3.0
            mesh, _k = builder.build(q, waves, DRAFT)
            img = top_image(mesh, 0.6)
            out[key] = img.transformed(turn)
        return out

    def _on_done(self, job: _Job) -> None:
        if job.export is not None:
            self._finish_export(job)
            return
        if job.serial != self._serial:
            return                     # a newer change is on its way
        if job.error:
            self._status.setText(
                f"<span style='color:{ACCENT_PINK}'>Impossibile costruire il "
                f"modello: {_esc(job.error)}</span>")
            self._report_label.setText(self._status.text())
            self.view.set_mesh(None, self.bed())
            self._mesh, self._report = None, None
            return
        self._mesh, self._report = job.mesh, job.report
        self._show_source_info(job.source_label, job.source_seconds)
        reframe = getattr(self, "_reframe_next", False)
        self._reframe_next = False
        self.view.set_mesh(job.mesh, self.bed(), reframe=reframe)
        self.view.dims = self._dims_text(job.mesh)
        self.view.badge = ""
        self.view.update()
        if job.section is not None:
            self._show_section(*job.section)
        if job.envelopes is not None:
            self.timeline.set_signal(*job.envelopes)
        if job.traces is not None:
            self.timeline.set_traces(*job.traces)
        if job.plan is not None:
            self.plan.set_image(job.plan)
            self.dial.set_image(job.plan)
        if job.thumbs:
            self._thumb_source = (job.params.source, job.params.variant)
            for key, img in job.thumbs.items():
                self.presets.tiles[key].set_image(img)
        self._sync_controls()
        self._show_report()

    def _dims_text(self, mesh) -> str:
        sx, sy, sz = np.ptp(mesh.vertices, axis=0)
        return f"{number(sx, 0)} × {number(sy, 0)} × {number(sz, 1)} mm"

    # ------------------------------------------------------------------ #
    # Checks                                                             #
    # ------------------------------------------------------------------ #
    def _show_report(self) -> None:
        r = self._report
        if r is None:
            return
        sx, sy, sz = r.size_mm
        ok = (f"<span style='color:{NEON_LIME}'>✓ Solido chiuso e manifold"
              "</span>" if r.watertight else
              f"<span style='color:{ACCENT_PINK}'>✗ Il solido non supera la "
              "verifica: esportazione bloccata</span>")
        size = (f"{number(sx, 0)} × {number(sy, 0)} × {number(sz, 1)} mm · "
                f"{number(r.volume_cm3, 0)} cm³ · circa "
                f"{number(r.mass_pla_g, 0)} g di PLA")
        bed_line = ""
        bed = r.bed
        if bed is not None:
            bsize = f"{number(bed[0], 0)} × {number(bed[1], 0)} mm"
            if r.bed_fit == "dritto":
                bed_line = f"Entra nel piano {bsize}."
            elif r.bed_fit == "ruotato":
                bed_line = (f"Entra nel piano {bsize} ruotato di "
                            f"{r.bed_angle_deg:.0f}° nello slicer.")
            else:
                bed_line = (f"<span style='color:{ACCENT_PINK}'>Non entra "
                            f"nel piano {bsize} (5 mm di margine per lato): "
                            "ridurre larghezza o lunghezza, o scegliere un "
                            "piano più grande.</span>")
        self._status.setText(" · ".join(x for x in (ok, size) if x)
                             + (("<br>" + bed_line) if bed_line else ""))
        lines = [
            f"Ingombro {size}, a riempimento pieno.",
            f"Spessore minimo {mm(r.thinnest_mm)} · pendenza massima della "
            f"superficie {r.steepest_deg:.0f}° · base piana: nessun "
            "supporto.",
            ok.replace("✓ ", "").replace("✗ ", "")
            + (": lo slicer lo legge senza riparazioni." if r.watertight
               else "."),
        ]
        if bed_line:
            lines.append(bed_line)
        self._report_label.setText("<br>".join(lines))
        fits = r.bed_fit != "no" if bed is not None else True
        self.plan.set_values(self._params, self.bed(), fits)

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
            self._report = self._bg.report(
                self._mesh, self._mesh.info.get("topology"), self.bed()) \
                if self._mesh.info.get("topology") else \
                report(self._mesh, self.bed())
            self.view.set_mesh(self._mesh, self.bed(), reframe=False)
            self._show_report()

    def _on_resolution(self, value: float) -> None:
        self._params.resolution_mm = value
        self._params = self._params.clamped()
        self._update_export_info()
        self._commit_timer.start()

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
        caption = FORMATS[self._format][0]
        text = (f"File {caption}, {mm(self._params.resolution_mm)} di "
                f"risoluzione: {_thousands(tri)} triangoli, "
                f"{prefix}{_megabytes(size)}. Si cambiano nel passo "
                "STAMPA.")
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
        path, _sel = QFileDialog.getSaveFileName(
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
        self._export_btn.setText("ESPORTAZIONE IN CORSO…")
        self._export_info.setText(
            f"Costruzione del modello a {mm(self._params.resolution_mm)} "
            "e verifica completa…")
        job = _Job(0, ReliefParams(**self._params.to_dict()), self.bed(),
                   (path, fmt))
        self._run(job)

    def _finish_export(self, job: _Job) -> None:
        self._busy_export = False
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
        elif src.startswith(("rec:", "session:")) and not any(
                c.key == src for c in sources.archive_choices(self._archive)):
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
                "export_dir": self._export_dir, "file": self._file_path,
                "isolines": self._iso_btn.isChecked()}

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
        self._iso_btn.setChecked(bool(data.get("isolines", False)))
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


__all__ = ["BEDS", "FORMAT_NOTES", "PRESETS", "PrintPanel", "SHAPES",
           "estimate_bytes", "read_params_file"]
