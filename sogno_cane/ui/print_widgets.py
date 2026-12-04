"""Controls of the STAMPA 3D tab that are handled by dragging.

* ``DirectionDial``: the two families of waves on the plate, to scale,
  with their fronts at the crests' spacing: turn a family by the ends of
  its line, move its crests along it by the diamond, open the fan, turn
  both by dragging elsewhere.
* ``SectionProfile``: the model cut along its length, with the levels
  that shape it (creste, quota media, valli, spessore minimo, bordo) and the
  width of the fade at the edge, each with a handle.
* ``EdgeDetail``: the plate's edge at true proportions, with handles
  for the top edge's profile (width, height) and the bevel at the foot.
* ``PlanView``: the plate seen from above on the printer's bed, with
  handles for width, length, corners and taper.
* ``SignalTimeline``: the whole signal and the stretch of it that draws
  the model; drag the stretch to move it, its right edge to widen it.
* ``PresetStrip``: starting points, each with a picture of its relief.
* ``HelpBox``: what the control under the pointer does.

Every control reports while it moves (``changed``) and once when it is
let go (``finished``), so the preview follows the hand and the history
of changes (undo) records one step per gesture.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from sogno_cane.print3d.relief import outline
from sogno_cane.ui.theme import (
    ACCENT_CYAN,
    ACCENT_PINK,
    BG_DEEP,
    BORDER_DIM,
    PANEL_FILL,
    TEXT,
    TEXT_DIM,
)

FAMILY_A = ACCENT_CYAN       # uomo / elettrodi frontali
FAMILY_B = ACCENT_PINK       # cane / elettrodi posteriori
_HANDLE = 6.0                # handle half size, px
_GRAB = 12.0                 # how near the pointer must be to grab, px


def num(v: float, digits: int = 1) -> str:
    return f"{v:.{digits}f}".replace(".", ",")


def _colour(hex_str: str, alpha: float = 1.0) -> QColor:
    c = QColor(hex_str)
    c.setAlphaF(alpha)
    return c


def _small_font(widget: QWidget, size: float = 8.5, bold: bool = False):
    f = QFont(widget.font())
    f.setPointSizeF(size)
    f.setBold(bold)
    f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 104)
    return f


def _handle(p: QPainter, at: QPointF, colour: QColor, hot: bool) -> None:
    p.setPen(QPen(colour, 1.4))
    p.setBrush(QBrush(colour if hot else QColor(BG_DEEP)))
    p.drawRect(QRectF(at.x() - _HANDLE, at.y() - _HANDLE,
                      2 * _HANDLE, 2 * _HANDLE))


class _Draggable(QWidget):
    """Shared hover / grab bookkeeping: subclasses list their handles
    (name -> point) and move them."""

    changed = Signal(str, float)      # parameter name, value
    finished = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self._hot: str | None = None
        self._grab: str | None = None

    def handles(self) -> dict[str, QPointF]:
        return {}

    def _nearest(self, pos: QPointF) -> str | None:
        best, dist = None, _GRAB
        for name, at in self.handles().items():
            d = math.hypot(at.x() - pos.x(), at.y() - pos.y())
            if d <= dist:
                best, dist = name, d
        return best

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        """Move handle ``name`` to ``pos`` (subclasses)."""

    def _cursor_for(self, name: str | None):
        return Qt.CursorShape.OpenHandCursor if name else \
            Qt.CursorShape.ArrowCursor

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt name
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._grab = self._nearest(event.position()) or self.free_drag()
        if self._grab:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.drag(self._grab, event.position(), True)
            self.update()

    def free_drag(self) -> str | None:
        """What a press away from every handle drags (None: nothing)."""
        return None

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt name
        pos = event.position()
        if self._grab:
            self.drag(self._grab, pos, False)
            self.update()
            return
        hot = self._nearest(pos)
        if hot != self._hot:
            self._hot = hot
            self.setCursor(self._cursor_for(hot))
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt name
        if self._grab:
            self._grab = None
            self.setCursor(self._cursor_for(self._hot))
            self.update()
            self.finished.emit()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt name
        if self._hot and not self._grab:
            self._hot = None
            self.update()


# ---------------------------------------------------------------------- #
# Directions                                                             #
# ---------------------------------------------------------------------- #
class DirectionDial(_Draggable):
    """How the two families of waves lie on the plate.

    The plate is drawn to scale with its relief; each family is a line
    through it (its direction of travel) with its wave fronts at the real
    spacing of its crests. Handles:

    * the squares at the ends of a family's line turn that family (the
      angle between the families changes);
    * the diamond on a family's line moves that family's crests along its
      direction (where they fall on the plate); a double click puts it
      back in the middle;
    * the small circle on the edge of the cyan fan opens or closes the fan;
    * a drag anywhere else turns both families together.

    Angles go by whole degrees, by 15° with Shift held; the mouse wheel
    over a handle moves it by one degree (or millimetre), by five with
    Shift. Angles from the width axis (x), counter-clockwise; the plate's
    length is vertical."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.direction = 90.0
        self.cross = 80.0
        self.fan = 20.0
        self.width_mm = 180.0
        self.length_mm = 300.0
        self.squareness = 2.0
        self.shape: np.ndarray | None = None      # outline points, mm
        self.shifts = [0.0, 0.0]
        self.spacing = 0.0                        # crest spacing, mm
        self.image: QImage | None = None
        self.names = ("uomo", "cane")
        self._rotate_from = 0.0
        self._shift_from = (0.0, 0.0)
        self.setMinimumSize(260, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)
        self.setFixedHeight(318)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt name
        return QSize(300, 318)

    def set_values(self, direction: float, cross: float, fan: float,
                   width: float, length: float, squareness: float,
                   names: tuple[str, str], shape: np.ndarray | None = None,
                   shifts: tuple[float, float] = (0.0, 0.0),
                   spacing: float = 0.0) -> None:
        self.direction, self.cross, self.fan = direction, cross, fan
        self.width_mm, self.length_mm = width, length
        self.squareness = squareness
        self.names = names
        self.shape = shape
        self.shifts = [float(shifts[0]), float(shifts[1])]
        self.spacing = float(spacing)
        self.update()

    def set_image(self, image: QImage | None) -> None:
        self.image = image
        self.update()

    # Geometry.
    def _geometry(self):
        side = min(self.width(), self.height() - 22) - 34
        c = QPointF(self.width() / 2.0, (self.height() - 22) / 2.0 + 2)
        return c, side / 2.0

    def _scale(self) -> float:
        """Pixels per mm of the plate inside the ring."""
        _c, r = self._geometry()
        half = math.hypot(self.width_mm, self.length_mm) / 2.0
        return 0.9 * r / max(half, 1.0)

    def family_angles(self) -> tuple[float, float]:
        return (self.direction + self.cross / 2.0,
                self.direction - self.cross / 2.0)

    def _point(self, angle_deg: float, radius: float) -> QPointF:
        c, _r = self._geometry()
        a = math.radians(angle_deg)
        return QPointF(c.x() + radius * math.cos(a),
                       c.y() - radius * math.sin(a))

    def _mm(self, x: float, y: float) -> QPointF:
        c, _r = self._geometry()
        k = self._scale()
        return QPointF(c.x() + x * k, c.y() - y * k)

    def _base(self, index: int) -> float:
        """Where a family's position handle sits at zero, mm along its
        line: the two apart, on opposite sides of the centre."""
        _c, r = self._geometry()
        return (0.3 if index == 0 else -0.3) * r / self._scale()

    def _shift_point(self, index: int) -> QPointF:
        ang = math.radians(self.family_angles()[index])
        d = self.shifts[index] + self._base(index)
        return self._mm(d * math.cos(ang), d * math.sin(ang))

    def handles(self) -> dict[str, QPointF]:
        _c, r = self._geometry()
        a, b = self.family_angles()
        return {"a": self._point(a, r), "a2": self._point(a + 180, r),
                "b": self._point(b, r), "b2": self._point(b + 180, r),
                "sa": self._shift_point(0), "sb": self._shift_point(1),
                "fan": self._point(a + self.fan / 2.0, r * 0.84)}

    def _cursor_for(self, name):
        if name in ("sa", "sb"):
            return Qt.CursorShape.SizeAllCursor
        return super()._cursor_for(name)

    def _mouse_angle(self, pos: QPointF) -> float:
        c, _r = self._geometry()
        return math.degrees(math.atan2(c.y() - pos.y(), pos.x() - c.x()))

    def free_drag(self) -> str | None:
        return "turn"

    @staticmethod
    def _snap(angle: float) -> float:
        coarse = bool(QGuiApplication.keyboardModifiers()
                      & Qt.KeyboardModifier.ShiftModifier)
        step = 15.0 if coarse else 1.0
        return round(angle / step) * step

    def _set_families(self, a: float, b: float) -> None:
        """Both families' angles (lines: modulo 180°) to direction and
        crossing angle, reported."""
        diff = ((a - b + 90.0) % 180.0) - 90.0           # (-90, 90]
        if diff < 0:
            a, b, diff = b, a, -diff
        cross = round(min(90.0, max(0.0, diff)), 1)
        direction = round(((b + cross / 2.0) % 180.0), 1)
        # Locals: the first report may set the dial again from outside.
        self.cross, self.direction = cross, direction
        self.changed.emit("cross_deg", cross)
        self.changed.emit("direction_deg", direction)

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        ang = self._mouse_angle(pos)
        if name == "turn":
            if start:
                self._rotate_from = ang - self.direction
                return
            d = self._snap((ang - self._rotate_from) % 180.0) % 180.0
            self.direction = round(d, 1)
            self.changed.emit("direction_deg", self.direction)
            return
        if name in ("sa", "sb"):
            i = 0 if name == "sa" else 1
            c, _r = self._geometry()
            th = math.radians(self.family_angles()[i])
            k = self._scale()
            along = ((pos.x() - c.x()) * math.cos(th)
                     - (pos.y() - c.y()) * math.sin(th)) / k - self._base(i)
            value = round(min(150.0, max(-150.0, along)) * 2.0) / 2.0
            self.shifts[i] = value
            self.changed.emit("shift_a_mm" if i == 0 else "shift_b_mm",
                              value)
            return
        a, b = self.family_angles()
        if name == "fan":
            diff = abs(((ang - a + 90.0) % 180.0) - 90.0)
            value = float(min(30.0, max(0.0, round(2.0 * diff))))
            self.fan = value
            self.changed.emit("fan_deg", value)
            return
        ang = self._snap(ang)
        if name.startswith("a"):
            self._set_families(ang, b)
        else:
            self._set_families(a, ang)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt name
        name = self._nearest(event.position())
        if name in ("sa", "sb"):
            i = 0 if name == "sa" else 1
            self.shifts[i] = 0.0
            self.changed.emit("shift_a_mm" if i == 0 else "shift_b_mm", 0.0)
            self.finished.emit()
            self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt name
        notches = event.angleDelta().y() / 120.0
        if not notches:
            return
        big = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        step = (5.0 if big else 1.0) * (1 if notches > 0 else -1)
        name = self._nearest(event.position()) or "turn"
        a, b = self.family_angles()
        if name == "turn":
            self.direction = round((self.direction + step) % 180.0, 1)
            self.changed.emit("direction_deg", self.direction)
        elif name in ("sa", "sb"):
            i = 0 if name == "sa" else 1
            value = min(150.0, max(-150.0, self.shifts[i] + step))
            self.shifts[i] = value
            self.changed.emit("shift_a_mm" if i == 0 else "shift_b_mm",
                              value)
        elif name == "fan":
            self.fan = float(min(30.0, max(0.0, self.fan + step)))
            self.changed.emit("fan_deg", self.fan)
        elif name.startswith("a"):
            self._set_families(a + step, b)
        else:
            self._set_families(a, b + step)
        self.finished.emit()
        self.update()
        event.accept()

    # Drawing.
    def _plate(self) -> QPolygonF:
        pts = self.shape
        if pts is None:
            pts = outline(self.width_mm / 2.0, self.length_mm / 2.0,
                          self.squareness, 160)
        return QPolygonF([self._mm(float(x), float(y)) for x, y in pts])

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        c, r = self._geometry()
        k = self._scale()
        # Ring and degree ticks, labelled every 45°.
        p.setPen(QPen(_colour(BORDER_DIM), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, r, r)
        p.setFont(_small_font(self, 7.5))
        for deg in range(0, 360, 15):
            inner = r - (7 if deg % 45 == 0 else 4)
            p.setPen(QPen(_colour(BORDER_DIM), 1.0))
            p.drawLine(self._point(deg, inner), self._point(deg, r))
            if deg % 45 == 0 and deg < 180:
                at = self._point(deg, r - 16)
                p.setPen(_colour(TEXT_DIM, 0.8))
                p.drawText(QRectF(at.x() - 16, at.y() - 7, 32, 14),
                           Qt.AlignmentFlag.AlignCenter, f"{deg}°")
        # The plate, to scale, with its relief.
        poly = self._plate()
        path = QPainterPath()
        path.addPolygon(poly)
        path.closeSubpath()
        if self.image is not None:
            p.save()
            p.setClipPath(path)
            p.setOpacity(0.55)
            p.drawImage(QRectF(self._mm(-self.width_mm / 2,
                                        self.length_mm / 2),
                               self._mm(self.width_mm / 2,
                                        -self.length_mm / 2)), self.image)
            p.restore()
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_colour(TEXT, 0.05))
            p.drawPath(path)
        a, b = self.family_angles()
        hs = self.handles()
        # Each family: its fan, its fronts at the crests' spacing (clipped
        # to the plate), its line and handles.
        for i, (angle, colour, key, label) in enumerate((
                (a, FAMILY_A, "a", self.names[0]),
                (b, FAMILY_B, "b", self.names[1]))):
            col = QColor(colour)
            busy = (self._hot or "").endswith(key) or \
                (self._grab or "").endswith(key) or \
                (self._grab or "").startswith(key)
            if self.fan > 0.5:
                wedge = QPainterPath()
                rect = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
                for base in (angle, angle + 180):
                    wedge.moveTo(c)
                    wedge.arcTo(rect, base - self.fan / 2.0, self.fan)
                    wedge.closeSubpath()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(_colour(colour, 0.08))
                p.drawPath(wedge)
            rad = math.radians(angle)
            ux, uy = math.cos(rad), math.sin(rad)          # travel, mm
            vx, vy = -uy, ux                                # along a front
            p.save()
            p.setClipPath(path)
            half = math.hypot(self.width_mm, self.length_mm) / 2.0
            gap = self.spacing if self.spacing > 0.5 else half / 4.0
            gap = max(gap, 5.0 / k)                         # >= 5 px apart
            d0 = self.shifts[i] + self._base(i)
            n = int(half / gap) + 1
            for j in range(-n, n + 1):
                off = d0 + j * gap
                if abs(off) > half:
                    continue
                # The front through the position handle stands out.
                strong = j == 0
                p.setPen(QPen(_colour(colour, (0.95 if strong else 0.38)
                                      if busy else
                                      (0.75 if strong else 0.26)),
                              1.6 if strong else 1.0))
                cx, cy = ux * off, uy * off
                p.drawLine(self._mm(cx - vx * half, cy - vy * half),
                           self._mm(cx + vx * half, cy + vy * half))
            p.restore()
            p.setPen(QPen(col, 1.6))
            p.drawLine(self._point(angle + 180, r), self._point(angle, r))
            for suffix in ("", "2"):
                name = key + suffix
                hot = name in (self._hot, self._grab)
                _handle(p, hs[name], col, hot)
            # The position handle: a diamond on the line.
            sname = "s" + key
            at = hs[sname]
            hot = sname in (self._hot, self._grab)
            diamond = QPolygonF([QPointF(at.x(), at.y() - 7),
                                 QPointF(at.x() + 7, at.y()),
                                 QPointF(at.x(), at.y() + 7),
                                 QPointF(at.x() - 7, at.y())])
            p.setPen(QPen(col, 1.4))
            p.setBrush(QBrush(col if hot else QColor(BG_DEEP)))
            p.drawPolygon(diamond)
            # Label by the handle that points up / right.
            up = math.sin(rad) >= 0
            tip = self._point(angle if up else angle + 180, r + 4)
            shown = angle % 180.0
            p.setFont(_small_font(self, 8.5, True))
            p.setPen(col)
            p.drawText(QRectF(tip.x() - 70, tip.y() - 22, 140, 16),
                       Qt.AlignmentFlag.AlignCenter,
                       f"{label} {shown:.0f}°")
        # The fan's handle.
        fan_at = hs["fan"]
        hot = "fan" in (self._hot, self._grab)
        p.setPen(QPen(_colour(FAMILY_A, 0.9), 1.2))
        p.setBrush(QBrush(QColor(FAMILY_A) if hot else QColor(BG_DEEP)))
        p.drawEllipse(fan_at, 5.0, 5.0)
        # The values.
        p.setFont(_small_font(self, 8.0))
        p.setPen(_colour(TEXT_DIM))
        text = (f"incrocio {self.cross:.0f}° · direzione media "
                f"{self.direction:.0f}° · ventaglio {self.fan:.0f}°")
        if self._grab in ("sa", "sb") or self._hot in ("sa", "sb"):
            i = 0 if (self._grab or self._hot) == "sa" else 1
            text = (f"posizione {self.names[i]} "
                    f"{num(self.shifts[i])} mm lungo la direzione · "
                    "doppio clic: al centro")
        p.drawText(QRectF(0, self.height() - 18, self.width(), 16),
                   Qt.AlignmentFlag.AlignCenter, text)
        p.end()


# ---------------------------------------------------------------------- #
# Section                                                                #
# ---------------------------------------------------------------------- #
_LEVELS = (
    # name, caption, colour
    ("peaks", "creste", ACCENT_CYAN),
    ("mean_mm", "quota media", TEXT),
    ("valleys", "valli", ACCENT_PINK),
    ("min_mm", "minimo", TEXT_DIM),
)


class SectionProfile(_Draggable):
    """The cut of the model along its length (x = 0). Levels in mm from
    the bed; the vertical scale is enlarged and said."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.s = np.zeros(0)
        self.z = np.zeros(0)
        self.length_mm = 300.0
        self.mean_mm = 13.0
        self.peaks_mm = 6.0
        self.valleys_mm = 5.0
        self.min_mm = 2.0
        self.rim_mm = 4.0
        self.fade_mm = 25.0
        self.border_mm = 0.0
        self.base_chamfer_mm = 0.0
        self._top = 25.0
        self.setMinimumHeight(200)
        self.setFixedHeight(214)

    def set_values(self, **kw) -> None:
        for k, v in kw.items():
            setattr(self, k, v)
        if not self._grab:
            self._top = self._ceiling()
        self.update()

    def set_section(self, s: np.ndarray, z: np.ndarray) -> None:
        self.s, self.z = np.asarray(s), np.asarray(z)
        self.update()

    def _ceiling(self) -> float:
        top = max(self.mean_mm + self.peaks_mm, self.rim_mm, 6.0)
        if len(self.z):
            top = max(top, float(self.z.max()))
        return top * 1.18 + 1.0

    # Plot area and mapping.
    def _area(self) -> QRectF:
        return QRectF(12, 10, self.width() - 12 - 178, self.height() - 38)

    def _x(self, s: float) -> float:
        a = self._area()
        return a.left() + (s / self.length_mm + 0.5) * a.width()

    def _y(self, z: float) -> float:
        a = self._area()
        return a.bottom() - z / self._top * a.height()

    def _z(self, y: float) -> float:
        a = self._area()
        return (a.bottom() - y) / a.height() * self._top

    def exaggeration(self) -> float:
        a = self._area()
        px_per_mm_h = a.width() / max(1.0, self.length_mm)
        px_per_mm_v = a.height() / max(1e-6, self._top)
        return px_per_mm_v / px_per_mm_h

    def level(self, name: str) -> float:
        return {"peaks": self.mean_mm + self.peaks_mm,
                "mean_mm": self.mean_mm,
                "valleys": self.mean_mm - self.valleys_mm,
                "min_mm": self.min_mm,
                "rim_mm": self.rim_mm}[name]

    def handles(self) -> dict[str, QPointF]:
        a = self._area()
        out = {name: QPointF(a.right() + 10, self._y(self.level(name)))
               for name, _c, _col in _LEVELS}
        out["rim_mm"] = QPointF(self._x(-self.length_mm / 2.0),
                                self._y(self.rim_mm))
        fade_s = -self.length_mm / 2.0 + self.border_mm + self.fade_mm
        out["fade_mm"] = QPointF(self._x(fade_s), a.bottom() + 9)
        return out

    def _cursor_for(self, name):
        if name == "fade_mm":
            return Qt.CursorShape.SizeHorCursor
        if name:
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.ArrowCursor

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        if name == "fade_mm":
            a = self._area()
            s = (pos.x() - a.left()) / a.width() * self.length_mm
            value = round(min(80.0, max(0.0, s - self.border_mm)))
            self.fade_mm = value
            self.changed.emit("fade_mm", value)
            return
        z = max(0.0, self._z(pos.y()))
        if name == "peaks":
            value = round(min(25.0, max(0.0, z - self.mean_mm)), 1)
            self.peaks_mm = value
            self.changed.emit("peaks_mm", value)
        elif name == "valleys":
            value = round(min(25.0, max(0.0, self.mean_mm - z)), 1)
            self.valleys_mm = value
            self.changed.emit("valleys_mm", value)
        elif name == "mean_mm":
            value = round(min(40.0, max(3.0, z)), 1)
            self.mean_mm = value
            self.changed.emit("mean_mm", value)
        elif name == "min_mm":
            value = round(min(10.0, max(0.6, z)), 1)
            self.min_mm = value
            self.changed.emit("min_mm", value)
        elif name == "rim_mm":
            value = round(min(30.0, max(1.0, z)), 1)
            self.rim_mm = value
            self.changed.emit("rim_mm", value)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        a = self._area()
        # The bed.
        p.setPen(QPen(_colour(TEXT_DIM, 0.8), 1.0))
        p.drawLine(QPointF(a.left(), a.bottom()), QPointF(a.right(),
                                                          a.bottom()))
        # The cut, filled.
        if len(self.s) > 1:
            c = self.base_chamfer_mm
            poly = QPolygonF()
            poly.append(QPointF(self._x(self.s[0] + c), self._y(0)))
            if c > 0:
                poly.append(QPointF(self._x(self.s[0]), self._y(c)))
            for s, z in zip(self.s, self.z):
                poly.append(QPointF(self._x(s), self._y(z)))
            if c > 0:
                poly.append(QPointF(self._x(self.s[-1]), self._y(c)))
            poly.append(QPointF(self._x(self.s[-1] - c), self._y(0)))
            p.setPen(QPen(_colour(TEXT, 0.9), 1.2))
            p.setBrush(_colour(TEXT, 0.13))
            p.drawPolygon(poly)
        # The border and the transition at both ends.
        p.setPen(QPen(_colour(TEXT_DIM, 0.7), 1.0, Qt.PenStyle.DotLine))
        for sign in (-1, 1):
            for d in {self.border_mm, self.border_mm + self.fade_mm}:
                if d <= 0:
                    continue
                xs = self._x(sign * (self.length_mm / 2.0 - d))
                p.drawLine(QPointF(xs, a.top()), QPointF(xs, a.bottom()))
        # The levels and their handles.
        font = _small_font(self, 8.5)
        bold = _small_font(self, 8.5, True)
        hs = self.handles()
        for name, caption, colour in _LEVELS:
            y = self._y(self.level(name))
            col = QColor(colour)
            style = Qt.PenStyle.SolidLine if name == "mean_mm" else \
                Qt.PenStyle.DashLine
            p.setPen(QPen(_colour(colour, 0.65), 1.0, style))
            p.drawLine(QPointF(a.left(), y), QPointF(a.right() + 4, y))
            hot = name in (self._hot, self._grab)
            _handle(p, hs[name], col, hot)
            value = {"peaks": f"+ {num(self.peaks_mm)} mm",
                     "valleys": f"− {num(self.valleys_mm)} mm",
                     "mean_mm": f"{num(self.mean_mm)} mm",
                     "min_mm": f"{num(self.min_mm)} mm"}[name]
            p.setFont(bold if hot else font)
            p.setPen(col)
            p.drawText(QRectF(a.right() + 22, y - 9, 130, 18),
                       Qt.AlignmentFlag.AlignVCenter, f"{caption} {value}")
        # Rim handle (left end) and fade handle (under the axis).
        rim_col = QColor(TEXT)
        _handle(p, hs["rim_mm"], rim_col, "rim_mm" in (self._hot,
                                                      self._grab))
        p.setFont(font)
        p.setPen(_colour(TEXT, 0.85))
        r = hs["rim_mm"]
        p.drawText(QRectF(r.x() + 10, r.y() - 20, 120, 14),
                   Qt.AlignmentFlag.AlignLeft,
                   f"spessore al bordo {num(self.rim_mm)} mm")
        _handle(p, hs["fade_mm"], QColor(TEXT_DIM),
                "fade_mm" in (self._hot, self._grab))
        f = hs["fade_mm"]
        p.setPen(_colour(TEXT_DIM))
        p.drawText(QRectF(f.x() + 10, f.y() - 8, 140, 16),
                   Qt.AlignmentFlag.AlignVCenter,
                   f"transizione {self.fade_mm:.0f} mm")
        p.drawText(QRectF(a.left(), a.bottom() + 14, a.width(), 14),
                   Qt.AlignmentFlag.AlignRight,
                   f"sezione longitudinale · scala verticale "
                   f"× {num(self.exaggeration(), 1)}")
        p.end()


# ---------------------------------------------------------------------- #
# Edge detail                                                            #
# ---------------------------------------------------------------------- #
class EdgeDetail(_Draggable):
    """The last centimetres of the plate's cut at the outline, at true
    proportions (no vertical enlargement): the profile of the top edge
    (fillet, elliptical fillet or bevel), the straight wall and the bevel
    at the foot, each with its handles: the width of the top profile
    (horizontal), its height (vertical, for the elliptical fillet and the
    bevel) and the foot's bevel (horizontal)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.u = np.zeros(0)            # distance from the outline, mm
        self.z = np.zeros(0)
        self.profile = "raccordo"
        self.round_mm = 0.0             # asked for
        self.round_made = 0.0           # made (limited by the rim)
        self.drop_mm = 2.0
        self.drop_made = 0.0
        self.chamfer_mm = 0.0
        self.chamfer_made = 0.0
        self.edge_top = 4.0             # the rim before the profile
        self.setFixedHeight(232)

    def set_profile(self, u, z, round_mm: float, round_made: float,
                    chamfer_mm: float, chamfer_made: float,
                    profile: str = "raccordo", drop_mm: float = 0.0,
                    drop_made: float | None = None,
                    edge_top: float | None = None) -> None:
        self.u, self.z = np.asarray(u), np.asarray(z)
        self.round_mm, self.round_made = round_mm, round_made
        self.chamfer_mm, self.chamfer_made = chamfer_mm, chamfer_made
        self.profile = profile
        self.drop_mm = drop_mm
        self.drop_made = round_made if drop_made is None else drop_made
        if edge_top is not None:
            self.edge_top = edge_top
        self.update()

    def span(self) -> float:
        return max(14.0, 1.6 * self.round_made + 6.0)

    def _frame(self):
        top = float(self.z[self.u <= self.span()].max()) if len(self.z) \
            else 10.0
        top = max(top, self.edge_top)
        area = QRectF(16, 46, self.width() - 32, self.height() - 70)
        k = min(area.width() / self.span(), area.height() / max(top, 1.0))
        return area, k

    def _pt(self, u: float, z: float) -> QPointF:
        area, k = self._frame()
        return QPointF(area.right() - u * k, area.bottom() - z * k)

    def _z_at(self, u: float) -> float:
        if not len(self.u):
            return 0.0
        return float(np.interp(u, self.u, self.z))

    def _has_height(self) -> bool:
        return self.profile in ("ellittico", "bisello") and \
            self.round_made > 1e-6

    def handles(self) -> dict[str, QPointF]:
        r = self.round_made
        out = {"edge_round_mm": self._pt(r, self._z_at(r)),
               "base_chamfer_mm": self._pt(self.chamfer_made, 0.0)}
        if self._has_height():
            out["edge_drop_mm"] = self._pt(0.0, self._z_at(0.0))
        return out

    def _cursor_for(self, name):
        if name == "edge_drop_mm":
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.SizeHorCursor if name else \
            Qt.CursorShape.ArrowCursor

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        area, k = self._frame()
        if name == "edge_drop_mm":
            z = (area.bottom() - pos.y()) / k
            value = round(min(15.0, max(0.2, self.edge_top - z)), 1)
            self.changed.emit(name, value)
            return
        u = max(0.0, (area.right() - pos.x()) / k)
        if name == "edge_round_mm":
            value = round(min(25.0, u), 1)
        else:
            value = round(min(3.0, u), 1)
        self.changed.emit(name, value)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area, k = self._frame()
        span = self.span()
        p.setPen(QPen(_colour(TEXT_DIM, 0.8), 1.0))
        p.drawLine(QPointF(area.left(), area.bottom()),
                   QPointF(area.right() + 10, area.bottom()))
        if len(self.u) > 1:
            sel = self.u <= span
            c = self.chamfer_made
            poly = QPolygonF()
            poly.append(self._pt(span, 0.0))
            poly.append(self._pt(c, 0.0))
            if c > 0:
                poly.append(self._pt(0.0, c))
            for u, z in sorted(zip(self.u[sel], self.z[sel])):
                poly.append(self._pt(float(u), float(z)))
            poly.append(self._pt(span, self._z_at(span)))
            p.setPen(QPen(_colour(TEXT, 0.9), 1.2))
            p.setBrush(_colour(TEXT, 0.13))
            p.drawPolygon(QPolygonF(list(reversed(list(poly)))))
        # The sharp edge the profile replaces, dotted.
        if self.round_made > 1e-6:
            p.setPen(QPen(_colour(TEXT_DIM, 0.7), 1.0, Qt.PenStyle.DotLine))
            corner = self._pt(0.0, self.edge_top)
            p.drawLine(self._pt(0.0, self._z_at(0.0)), corner)
            p.drawLine(corner, self._pt(self.round_made, self.edge_top))
        font = _small_font(self, 8.5)
        hs = self.handles()
        rows = [("edge_round_mm", ACCENT_CYAN, self._round_label()),
                ("base_chamfer_mm", ACCENT_PINK, self._chamfer_label())]
        for row, (name, colour, text) in enumerate(rows):
            hot = name in (self._hot, self._grab) or (
                name == "edge_round_mm"
                and "edge_drop_mm" in (self._hot, self._grab))
            p.setFont(_small_font(self, 8.5, True) if hot else font)
            p.setPen(QColor(colour))
            p.drawText(QRectF(4, 6 + 18 * row, self.width() - 8, 16),
                       Qt.AlignmentFlag.AlignLeft, text)
        for name, at in hs.items():
            colour = ACCENT_PINK if name == "base_chamfer_mm" else ACCENT_CYAN
            hot = name in (self._hot, self._grab)
            if name == "edge_drop_mm":
                p.setPen(QPen(QColor(colour), 1.4))
                p.setBrush(QBrush(QColor(colour) if hot else QColor(BG_DEEP)))
                p.drawEllipse(at, 5.5, 5.5)
            else:
                _handle(p, at, QColor(colour), hot)
        # Scale: 5 mm.
        p.setFont(font)
        p.setPen(_colour(TEXT_DIM))
        x0 = area.left()
        y0 = self.height() - 12
        p.drawLine(QPointF(x0, y0), QPointF(x0 + 5.0 * k, y0))
        p.drawText(QRectF(x0 + 5.0 * k + 6, y0 - 8, 260, 16),
                   Qt.AlignmentFlag.AlignVCenter,
                   "5 mm · sezione del bordo in scala 1:1")
        p.end()

    def _round_label(self) -> str:
        if self.round_made <= 1e-6:
            return "bordo superiore: spigolo vivo"
        w, h = num(self.round_made), num(self.drop_made)
        if self.profile == "ellittico":
            text = f"raccordo ellittico {w} × {h} mm"
        elif self.profile == "bisello":
            text = f"faccia inclinata {w} × {h} mm"
        else:
            text = f"raccordo R {w} mm"
        limited = self.round_made < self.round_mm - 0.05 or (
            self._has_height() and self.drop_made < self.drop_mm - 0.05)
        if limited:
            text += " (limite dello spessore al bordo)"
        return text

    def _chamfer_label(self) -> str:
        if self.chamfer_made <= 1e-6:
            return "base: spigolo vivo"
        return f"rientro alla base {num(self.chamfer_made)} mm a 45°"


# ---------------------------------------------------------------------- #
# Plan                                                                   #
# ---------------------------------------------------------------------- #
class PlanView(_Draggable):
    """The plate from above, to scale, on the printer's bed (when one is
    chosen), with the relief as a picture inside the outline. Handles:
    width and length (cyan), the outline's corners (pink: the
    superellipse's exponent, or the corner radius of a rectangle or a
    polygon) and the taper (white, at the far end)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        from sogno_cane.print3d.relief import ReliefParams
        self.params = ReliefParams()
        self.width_mm = 180.0
        self.length_mm = 300.0
        self.squareness = 2.0
        self.pts = outline(90.0, 150.0, 2.0, 240)
        self.bed: tuple[float, float] | None = None
        self.fits = True
        self.image: QImage | None = None
        self._span = 320.0
        self._from = None
        self.setFixedHeight(240)

    def set_values(self, params, bed, fits: bool) -> None:
        from sogno_cane.print3d.shape import outline_for
        self.params = params
        self.width_mm, self.length_mm = params.width_mm, params.length_mm
        self.squareness = params.squareness
        self.pts = outline_for(params).points(240)
        self.bed, self.fits = bed, fits
        if not self._grab:
            self._span = max(self.width_mm, self.length_mm,
                             *(bed if bed else (0.0, 0.0))) * 1.12
        self.update()

    def set_image(self, image: QImage | None) -> None:
        self.image = image
        self.update()

    def _scale(self) -> float:
        return min(self.width() - 60, self.height() - 40) / self._span

    def _centre(self) -> QPointF:
        return QPointF(self.width() / 2.0, self.height() / 2.0 - 4)

    def _pt(self, x: float, y: float) -> QPointF:
        c, k = self._centre(), self._scale()
        return QPointF(c.x() + x * k, c.y() - y * k)

    def _shape_handle(self) -> str:
        return "squareness" if self.params.outline_kind == "ellisse" \
            else "corner_mm"

    def handles(self) -> dict[str, QPointF]:
        pts = self.pts
        a, b = self.width_mm / 2.0, self.length_mm / 2.0
        # On a flat side, the middle of it.
        xr = pts[pts[:, 0] >= pts[:, 0].max() - 0.05]
        right = xr[np.argmin(np.abs(xr[:, 1]))]
        yt = pts[pts[:, 1] >= pts[:, 1].max() - 0.05]
        top = yt[np.argmin(np.abs(yt[:, 0]))]
        corner = pts[np.argmax(pts[:, 0] / a + pts[:, 1] / b)]
        # The taper's handle: on the right side, near the far end.
        side = pts[pts[:, 0] > 0]
        far = side[np.argmin(np.abs(side[:, 1] - 0.8 * b))]
        return {"width_mm": self._pt(float(right[0]), float(right[1])),
                "length_mm": self._pt(float(top[0]), float(top[1])),
                self._shape_handle(): self._pt(float(corner[0]),
                                               float(corner[1])),
                "taper": self._pt(float(far[0]), float(far[1]))}

    def _cursor_for(self, name):
        return {"width_mm": Qt.CursorShape.SizeHorCursor,
                "length_mm": Qt.CursorShape.SizeVerCursor,
                "taper": Qt.CursorShape.SizeHorCursor,
                "squareness": Qt.CursorShape.SizeBDiagCursor,
                "corner_mm": Qt.CursorShape.SizeBDiagCursor}.get(
                    name, Qt.CursorShape.ArrowCursor)

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        from sogno_cane.print3d.shape import corner_handle, max_corner
        c, k = self._centre(), self._scale()
        x = (pos.x() - c.x()) / k
        y = (c.y() - pos.y()) / k
        p = self.params
        if start:
            self._from = (x, y, p.corner_mm, p.taper)
        x0, y0, corner0, taper0 = self._from
        if name == "width_mm":
            value = float(round(min(400.0, max(30.0, 2.0 * abs(x)))))
            self.width_mm = value
        elif name == "length_mm":
            value = float(round(min(400.0, max(30.0, 2.0 * abs(y)))))
            self.length_mm = value
        elif name == "squareness":
            a, b = self.width_mm / 2.0, self.length_mm / 2.0
            t = (abs(x) / a + abs(y) / b) / 2.0
            t = min(2.0 ** (-1.0 / 10.0), max(2.0 ** -0.5, t))
            value = round(math.log(0.5) / math.log(t), 2)
            value = min(10.0, max(2.0, value))
            self.squareness = value
        elif name == "corner_mm":
            info = corner_handle(p)
            if info is None:
                return
            _v, inward, gain = info
            moved = (x - x0) * inward[0] + (y - y0) * inward[1]
            value = corner0 + moved * gain
            value = round(min(max_corner(p), max(0.0, value)) * 2.0) / 2.0
        else:                                   # taper
            b = self.length_mm / 2.0
            a = self.width_mm / 2.0
            value = taper0 + (x0 - x) / max(0.8 * a, 1.0)
            value = round(min(0.5, max(-0.5, value)), 2)
        self.changed.emit(name, value)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        font = _small_font(self, 8.5)
        if self.bed:
            bw, bh = self.bed
            tl, br = self._pt(-bw / 2, bh / 2), self._pt(bw / 2, -bh / 2)
            rect = QRectF(tl, br)
            p.setPen(QPen(_colour(TEXT_DIM, 0.9), 1.0, Qt.PenStyle.DashLine))
            p.setBrush(_colour(TEXT, 0.03))
            p.drawRect(rect)
            p.setFont(font)
            p.setPen(_colour(TEXT_DIM))
            p.drawText(QRectF(rect.left() + 4, rect.top() + 2, 200, 14),
                       Qt.AlignmentFlag.AlignLeft,
                       f"piano {bw:.0f} × {bh:.0f} mm")
        poly = QPolygonF([self._pt(float(x), float(y)) for x, y in self.pts])
        path = QPainterPath()
        path.addPolygon(poly)
        path.closeSubpath()
        if self.image is not None and not self._grab:
            p.save()
            p.setClipPath(path)
            target = QRectF(self._pt(-self.width_mm / 2, self.length_mm / 2),
                            self._pt(self.width_mm / 2, -self.length_mm / 2))
            p.drawImage(target, self.image)
            p.restore()
        else:
            p.setBrush(_colour(TEXT, 0.10))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPath(path)
        edge = QColor(TEXT if self.fits else ACCENT_PINK)
        p.setPen(QPen(edge, 1.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        # Dimensions.
        p.setFont(font)
        p.setPen(_colour(TEXT, 0.9))
        bottom = self._pt(0, -self.length_mm / 2)
        p.drawText(QRectF(bottom.x() - 80, bottom.y() + 4, 160, 14),
                   Qt.AlignmentFlag.AlignCenter,
                   f"larghezza {self.width_mm:.0f} mm")
        side = self._pt(-self.width_mm / 2, 0)
        p.save()
        p.translate(side.x() - 8, side.y())
        p.rotate(-90)
        p.drawText(QRectF(-80, -14, 160, 14), Qt.AlignmentFlag.AlignCenter,
                   f"lunghezza {self.length_mm:.0f} mm")
        p.restore()
        colours = {"width_mm": ACCENT_CYAN, "length_mm": ACCENT_CYAN,
                   "squareness": ACCENT_PINK, "corner_mm": ACCENT_PINK,
                   "taper": TEXT}
        for name, at in self.handles().items():
            _handle(p, at, QColor(colours[name]),
                    name in (self._hot, self._grab))
        # What the handle under the pointer does.
        tips = {"width_mm": "larghezza", "length_mm": "lunghezza",
                "squareness": "contorno: dall'ellisse al rettangolo",
                "corner_mm": "raggio degli angoli",
                "taper": "rastremazione verso l'estremità superiore"}
        name = self._grab or self._hot
        p.setPen(_colour(TEXT_DIM))
        if name in tips:
            p.drawText(QRectF(0, self.height() - 16, self.width(), 16),
                       Qt.AlignmentFlag.AlignCenter, tips[name])
        elif not self.fits and self.bed:
            p.setPen(QColor(ACCENT_PINK))
            p.drawText(QRectF(0, self.height() - 16, self.width(), 16),
                       Qt.AlignmentFlag.AlignCenter,
                       "non entra nel piano scelto")
        p.end()


# ---------------------------------------------------------------------- #
# Signal                                                                 #
# ---------------------------------------------------------------------- #
class SignalTimeline(_Draggable):
    """Top row: the whole signal (both families' envelopes); the stretch
    that draws the model is the bright window. Bottom: that stretch, as
    the waves that become ridges."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.env_a = np.zeros(0)
        self.env_b = np.zeros(0)
        self.total_s = 90.0
        self.start_s = 10.0
        self.field_s = 3.0
        self.trace_a = np.zeros(0)
        self.trace_b = np.zeros(0)
        self._grab_off = 0.0
        self.setFixedHeight(150)

    def set_signal(self, env_a, env_b, total_s: float) -> None:
        self.env_a, self.env_b = np.asarray(env_a), np.asarray(env_b)
        self.total_s = max(0.1, float(total_s))
        self.update()

    def set_window(self, start_s: float, field_s: float) -> None:
        self.start_s, self.field_s = start_s, field_s
        self.update()

    def set_traces(self, a, b) -> None:
        self.trace_a, self.trace_b = np.asarray(a), np.asarray(b)
        self.update()

    def _strip(self) -> QRectF:
        return QRectF(8, 6, self.width() - 16, 44)

    def _detail(self) -> QRectF:
        return QRectF(8, 64, self.width() - 16, self.height() - 86)

    def _tx(self, t: float) -> float:
        s = self._strip()
        return s.left() + t / self.total_s * s.width()

    def _window(self) -> QRectF:
        s = self._strip()
        x0 = self._tx(self.start_s)
        x1 = self._tx(min(self.total_s, self.start_s + self.field_s))
        return QRectF(x0, s.top(), max(3.0, x1 - x0), s.height())

    def handles(self) -> dict[str, QPointF]:
        w = self._window()
        return {"field_s": QPointF(w.right(), w.center().y())}

    def _cursor_for(self, name):
        return Qt.CursorShape.SizeHorCursor if name else \
            Qt.CursorShape.ArrowCursor

    def _nearest(self, pos: QPointF) -> str | None:
        """The window's right edge widens it (a narrow band, so that a
        narrow window can still be moved by its body)."""
        edge = self.handles()["field_s"]
        strip = self._strip()
        if abs(pos.x() - edge.x()) <= 5.0 and                 strip.top() - 6 <= pos.y() <= strip.bottom() + 6:
            return "field_s"
        return None

    def free_drag(self) -> str | None:
        return "start_s"

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        s = self._strip()
        t = (pos.x() - s.left()) / s.width() * self.total_s
        if name == "field_s":
            value = round(min(20.0, max(0.3, t - self.start_s)), 1)
            self.field_s = value
            self.changed.emit("field_s", value)
            return
        if start:
            inside = self._window().contains(pos)
            self._grab_off = (t - self.start_s) if inside \
                else self.field_s / 2.0
        top = max(0.0, self.total_s - self.field_s)
        value = round(min(top, max(0.0, t - self._grab_off)), 1)
        self.start_s = value
        self.changed.emit("start_s", value)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        s = self._strip()
        p.setPen(QPen(_colour(BORDER_DIM), 1.0))
        p.setBrush(_colour(PANEL_FILL, 0.6))
        p.drawRect(s)
        mid = s.center().y()
        for env, colour, sign in ((self.env_a, FAMILY_A, -1),
                                  (self.env_b, FAMILY_B, 1)):
            if len(env) < 2:
                continue
            top = float(env.max()) or 1.0
            p.setPen(QPen(_colour(colour, 0.55), 1.0))
            n = len(env)
            for i in range(n):
                x = s.left() + (i + 0.5) / n * s.width()
                h = env[i] / top * (s.height() / 2.0 - 3)
                p.drawLine(QPointF(x, mid), QPointF(x, mid + sign * h))
        w = self._window()
        p.setPen(QPen(QColor(TEXT), 1.2))
        p.setBrush(_colour(TEXT, 0.16))
        p.drawRect(w)
        _handle(p, self.handles()["field_s"], QColor(TEXT),
                "field_s" in (self._hot, self._grab))
        p.setFont(_small_font(self, 8.0))
        p.setPen(_colour(TEXT_DIM))
        p.drawText(QRectF(s.left(), s.bottom() + 1, s.width(), 13),
                   Qt.AlignmentFlag.AlignLeft,
                   f"segnale intero: {num(self.total_s, 0)} s")
        p.drawText(QRectF(s.left(), s.bottom() + 1, s.width(), 13),
                   Qt.AlignmentFlag.AlignRight,
                   f"finestra: da {num(self.start_s)} s, "
                   f"{num(self.field_s)} s")
        d = self._detail()
        p.setPen(QPen(_colour(BORDER_DIM), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(d)
        for trace, colour, row in ((self.trace_a, FAMILY_A, 0),
                                   (self.trace_b, FAMILY_B, 1)):
            if len(trace) < 2:
                continue
            h = d.height() / 2.0
            cy = d.top() + h * (row + 0.5)
            amp = float(np.abs(trace).max()) or 1.0
            poly = QPolygonF([
                QPointF(d.left() + i / (len(trace) - 1) * d.width(),
                        cy - v / amp * (h / 2.0 - 2))
                for i, v in enumerate(trace)])
            p.setPen(QPen(QColor(colour), 1.1))
            p.drawPolyline(poly)
        p.setPen(_colour(TEXT_DIM))
        p.drawText(QRectF(d.left(), d.bottom() + 1, d.width(), 13),
                   Qt.AlignmentFlag.AlignLeft,
                   "le onde della finestra, filtrate nella banda scelta")
        p.end()


# ---------------------------------------------------------------------- #
# Starting points                                                        #
# ---------------------------------------------------------------------- #
class PresetTile(QWidget):
    clicked = Signal(str)

    def __init__(self, key: str, caption: str, tip: str,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.key = key
        self.caption = caption
        self.image: QImage | None = None
        self._hover = False
        self.current = False
        self.setToolTip(tip)
        self.setFixedSize(128, 96)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_image(self, image: QImage | None) -> None:
        self.image = image
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt name
        self._hover = True
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt name
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt name
        if event.button() == Qt.MouseButton.LeftButton and \
                self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.key)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        border = QColor(ACCENT_PINK if self.current else
                        (ACCENT_CYAN if self._hover else BORDER_DIM))
        p.setPen(QPen(border, 1.0))
        p.setBrush(_colour(PANEL_FILL, 0.9))
        p.drawRect(r)
        pic = QRectF(4, 4, self.width() - 8, self.height() - 26)
        if self.image is not None:
            img = self.image.scaled(int(pic.width()), int(pic.height()),
                                    Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
            p.drawImage(QPointF(pic.center().x() - img.width() / 2,
                                pic.center().y() - img.height() / 2), img)
        p.setFont(_small_font(self, 8.5, self.current))
        p.setPen(QColor(TEXT if (self._hover or self.current) else TEXT_DIM))
        p.drawText(QRectF(2, self.height() - 21, self.width() - 4, 18),
                   Qt.AlignmentFlag.AlignCenter, self.caption)
        p.end()


class PresetStrip(QWidget):
    chosen = Signal(str)

    def __init__(self, presets, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.tiles: dict[str, PresetTile] = {}
        for key, caption, tip in presets:
            t = PresetTile(key, caption, tip)
            t.clicked.connect(self.chosen)
            row.addWidget(t)
            self.tiles[key] = t
        row.addStretch(1)

    def set_current(self, key: str | None) -> None:
        for k, t in self.tiles.items():
            t.current = k == key
            t.update()


# ---------------------------------------------------------------------- #
# Help                                                                   #
# ---------------------------------------------------------------------- #
class HelpBox(QWidget):
    """A fixed box that explains the control under the pointer, and
    otherwise what the current step is for."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(2)
        self.title = QLabel()
        self.title.setStyleSheet(f"color: {ACCENT_CYAN}; font-weight: 700;"
                                 " letter-spacing: 1px;")
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setStyleSheet(f"color: {TEXT};")
        v.addWidget(self.title)
        v.addWidget(self.text, 1)
        self.setObjectName("HelpBox")
        self.setStyleSheet(f"#HelpBox {{ border: 1px solid {BORDER_DIM};"
                           f" background: rgba(91, 233, 255, 10); }}")
        self.setFixedHeight(118)
        self._default = ("", "")
        self._sources: dict[QObject, tuple[str, str]] = {}

    def set_default(self, title: str, text: str) -> None:
        self._default = (title, text)
        self.show_text(title, text)

    def show_text(self, title: str, text: str) -> None:
        self.title.setText(title.upper())
        self.text.setText(text)

    def watch(self, widget: QWidget, title: str, text: str) -> None:
        """Explain ``widget`` (and its children) while the pointer is on
        it."""
        self._sources[widget] = (title, text)
        widget.installEventFilter(self)
        for child in widget.findChildren(QWidget):
            self._sources.setdefault(child, (title, text))
            child.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt name
        kind = event.type()
        if kind == QEvent.Type.Enter and obj in self._sources:
            self.show_text(*self._sources[obj])
        elif kind == QEvent.Type.Leave and obj in self._sources:
            self.show_text(*self._default)
        return False


__all__ = ["DirectionDial", "EdgeDetail", "FAMILY_A", "FAMILY_B", "HelpBox",
           "PlanView",
           "PresetStrip", "PresetTile", "SectionProfile", "SignalTimeline"]
