"""Controls of the STAMPA 3D tab that are handled by dragging.

* ``DirectionDial``: the two families of waves as two directions on a
  dial, over the plate's outline; drag a family's handle to turn it (the
  angle between the families changes), drag elsewhere to turn both.
* ``SectionProfile``: the model cut along its length, with the levels
  that shape it (cime, quota media, valli, spessore minimo, bordo) and the
  width of the fade at the edge, each with a handle.
* ``EdgeDetail``: the plate's edge at true proportions, with handles
  for the rounded top edge and the chamfer at the foot.
* ``PlanView``: the plate seen from above on the printer's bed, with
  handles for width, length and the outline (ellipse → rectangle).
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
    """direction_deg and cross_deg (and the fan, shown) as two families of
    wave fronts over the plate. Angles from the width axis (x),
    counter-clockwise; the plate's length is vertical."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.direction = 90.0
        self.cross = 80.0
        self.fan = 20.0
        self.width_mm = 180.0
        self.length_mm = 300.0
        self.squareness = 2.0
        self.names = ("uomo", "cane")
        self._rotate_from = 0.0
        self.setMinimumSize(220, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)
        self.setFixedHeight(236)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt name
        return QSize(260, 236)

    def set_values(self, direction: float, cross: float, fan: float,
                   width: float, length: float, squareness: float,
                   names: tuple[str, str]) -> None:
        self.direction, self.cross, self.fan = direction, cross, fan
        self.width_mm, self.length_mm = width, length
        self.squareness = squareness
        self.names = names
        self.update()

    def _geometry(self):
        side = min(self.width(), self.height()) - 30
        c = QPointF(self.width() / 2.0, self.height() / 2.0)
        return c, side / 2.0

    def family_angles(self) -> tuple[float, float]:
        return (self.direction + self.cross / 2.0,
                self.direction - self.cross / 2.0)

    def _point(self, angle_deg: float, radius: float) -> QPointF:
        c, _r = self._geometry()
        a = math.radians(angle_deg)
        return QPointF(c.x() + radius * math.cos(a),
                       c.y() - radius * math.sin(a))

    def handles(self) -> dict[str, QPointF]:
        _c, r = self._geometry()
        a, b = self.family_angles()
        return {"a": self._point(a, r), "a2": self._point(a + 180, r),
                "b": self._point(b, r), "b2": self._point(b + 180, r)}

    def _mouse_angle(self, pos: QPointF) -> float:
        c, _r = self._geometry()
        return math.degrees(math.atan2(c.y() - pos.y(), pos.x() - c.x()))

    def free_drag(self) -> str | None:
        return "turn"

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        ang = self._mouse_angle(pos)
        if name == "turn":
            if start:
                self._rotate_from = ang - self.direction
                return
            d = (ang - self._rotate_from) % 180.0
            self.direction = round(d, 1)
            self.changed.emit("direction_deg", self.direction)
            return
        a, b = self.family_angles()
        moving_a = name.startswith("a")
        fixed = b if moving_a else a
        diff = ((ang - fixed + 90.0) % 180.0) - 90.0     # (-90, 90]
        if not moving_a:
            diff = -diff
        cross = min(90.0, max(0.0, diff))
        if moving_a:
            new_a, new_b = fixed + cross, fixed
        else:
            new_a, new_b = fixed, fixed - cross
        # Locals: the first report may set the dial again from outside.
        cross = round(cross, 1)
        direction = round(((new_a + new_b) / 2.0) % 180.0, 1)
        self.cross, self.direction = cross, direction
        self.changed.emit("cross_deg", cross)
        self.changed.emit("direction_deg", direction)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c, r = self._geometry()
        # Ring and degree ticks.
        p.setPen(QPen(_colour(BORDER_DIM), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, r, r)
        for deg in range(0, 360, 15):
            inner = r - (7 if deg % 45 == 0 else 4)
            p.drawLine(self._point(deg, inner), self._point(deg, r))
        # The plate, to scale, in the middle.
        scale = 0.62 * r / max(self.width_mm, self.length_mm) * 2.0
        pts = outline(self.width_mm / 2.0, self.length_mm / 2.0,
                      self.squareness, 96)
        poly = QPolygonF([QPointF(c.x() + x * scale, c.y() - y * scale)
                          for x, y in pts])
        p.setPen(QPen(_colour(TEXT_DIM, 0.8), 1.0))
        p.setBrush(_colour(TEXT, 0.05))
        p.drawPolygon(poly)
        # Each family: its fan, its wave fronts (perpendicular to the
        # travel), its handles at both ends.
        a, b = self.family_angles()
        for angle, colour, key, label in ((a, FAMILY_A, "a", self.names[0]),
                                          (b, FAMILY_B, "b", self.names[1])):
            col = QColor(colour)
            if self.fan > 0.5:
                wedge = QPainterPath()
                wedge.moveTo(c)
                rect = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
                for base in (angle, angle + 180):
                    wedge.moveTo(c)
                    wedge.arcTo(rect, base - self.fan / 2.0, self.fan)
                    wedge.closeSubpath()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(_colour(colour, 0.10))
                p.drawPath(wedge)
            rad = math.radians(angle)
            ux, uy = math.cos(rad), -math.sin(rad)        # travel, screen
            vx, vy = -uy, ux                              # along a front
            p.setPen(QPen(_colour(colour, 0.55), 1.2))
            for k in range(-3, 4):
                off = k * r * 0.16
                half = r * 0.30
                cx, cy = c.x() + ux * off, c.y() + uy * off
                p.drawLine(QPointF(cx - vx * half, cy - vy * half),
                           QPointF(cx + vx * half, cy + vy * half))
            p.setPen(QPen(col, 1.6))
            p.drawLine(self._point(angle + 180, r), self._point(angle, r))
            for suffix in ("", "2"):
                name = key + suffix
                hot = self._hot in (key, key + "2") or (
                    self._grab or "").startswith(key)
                _handle(p, self.handles()[name], col, hot)
            # Label by the handle that points up / right.
            tip = self._point(angle if math.sin(rad) >= 0 else angle + 180,
                              r + 2)
            p.setFont(_small_font(self, 8.5, True))
            p.setPen(col)
            p.drawText(QRectF(tip.x() - 60, tip.y() - 22, 120, 16),
                       Qt.AlignmentFlag.AlignCenter, label)
        p.setFont(_small_font(self, 8.0))
        p.setPen(_colour(TEXT_DIM))
        p.drawText(QRectF(0, self.height() - 16, self.width(), 16),
                   Qt.AlignmentFlag.AlignCenter,
                   f"incrocio {self.cross:.0f}° · direzione "
                   f"{self.direction:.0f}°")
        p.end()


# ---------------------------------------------------------------------- #
# Section                                                                #
# ---------------------------------------------------------------------- #
_LEVELS = (
    # name, caption, colour
    ("peaks", "cime", ACCENT_CYAN),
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
        fade_s = -self.length_mm / 2.0 + self.fade_mm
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
            value = round(min(80.0, max(0.0, s)))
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
        # The fade at both ends.
        p.setPen(QPen(_colour(TEXT_DIM, 0.7), 1.0, Qt.PenStyle.DotLine))
        for sign in (-1, 1):
            xs = self._x(sign * (self.length_mm / 2.0 - self.fade_mm))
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
                   Qt.AlignmentFlag.AlignLeft, f"bordo {num(self.rim_mm)} mm")
        _handle(p, hs["fade_mm"], QColor(TEXT_DIM),
                "fade_mm" in (self._hot, self._grab))
        f = hs["fade_mm"]
        p.setPen(_colour(TEXT_DIM))
        p.drawText(QRectF(f.x() + 10, f.y() - 8, 140, 16),
                   Qt.AlignmentFlag.AlignVCenter,
                   f"raccordo {self.fade_mm:.0f} mm")
        p.drawText(QRectF(a.left(), a.bottom() + 14, a.width(), 14),
                   Qt.AlignmentFlag.AlignRight,
                   f"sezione lungo la lunghezza · altezze ingrandite "
                   f"× {num(self.exaggeration(), 1)}")
        p.end()


# ---------------------------------------------------------------------- #
# Edge detail                                                            #
# ---------------------------------------------------------------------- #
class EdgeDetail(_Draggable):
    """The last centimetres of the plate's cut at the outline, at true
    proportions (no vertical enlargement): the rounded top edge, the
    straight wall and the chamfer at the foot, each with its handle."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.u = np.zeros(0)            # distance from the outline, mm
        self.z = np.zeros(0)
        self.round_mm = 0.0             # asked for
        self.round_made = 0.0           # made (limited by the rim)
        self.chamfer_mm = 0.0
        self.chamfer_made = 0.0
        self.setFixedHeight(220)

    def set_profile(self, u, z, round_mm: float, round_made: float,
                    chamfer_mm: float, chamfer_made: float) -> None:
        self.u, self.z = np.asarray(u), np.asarray(z)
        self.round_mm, self.round_made = round_mm, round_made
        self.chamfer_mm, self.chamfer_made = chamfer_mm, chamfer_made
        self.update()

    def span(self) -> float:
        return max(14.0, 3.0 * self.round_made + 6.0)

    def _frame(self):
        top = float(self.z[self.u <= self.span()].max()) if len(self.z) \
            else 10.0
        area = QRectF(16, 10, self.width() - 32, self.height() - 34)
        k = min(area.width() / self.span(), area.height() / max(top, 1.0))
        return area, k

    def _pt(self, u: float, z: float) -> QPointF:
        area, k = self._frame()
        return QPointF(area.right() - u * k, area.bottom() - z * k)

    def _z_at(self, u: float) -> float:
        if not len(self.u):
            return 0.0
        return float(np.interp(u, self.u, self.z))

    def handles(self) -> dict[str, QPointF]:
        r = self.round_made
        return {"edge_round_mm": self._pt(r, self._z_at(r)),
                "base_chamfer_mm": self._pt(self.chamfer_made, 0.0)}

    def _cursor_for(self, name):
        return Qt.CursorShape.SizeHorCursor if name else \
            Qt.CursorShape.ArrowCursor

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        area, k = self._frame()
        u = max(0.0, (area.right() - pos.x()) / k)
        if name == "edge_round_mm":
            value = round(min(15.0, u), 1)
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
        font = _small_font(self, 8.5)
        hs = self.handles()
        for name, colour, text in (
                ("edge_round_mm", ACCENT_CYAN, self._round_label()),
                ("base_chamfer_mm", ACCENT_PINK, self._chamfer_label())):
            hot = name in (self._hot, self._grab)
            _handle(p, hs[name], QColor(colour), hot)
            p.setFont(_small_font(self, 8.5, True) if hot else font)
            p.setPen(QColor(colour))
            row = 0 if name == "edge_round_mm" else 1
            p.drawText(QRectF(4, 8 + 18 * row, 220, 16),
                       Qt.AlignmentFlag.AlignLeft, text)
        # Scale: 5 mm.
        p.setFont(font)
        p.setPen(_colour(TEXT_DIM))
        x0 = area.left()
        y0 = self.height() - 12
        p.drawLine(QPointF(x0, y0), QPointF(x0 + 5.0 * k, y0))
        p.drawText(QRectF(x0 + 5.0 * k + 6, y0 - 8, 200, 16),
                   Qt.AlignmentFlag.AlignVCenter,
                   "5 mm · il bordo in scala reale")
        p.end()

    def _round_label(self) -> str:
        if self.round_made <= 1e-6 and self.round_mm <= 1e-6:
            return "spigolo vivo"
        text = f"arrotondamento {num(self.round_made)} mm"
        if self.round_made < self.round_mm - 0.05:
            text += " (massimo)"
        return text

    def _chamfer_label(self) -> str:
        if self.chamfer_made <= 1e-6:
            return "nessuno smusso"
        return f"smusso {num(self.chamfer_made)} mm"


# ---------------------------------------------------------------------- #
# Plan                                                                   #
# ---------------------------------------------------------------------- #
class PlanView(_Draggable):
    """The plate from above, to scale, on the printer's bed (when one is
    chosen), with the relief as a picture inside the outline."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.width_mm = 180.0
        self.length_mm = 300.0
        self.squareness = 2.0
        self.bed: tuple[float, float] | None = None
        self.fits = True
        self.image: QImage | None = None
        self._span = 320.0
        self.setFixedHeight(250)

    def set_values(self, width: float, length: float, squareness: float,
                   bed, fits: bool) -> None:
        self.width_mm, self.length_mm = width, length
        self.squareness = squareness
        self.bed, self.fits = bed, fits
        if not self._grab:
            self._span = max(width, length,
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

    def handles(self) -> dict[str, QPointF]:
        a, b = self.width_mm / 2.0, self.length_mm / 2.0
        t = 2.0 ** (-1.0 / self.squareness)
        return {"width_mm": self._pt(a, 0.0),
                "length_mm": self._pt(0.0, b),
                "squareness": self._pt(a * t, b * t)}

    def _cursor_for(self, name):
        return {"width_mm": Qt.CursorShape.SizeHorCursor,
                "length_mm": Qt.CursorShape.SizeVerCursor,
                "squareness": Qt.CursorShape.SizeBDiagCursor}.get(
                    name, Qt.CursorShape.ArrowCursor)

    def drag(self, name: str, pos: QPointF, start: bool) -> None:
        c, k = self._centre(), self._scale()
        x = (pos.x() - c.x()) / k
        y = (c.y() - pos.y()) / k
        if name == "width_mm":
            value = float(round(min(400.0, max(30.0, 2.0 * abs(x)))))
            self.width_mm = value
        elif name == "length_mm":
            value = float(round(min(400.0, max(30.0, 2.0 * abs(y)))))
            self.length_mm = value
        else:
            a, b = self.width_mm / 2.0, self.length_mm / 2.0
            t = (abs(x) / a + abs(y) / b) / 2.0
            t = min(2.0 ** (-1.0 / 10.0), max(2.0 ** -0.5, t))
            value = round(math.log(0.5) / math.log(t), 2)
            value = min(10.0, max(2.0, value))
            self.squareness = value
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
        pts = outline(self.width_mm / 2.0, self.length_mm / 2.0,
                      self.squareness, 160)
        poly = QPolygonF([self._pt(x, y) for x, y in pts])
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
        for name, at in self.handles().items():
            _handle(p, at, QColor(ACCENT_CYAN if name != "squareness"
                                  else ACCENT_PINK),
                    name in (self._hot, self._grab))
        if not self.fits and self.bed:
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
