"""The plate's outline.

Three kinds, each fitted exactly to the width and the length:

* ``ellisse``: the superellipse |x/a|^n + |y/b|^n = 1 (n = 2 an ellipse or
  a circle, larger n towards a rectangle with soft corners);
* ``rettangolo``: a rectangle whose corners are circular arcs of a given
  radius (0: sharp corners; half the shorter side: a stadium);
* ``poligono``: a regular polygon of 3 to 12 sides, one vertex at the far
  end, with corners rounded the same way.

Any kind can be tapered: the half-width shrinks linearly towards the far
end (+y) and grows towards the near end, so the plate becomes an egg, a
trapezoid, a shield. The outline is always convex (its convex hull is
taken), so the rings of the top, scaled copies of the outline, never
cross and the distance from the outline is well defined along its normal.

The plain superellipse keeps the closed formulas of ``relief`` (the models
made before the other kinds existed come out identical); the other kinds
are a dense polygon, read by polar angle.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from sogno_cane.print3d.relief import outline, perimeter, radius_ratio

KINDS = ("ellisse", "rettangolo", "poligono")
_DENSE = 4096
_MIN_CORNER = 1.0            # mm: a "sharp" corner is still meshed cleanly


class Outline:
    """A convex outline centred on the origin, half-extents ``a`` and
    ``b`` (the plate is 2a wide and 2b long)."""

    a: float
    b: float
    inner: float                 # least distance from the centre to an edge
    outer: float                 # largest radius
    key: tuple

    def points(self, count: int) -> np.ndarray:
        raise NotImplementedError

    def perimeter(self) -> float:
        raise NotImplementedError

    def ratio(self, x, y) -> np.ndarray:
        """Where points lie between the centre (0) and the outline (1)."""
        raise NotImplementedError

    def edge_distance(self, x, y) -> np.ndarray:
        """Distance from the outline along its normal (0 outside)."""
        raise NotImplementedError

    def at(self, frac: np.ndarray, count: int) -> np.ndarray:
        """Points at fractions of the outline's length (from the +x axis);
        ``count`` is the outline's own point count at this resolution."""
        raise NotImplementedError

    def features(self) -> np.ndarray:
        """Fractions where the outline turns sharply (the corners): every
        ring of the mesh has a point there."""
        return np.zeros(0)

    def inset(self, edge: np.ndarray, support: np.ndarray,
              c: float) -> np.ndarray:
        """Outline points moved ``c`` mm inwards along the normal, as a
        scaled copy of the outline (so the result never crosses itself)."""
        k = np.clip(1.0 - c / np.maximum(support, 1e-6), 0.05, 1.0)
        return edge * k[:, None]


class SuperEllipse(Outline):
    def __init__(self, a: float, b: float, n: float) -> None:
        self.a, self.b, self.n = float(a), float(b), float(n)
        self.inner = min(self.a, self.b)
        self.outer = max(self.a, self.b)
        self.key = ("ellisse", round(self.a, 4), round(self.b, 4),
                    round(self.n, 4))

    def points(self, count: int) -> np.ndarray:
        return outline(self.a, self.b, self.n, count)

    def perimeter(self) -> float:
        return perimeter(self.a, self.b, self.n)

    def at(self, frac: np.ndarray, count: int) -> np.ndarray:
        edge = self.points(count)
        full = np.arange(count) / count
        return np.stack([np.interp(frac, full, edge[:, 0], period=1.0),
                         np.interp(frac, full, edge[:, 1], period=1.0)],
                        axis=1)

    def ratio(self, x, y) -> np.ndarray:
        return radius_ratio(np.asarray(x), np.asarray(y), self.a, self.b,
                            self.n)

    def edge_distance(self, x, y) -> np.ndarray:
        a, b, n = self.a, self.b, self.n
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rr = radius_ratio(x, y, a, b, n)
        safe = np.maximum(rr, 1e-9)
        qx, qy = x / safe, y / safe                     # on the outline
        gx = np.sign(qx) * np.abs(qx / a) ** (n - 1.0) / a
        gy = np.sign(qy) * np.abs(qy / b) ** (n - 1.0) / b
        norm = np.maximum(np.hypot(gx, gy), 1e-12)
        support = (qx * gx + qy * gy) / norm
        d = (1.0 - rr) * support
        d = np.where(rr < 1e-9, min(a, b), d)
        return np.maximum(d, 0.0)

    def inset(self, edge: np.ndarray, support: np.ndarray,
              c: float) -> np.ndarray:
        k = radius_ratio(edge[:, 0], edge[:, 1], max(self.a - c, 1.0),
                         max(self.b - c, 1.0), self.n)
        return edge / k[:, None]


class Polyline(Outline):
    """A convex outline as a dense polygon, counter-clockwise from the +x
    axis, read by polar angle."""

    def __init__(self, pts: np.ndarray, key: tuple) -> None:
        self.key = key
        self.dense = pts
        self.a = float(np.abs(pts[:, 0]).max())
        self.b = float(np.abs(pts[:, 1]).max())
        closed = np.vstack([pts, pts[:1]])
        seg = np.hypot(*np.diff(closed, axis=0).T)
        self._cum = np.concatenate([[0.0], np.cumsum(seg)])
        self._closed = closed
        ang = np.unwrap(np.arctan2(pts[:, 1], pts[:, 0]))
        self._a0 = float(ang[0])
        self._ang = np.append(ang, ang[0] + 2.0 * math.pi)
        rad = np.hypot(pts[:, 0], pts[:, 1])
        self._rad = np.append(rad, rad[0])
        sup = _support(pts)
        self._sup = np.append(sup, sup[0])
        self.inner = float(sup.min())
        self.outer = float(rad.max())
        self._features = _corners(pts)

    def features(self) -> np.ndarray:
        return self._features

    def at(self, frac: np.ndarray, count: int) -> np.ndarray:
        target = (np.asarray(frac) % 1.0) * self._cum[-1]
        return np.stack([np.interp(target, self._cum, self._closed[:, 0]),
                         np.interp(target, self._cum, self._closed[:, 1])],
                        axis=1)

    def points(self, count: int) -> np.ndarray:
        target = np.arange(count) / count * self._cum[-1]
        return np.stack([np.interp(target, self._cum, self._closed[:, 0]),
                         np.interp(target, self._cum, self._closed[:, 1])],
                        axis=1)

    def perimeter(self) -> float:
        return float(self._cum[-1])

    def _polar(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        phi = (np.arctan2(y, x) - self._a0) % (2.0 * math.pi) + self._a0
        return x, y, phi

    def ratio(self, x, y) -> np.ndarray:
        x, y, phi = self._polar(x, y)
        return np.hypot(x, y) / np.interp(phi, self._ang, self._rad)

    def edge_distance(self, x, y) -> np.ndarray:
        x, y, phi = self._polar(x, y)
        rr = np.hypot(x, y) / np.interp(phi, self._ang, self._rad)
        d = (1.0 - rr) * np.interp(phi, self._ang, self._sup)
        d = np.where(rr < 1e-9, self.inner, d)
        return np.maximum(d, 0.0)


def _corners(pts: np.ndarray, sharp_deg: float = 0.6,
             every_deg: float = 6.0) -> np.ndarray:
    """Fractions (of the length) of points every ``every_deg`` of turning
    where the outline turns faster than ``sharp_deg`` per point: the
    corners' arcs, sampled on every ring."""
    n = len(pts)
    d = np.roll(pts, -1, axis=0) - pts
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.degrees((ang - np.roll(ang, 1) + np.pi) % (2 * np.pi) - np.pi)
    sharp = turn > sharp_deg
    if not sharp.any():
        return np.zeros(0)
    cum = np.cumsum(np.where(sharp, turn, 0.0))
    step = np.floor(cum / every_deg)
    pick = sharp & (step != np.roll(step, 1))
    # The ends of every sharp stretch too.
    pick |= sharp & ~np.roll(sharp, 1)
    pick |= sharp & ~np.roll(sharp, -1)
    return np.nonzero(pick)[0] / n


def _support(edge: np.ndarray) -> np.ndarray:
    t = np.roll(edge, -1, axis=0) - np.roll(edge, 1, axis=0)
    nrm = np.stack([t[:, 1], -t[:, 0]], axis=1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return np.maximum((edge * nrm).sum(1), 1e-6)


# ---------------------------------------------------------------------- #
# Building the dense outlines                                            #
# ---------------------------------------------------------------------- #
def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull, counter-clockwise (Andrew's monotone chain)."""
    p = np.unique(np.round(pts, 9), axis=0)
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(seq):
        out: list = []
        for q in seq:
            while len(out) >= 2:
                o, a = out[-2], out[-1]
                if (a[0] - o[0]) * (q[1] - o[1]) \
                        - (a[1] - o[1]) * (q[0] - o[0]) > 1e-12:
                    break
                out.pop()
            out.append(q)
        return out

    lower = half(p)
    upper = half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _resample(poly: np.ndarray, count: int) -> np.ndarray:
    """``count`` points equally spaced along a closed polygon, the first
    on the +x axis."""
    closed = np.vstack([poly, poly[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    # Where the outline crosses the +x axis.
    start = 0.0
    for i in range(len(poly)):
        (x0, y0), (x1, y1) = closed[i], closed[i + 1]
        if y0 <= 0.0 < y1 or (y0 < 0.0 <= y1):
            t = -y0 / (y1 - y0)
            if x0 + t * (x1 - x0) > 0.0:
                start = cum[i] + t * seg[i]
                break
    target = (start + np.arange(count) / count * cum[-1]) % cum[-1]
    return np.stack([np.interp(target, cum, closed[:, 0]),
                     np.interp(target, cum, closed[:, 1])], axis=1)


def _clip(poly: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """The part of a convex polygon where n · p <= d."""
    out = []
    m = len(poly)
    for i in range(m):
        p, q = poly[i], poly[(i + 1) % m]
        fp, fq = n @ p - d, n @ q - d
        if fp <= 0:
            out.append(p)
        if (fp < 0 < fq) or (fq < 0 < fp):
            t = fp / (fp - fq)
            out.append(p + t * (q - p))
    return np.array(out) if out else np.zeros((0, 2))


def _rounded(verts: np.ndarray, radius: float) -> np.ndarray:
    """A convex polygon with its corners rounded: the polygon moved
    ``radius`` inwards, grown again by a disc of that radius."""
    m = len(verts)
    edges = np.roll(verts, -1, axis=0) - verts
    normals = np.stack([edges[:, 1], -edges[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = (normals * verts).sum(1)
    inner = verts.copy()
    for k in range(m):
        inner = _clip(inner, normals[k], offsets[k] - radius)
        if len(inner) == 0:
            break
    if len(inner) == 0:                     # all rounded away: a disc
        inner = np.zeros((1, 2))
    out = []
    for p in inner:
        ang = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
        out.append(p + radius * np.stack([np.cos(ang), np.sin(ang)], 1))
    return _hull(np.concatenate(out))


def _taper(pts: np.ndarray, b: float, taper: float) -> np.ndarray:
    out = pts.copy()
    out[:, 0] *= 1.0 - taper * np.clip(pts[:, 1] / b, -1.0, 1.0)
    return out


def _polygon(kind: str, a: float, b: float, sides: int) -> np.ndarray:
    if kind == "rettangolo":
        return np.array([[a, -b], [a, b], [-a, b], [-a, -b]])
    ang = math.pi / 2.0 + 2.0 * math.pi * np.arange(sides) / sides
    return np.stack([np.cos(ang), np.sin(ang)], axis=1)


def _fit(pts: np.ndarray, a: float, b: float) -> np.ndarray:
    """Scaled and moved so the bounding box is 2a x 2b, centred."""
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2.0
    s = np.array([a, b]) / np.maximum((hi - lo) / 2.0, 1e-9)
    return (pts - c) * s


def _inset_count(verts: np.ndarray, radius: float) -> int:
    edges = np.roll(verts, -1, axis=0) - verts
    normals = np.stack([edges[:, 1], -edges[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = (normals * verts).sum(1)
    inner = verts.copy()
    for k in range(len(verts)):
        inner = _clip(inner, normals[k], offsets[k] - radius)
        if len(inner) == 0:
            return 0
    # Points closer than a micron are one.
    d = np.hypot(*(np.roll(inner, -1, axis=0) - inner).T)
    return int((d > 1e-3).sum())


@lru_cache(maxsize=48)
def _corner_limit(kind: str, a: float, b: float, sides: int,
                  taper: float) -> float:
    """The largest corner radius that keeps every side of the outline (a
    larger one would shorten the plate): at most 98 % of it, and of half
    the shorter side."""
    verts = _fit(_polygon(kind, a, b, sides), a, b)
    verts = _fit(_taper(verts, b, taper), a, b)
    m = len(verts)
    lo, hi = 0.0, min(a, b)
    if _inset_count(verts, hi * 0.98) >= m:
        return 0.98 * hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if _inset_count(verts, mid) >= m:
            lo = mid
        else:
            hi = mid
    return 0.98 * lo


@lru_cache(maxsize=48)
def _dense(kind: str, a: float, b: float, n: float, corner: float,
           sides: int, taper: float) -> np.ndarray:
    if kind == "ellisse":
        pts = outline(a, b, n, _DENSE)
        pts = _fit(_taper(pts, b, taper), a, b)
        return _resample(_hull(pts), _DENSE)
    verts = _fit(_polygon(kind, a, b, sides), a, b)
    verts = _fit(_taper(verts, b, taper), a, b)
    limit = _corner_limit(kind, a, b, sides, taper)
    radius = min(max(corner, _MIN_CORNER), max(limit, _MIN_CORNER))
    # Rounding shrinks the box where a vertex is the extreme: grow the
    # polygon until the rounded outline is a x b again.
    shape = _rounded(verts, radius)
    for _ in range(4):
        lo, hi = shape.min(0), shape.max(0)
        half = (hi - lo) / 2.0
        if abs(half[0] - a) < 1e-3 and abs(half[1] - b) < 1e-3:
            break
        grow = np.array([a, b]) - half
        vlo, vhi = verts.min(0), verts.max(0)
        vhalf = (vhi - vlo) / 2.0
        verts = _fit(verts, vhalf[0] + grow[0], vhalf[1] + grow[1])
        shape = _rounded(verts, radius)
    shape = shape - (shape.min(0) + shape.max(0)) / 2.0
    return _resample(shape, _DENSE)


def make_outline(kind: str, width_mm: float, length_mm: float,
                 squareness: float = 2.0, corner_mm: float = 0.0,
                 sides: int = 6, taper: float = 0.0) -> Outline:
    a, b = width_mm / 2.0, length_mm / 2.0
    if kind not in KINDS:
        kind = "ellisse"
    taper = float(taper)
    if kind == "ellisse" and abs(taper) < 1e-6:
        return SuperEllipse(a, b, squareness)
    key = (kind, round(a, 4), round(b, 4),
           round(squareness, 4) if kind == "ellisse" else 0.0,
           round(corner_mm, 3) if kind != "ellisse" else 0.0,
           int(sides) if kind == "poligono" else 0, round(taper, 4))
    pts = _dense(*key)
    return Polyline(pts, key)


def outline_for(params) -> Outline:
    """The outline of a model's parameters."""
    p = params
    return make_outline(p.outline_kind, p.width_mm, p.length_mm,
                        p.squareness, p.corner_mm, p.sides, p.taper)


def corner_handle(params) -> tuple[np.ndarray, np.ndarray, float] | None:
    """For a rectangle or a polygon: the corner towards +x +y (its sharp
    vertex), the direction from it towards the centre, and how much the
    radius grows for each millimetre the middle of the arc moves inwards
    (1 / (1 / sin(half angle) - 1)). None for the superellipse."""
    p = params
    if p.outline_kind not in ("rettangolo", "poligono"):
        return None
    a, b = p.width_mm / 2.0, p.length_mm / 2.0
    verts = _fit(_polygon(p.outline_kind, a, b, int(p.sides)), a, b)
    verts = _fit(_taper(verts, b, p.taper), a, b)
    i = int(np.argmax(verts[:, 0] / a + verts[:, 1] / b))
    v = verts[i]
    e1 = verts[i - 1] - v
    e2 = verts[(i + 1) % len(verts)] - v
    cosang = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))
    half = 0.5 * math.acos(max(-1.0, min(1.0, cosang)))
    inward = -(e1 / np.linalg.norm(e1) + e2 / np.linalg.norm(e2))
    inward = -inward / max(np.linalg.norm(inward), 1e-9)
    gain = 1.0 / max(1.0 / max(math.sin(half), 1e-3) - 1.0, 1e-3)
    return v, inward, gain


def max_corner(params) -> float:
    """The largest corner radius the plate's size and outline allow."""
    p = params
    if p.outline_kind not in ("rettangolo", "poligono"):
        return 0.98 * min(p.width_mm, p.length_mm) / 2.0
    return _corner_limit(p.outline_kind, round(p.width_mm / 2.0, 4),
                         round(p.length_mm / 2.0, 4),
                         int(p.sides) if p.outline_kind == "poligono" else 0,
                         round(float(p.taper), 4))


__all__ = ["KINDS", "Outline", "Polyline", "SuperEllipse", "corner_handle",
           "make_outline", "max_corner", "outline_for"]
