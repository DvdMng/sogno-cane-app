"""The printable solid: a closed, manifold triangle mesh in millimetres.

The plate stands on a flat base at z = 0 (no supports needed: every point
of the top is held up by the material under it). The top is meshed in
rings from the centre to the outline, each ring with as many points as
its length needs for the chosen resolution, consecutive rings stitched by
a zipper; the outline ring is joined to the base by a vertical wall (with a 45°
chamfer at its foot, if asked), and the base is a fan from its centre.
With subdivision, the top follows the limit surface of a regular control
net (Catmull-Clark on a regular grid: the uniform bicubic B-spline), so
the surface is the same at every resolution. Every edge belongs to exactly two
triangles, all wound counter-clockwise seen from outside, so slicers read
it as a solid without repair.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sogno_cane.print3d.relief import (
    Field,
    ReliefParams,
    Waves,
    compute_field,
    effective_chamfer,
    effective_round,
    heights_from,
    _gaussian,
    round_edge,
)
from sogno_cane.print3d.shape import Outline, SuperEllipse, outline_for

PLA_DENSITY = 1.24           # g / cm3


@dataclass
class Mesh:
    vertices: np.ndarray     # (n, 3) float64, mm
    faces: np.ndarray        # (m, 3) int64, counter-clockwise from outside
    top_faces: int = 0       # the first top_faces faces are the top surface
    info: dict = field(default_factory=dict)

    @property
    def triangle_count(self) -> int:
        return int(len(self.faces))


def _zipper(inner: np.ndarray, fi: np.ndarray, outer: np.ndarray,
            fo: np.ndarray) -> np.ndarray:
    """Triangles between two closed rings, given the vertex indices and
    their fractions along the ring (ascending in [0, 1)). Walks both rings
    together, always advancing the one whose next point comes first."""
    ma, mb = len(inner), len(outer)
    nxt_a = np.append(fi[1:], fi[0] + 1.0)
    nxt_b = np.append(fo[1:], fo[0] + 1.0)
    vals = np.concatenate([nxt_a, nxt_b])
    tag = np.concatenate([np.zeros(ma, np.int8), np.ones(mb, np.int8)])
    order = np.lexsort((tag, vals))
    tag = tag[order]
    is_a = tag == 0
    i = np.cumsum(is_a) - is_a              # A steps taken before this one
    j = np.cumsum(~is_a) - (~is_a)          # B steps taken before this one
    a_i = inner[i % ma]
    a_n = inner[(i + 1) % ma]
    b_j = outer[j % mb]
    b_n = outer[(j + 1) % mb]
    tri_a = np.stack([a_i, b_j, a_n], axis=1)
    tri_b = np.stack([a_i, b_j, b_n], axis=1)
    return np.where(is_a[:, None], tri_a, tri_b)


@dataclass
class Topology:
    """The mesh without heights: what depends only on the plate's size,
    outline, resolution and edge shape. The top vertices come first (x, y
    and their distance from the outline), then the wall ring at the
    chamfer's height (with a chamfer), the base ring and the base
    centre."""

    x: np.ndarray
    y: np.ndarray
    edge_mm: np.ndarray
    faces: np.ndarray
    top_faces: int
    outline_xy: np.ndarray          # the top's outline ring, in order
    rim: np.ndarray                 # indices of that ring
    base_xy: np.ndarray             # the base ring (inset by the chamfer)
    chamfer_mm: float
    info: dict

    @property
    def n_top(self) -> int:
        return len(self.x)

    @property
    def wall_faces(self) -> int:
        return len(self.faces) - self.top_faces - len(self.rim)


EDGE_BAND_MAX_RINGS = 40


def _ring_plan(ol: Outline, res: float,
               band_mm: float) -> tuple[int, list[tuple[float, int, bool]]]:
    """The outline's point count and the rings (rho, points, in the band)
    from the centre out. Within ``band_mm`` of the outline the rings are
    closer (a third of the resolution), so a profiled edge is drawn
    smoothly; there every ring is a scaled copy of the outline, point for
    point, so the thin strips between them cannot fold."""
    count = max(24, int(math.ceil(ol.perimeter() / res)))
    rings = max(2, int(math.ceil(ol.outer / res)))
    rhos = [k / rings for k in range(1, rings + 1)]
    start = 2.0
    if band_mm > 0.0:
        band = min(0.5, band_mm / ol.inner)
        fine = max(0.15, res / 3.0) / ol.outer
        k = min(EDGE_BAND_MAX_RINGS, int(math.ceil(band / fine)))
        start = 1.0 - band
        # No coarse ring just inside the band: two rings almost on top of
        # each other make slivers that can fold over.
        coarse = [r for r in rhos if r < start - 0.5 / rings]
        rhos = coarse + [start + band * j / k for j in range(k + 1)]
        rhos = [r for r in rhos if r > 1e-9]
    out = []
    for i, rho in enumerate(rhos):
        last = i == len(rhos) - 1
        in_band = last or rho >= start - 1e-12
        m = count if in_band else max(8, int(round(count * rho)))
        out.append((rho, m, in_band))
    return count, out


def _merge(uniform: np.ndarray, features: np.ndarray, m: int) -> np.ndarray:
    """A ring's fractions: the uniform ones and the outline's corners (so
    every ring has its points where the outline turns sharply)."""
    if len(features) == 0:
        return uniform
    gap = np.abs(uniform[:, None] - features[None, :])
    gap = np.minimum(gap, 1.0 - gap).min(1)
    keep = uniform[gap > 0.35 / m]
    return np.unique(np.concatenate([keep, features]))


def _ring_fractions(ol: Outline, res: float, band_mm: float):
    """(rho, fractions along the outline) of every ring, centre out."""
    count, plan = _ring_plan(ol, res, band_mm)
    feats = ol.features()
    full = _merge(np.arange(count) / count, feats, count)
    out = []
    for k, (rho, m, in_band) in enumerate(plan, start=1):
        if in_band:
            out.append((rho, full))
            continue
        # Alternate rings start half a step later: better triangles.
        frac = (np.arange(m) + (0.5 if k % 2 else 0.0)) / m
        out.append((rho, _merge(frac, feats, m)))
    return count, out


def _support(edge: np.ndarray) -> np.ndarray:
    """Distance from the centre to each outline point's tangent line
    (p · outward normal): how far the outline is along its normal."""
    t = np.roll(edge, -1, axis=0) - np.roll(edge, 1, axis=0)
    nrm = np.stack([t[:, 1], -t[:, 0]], axis=1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return np.maximum((edge * nrm).sum(1), 1e-6)


def _ring_mesh(ol: Outline, res: float, band_mm: float):
    """The top as rings: x, y, distance from the outline, triangles, the
    outline ring's indices and points."""
    count, plan = _ring_fractions(ol, res, band_mm)
    full = plan[-1][1]
    edge = ol.at(full, count)
    reach = _support(edge)
    xs, ys, dist = [np.zeros(1)], [np.zeros(1)], [np.array([ol.inner])]
    ring_idx, ring_frac = [], []
    start = 1
    for k, (rho, frac) in enumerate(plan, start=1):
        m = len(frac)
        if frac is full:
            px, py = edge[:, 0], edge[:, 1]
            h = reach
        else:
            pts = ol.at(frac, count)
            px, py = pts[:, 0], pts[:, 1]
            h = np.interp(frac, full, reach, period=1.0)
        xs.append(px * rho)
        ys.append(py * rho)
        dist.append((1.0 - rho) * h)
        ring_idx.append(np.arange(start, start + m))
        ring_frac.append(frac)
        start += m
    tris = [np.stack([np.zeros(len(ring_idx[0]), np.int64), ring_idx[0],
                      np.roll(ring_idx[0], -1)], axis=1)]
    for k in range(len(plan) - 1):
        tris.append(_zipper(ring_idx[k], ring_frac[k],
                            ring_idx[k + 1], ring_frac[k + 1]))
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(dist),
            np.concatenate(tris).astype(np.int64), ring_idx[-1], len(plan))


def _clamp_res(res: float) -> float:
    return min(5.0, max(0.25, float(res)))


def build_topology(width_mm: float, length_mm: float, squareness: float,
                   resolution_mm: float, band_mm: float = 0.0,
                   chamfer_mm: float = 0.0,
                   shape: Outline | None = None) -> Topology:
    """The mesh for a plate: rings at the resolution (closer within
    ``band_mm`` of the outline), the wall (with a chamfer at its foot)
    and the base. ``shape`` is the outline (default: the superellipse of
    the width, length and squareness)."""
    res = _clamp_res(resolution_mm)
    ol = shape if shape is not None else SuperEllipse(
        width_mm / 2.0, length_mm / 2.0, squareness)
    x, y, d, top, rim, rings = _ring_mesh(ol, res, band_mm)
    n_top = len(x)
    count = len(rim)
    edge = np.stack([x[rim], y[rim]], axis=1)
    c = max(0.0, float(chamfer_mm))
    if c > 1e-6:
        base_xy = ol.inset(edge, _support(edge), c)
    else:
        c = 0.0
        base_xy = edge.copy()
    t_next = np.roll(rim, -1)
    walls = []
    upper = rim
    if c > 0.0:
        mid_ring = np.arange(n_top, n_top + count)
        m_next = np.roll(mid_ring, -1)
        walls += [np.stack([mid_ring, m_next, t_next], axis=1),
                  np.stack([mid_ring, t_next, rim], axis=1)]
        upper, t_next = mid_ring, m_next
        base_start = n_top + count
    else:
        base_start = n_top
    base_ring = np.arange(base_start, base_start + count)
    b_next = np.roll(base_ring, -1)
    base_centre = base_start + count
    walls += [np.stack([base_ring, b_next, t_next], axis=1),
              np.stack([base_ring, t_next, upper], axis=1)]
    base = np.stack([np.full(count, base_centre), b_next, base_ring], axis=1)
    faces = np.concatenate([top] + walls + [base]).astype(np.int64)
    return Topology(x=x, y=y, edge_mm=d, faces=faces, top_faces=len(top),
                    outline_xy=edge, rim=rim, base_xy=base_xy,
                    chamfer_mm=c,
                    info={"resolution_mm": res, "rings": rings,
                          "outline": count})


SUBDIVISION_MM = {1: 1.2, 2: 2.0, 3: 3.0}
"""Control net spacing per subdivision level."""


def net_spacing(levels: int) -> float:
    return SUBDIVISION_MM.get(int(levels), 0.0)


def edge_distance(x: np.ndarray, y: np.ndarray, a: float, b: float,
                  n: float) -> np.ndarray:
    """Distance of points from the superellipse's outline, along its
    normal (0 outside): the gap between the outline and the outline scaled
    down to pass through the point."""
    return SuperEllipse(a, b, n).edge_distance(x, y)


@dataclass
class ControlNet:
    """The relief read on a regular grid of ``h`` mm (the field first
    blurred over about half a cell, so a coarse net does not alias), with
    each node's distance from the outline. The top is the uniform bicubic
    B-spline of the nodes' heights: the limit of Catmull-Clark
    subdivision of a regular net. Its weights are positive and add up to
    one, so every height of the surface lies between heights of the net:
    the minimum thickness holds."""

    r: np.ndarray
    edge: np.ndarray
    x0: float
    y0: float
    h: float

    def weights(self, x: np.ndarray, y: np.ndarray):
        ny, nx = self.r.shape
        u = (np.asarray(x) - self.x0) / self.h
        v = (np.asarray(y) - self.y0) / self.h
        iu = np.clip(np.floor(u).astype(np.int64), 1, nx - 3)
        iv = np.clip(np.floor(v).astype(np.int64), 1, ny - 3)
        tu = np.clip(u - iu, 0.0, 1.0)
        tv = np.clip(v - iv, 0.0, 1.0)
        return iu, iv, _bspline(tu), _bspline(tv)

    def evaluate(self, params: ReliefParams, x: np.ndarray,
                 y: np.ndarray) -> np.ndarray:
        nodes = heights_from(params, self.r, self.edge)
        iu, iv, wu, wv = self.weights(x, y)
        z = np.zeros(len(iu))
        for j in range(4):
            for i in range(4):
                z += wv[j] * wu[i] * nodes[iv - 1 + j, iu - 1 + i]
        return z


def _bspline(t: np.ndarray) -> list[np.ndarray]:
    t2 = t * t
    t3 = t2 * t
    return [(1.0 - t) ** 3 / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0]


def control_net(params: ReliefParams, fld: Field) -> ControlNet:
    p = params
    h = net_spacing(p.subdivision)
    ol = outline_for(p)
    a, b = ol.a, ol.b
    xs = np.arange(-a - 3.0 * h, a + 3.0 * h + 1e-9, h)
    ys = np.arange(-b - 3.0 * h, b + 3.0 * h + 1e-9, h)
    gx, gy = np.meshgrid(xs, ys)
    blurred = Field(r=_gaussian(fld.r, 0.4 * h / fld.step), x0=fld.x0,
                    y0=fld.y0, step=fld.step)
    r = blurred.sample(gx, gy)
    edge = ol.edge_distance(gx, gy)
    return ControlNet(r=r, edge=edge, x0=float(xs[0]), y0=float(ys[0]), h=h)


def edge_band(params: ReliefParams) -> float:
    """How wide the band of closer rings along the outline is: the edge
    profile's width, rounded up to whole millimetres (so a moving control
    rarely changes the mesh)."""
    r = effective_round(params)
    return float(math.ceil(r)) if r > 1e-6 else 0.0


def topology_for(params: ReliefParams, res: float) -> Topology:
    p = params
    return build_topology(p.width_mm, p.length_mm, p.squareness, res,
                          edge_band(p), effective_chamfer(p),
                          shape=outline_for(p))


def top_heights(params: ReliefParams, topo: Topology, fld: Field,
                net: "ControlNet | None" = None,
                r: np.ndarray | None = None) -> np.ndarray:
    """Heights of the top: the relief read from the field (``r``, if
    already read at the vertices), or with subdivision the limit surface
    of its control net; then the rounded edge."""
    p = params
    if p.subdivision > 0:
        net = net if net is not None else control_net(p, fld)
        z = net.evaluate(p, topo.x, topo.y)
    else:
        if r is None:
            r = fld.sample(topo.x, topo.y)
        z = heights_from(p, r, topo.edge_mm)
    return round_edge(p, z, topo.edge_mm)


def assemble(topo: Topology, z: np.ndarray) -> Mesh:
    """The solid from a topology and the heights of its top vertices."""
    count = len(topo.rim)
    parts_xy = [np.stack([topo.x, topo.y], axis=1)]
    parts_z = [z]
    if topo.chamfer_mm > 0.0:
        parts_xy.append(topo.outline_xy)
        parts_z.append(np.full(count, topo.chamfer_mm))
    parts_xy += [topo.base_xy, np.zeros((1, 2))]
    parts_z += [np.zeros(count), [0.0]]
    xy = np.concatenate(parts_xy)
    vz = np.concatenate(parts_z)
    mesh = Mesh(vertices=np.column_stack([xy, vz]), faces=topo.faces,
                top_faces=topo.top_faces)
    mesh.info = dict(topo.info)
    mesh.info["wall_faces"] = topo.wall_faces
    return mesh


def build_mesh(params: ReliefParams, waves: Waves,
               resolution_mm: float | None = None,
               field_: Field | None = None) -> Mesh:
    """The solid for ``params``; ``resolution_mm`` overrides the
    parameters' (a coarser preview with the same field)."""
    p = params.clamped()
    res = float(resolution_mm if resolution_mm is not None
                else p.resolution_mm)
    fld = field_ if field_ is not None else compute_field(p, waves)
    topo = topology_for(p, res)
    return assemble(topo, top_heights(p, topo, fld))


_RING_SIZES: dict = {}


def estimate_triangles(params: ReliefParams,
                       resolution_mm: float | None = None) -> int:
    """The triangle count ``build_mesh`` will give, without building."""
    p = params.clamped()
    res = _clamp_res(resolution_mm if resolution_mm is not None
                     else p.resolution_mm)
    ol = outline_for(p)
    key = (ol.key, round(res, 6), edge_band(p))
    ms = _RING_SIZES.get(key)
    if ms is None:
        _count, plan = _ring_fractions(ol, res, edge_band(p))
        ms = [len(f) for _rho, f in plan]
        if len(_RING_SIZES) > 64:
            _RING_SIZES.clear()
        _RING_SIZES[key] = ms
    count = ms[-1]
    top = ms[0] + sum(ms[k] + ms[k + 1] for k in range(len(ms) - 1))
    walls = 4 if effective_chamfer(p) > 1e-6 else 2
    return top + (walls + 1) * count


# ---------------------------------------------------------------------- #
# Checks for printing                                                    #
# ---------------------------------------------------------------------- #
@dataclass
class PrintReport:
    size_mm: tuple[float, float, float]
    volume_cm3: float
    mass_pla_g: float
    triangles: int
    thinnest_mm: float
    steepest_deg: float
    open_edges: int
    bad_edges: int
    flipped: bool
    degenerate: int                 # triangles of (almost) no area
    folded: int                     # top triangles facing down (a fold)
    bed: tuple[float, float] | None
    bed_fit: str                    # "dritto", "ruotato", "no", ""
    bed_angle_deg: float

    @property
    def watertight(self) -> bool:
        return self.open_edges == 0 and self.bad_edges == 0 \
            and not self.flipped


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def edge_check(faces: np.ndarray) -> tuple[int, int]:
    """(open edges, edges not shared by exactly one pair of opposite
    half-edges). Both 0 for a closed, consistently wound manifold."""
    he = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                         faces[:, [2, 0]]])
    nv = int(faces.max()) + 1
    key = he[:, 0] * nv + he[:, 1]
    rev = he[:, 1] * nv + he[:, 0]
    uniq, counts = np.unique(key, return_counts=True)
    dup = int((counts > 1).sum())               # same direction twice
    found = np.isin(rev, key)
    open_edges = int((~found).sum())
    return open_edges, dup


def fit_on_bed(points: np.ndarray, bed: tuple[float, float],
               margin: float = 5.0) -> tuple[str, float]:
    """Whether the footprint fits the bed: straight, turned (the angle),
    or not at all ("no")."""
    bw, bh = bed[0] - 2 * margin, bed[1] - 2 * margin

    def fits(ang: float) -> bool:
        c, s = math.cos(ang), math.sin(ang)
        rx = points[:, 0] * c - points[:, 1] * s
        ry = points[:, 0] * s + points[:, 1] * c
        w, h = np.ptp(rx), np.ptp(ry)
        return (w <= bw and h <= bh) or (w <= bh and h <= bw)

    if fits(0.0):
        return "dritto", 0.0
    for deg in np.arange(1.0, 90.0, 1.0):
        if fits(math.radians(deg)):
            return "ruotato", float(deg)
    return "no", 0.0


def report(mesh: Mesh, bed: tuple[float, float] | None) -> PrintReport:
    v, f = mesh.vertices, mesh.faces
    size = tuple(float(s) for s in np.ptp(v, axis=0))
    vol = signed_volume(v, f)
    open_edges, bad = edge_check(f)
    every = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    degenerate = int((np.linalg.norm(every, axis=1) < 1e-9).sum())
    top = f[:mesh.top_faces]
    nrm = np.cross(v[top[:, 1]] - v[top[:, 0]], v[top[:, 2]] - v[top[:, 0]])
    length = np.linalg.norm(nrm, axis=1)
    ok = length > 1e-12
    cosz = np.clip(nrm[ok, 2] / length[ok], -1.0, 1.0)
    steep = float(np.degrees(np.arccos(cosz)).max()) if ok.any() else 0.0
    # Seen from above, every top triangle turns counter-clockwise: the top
    # is one sheet over the footprint, without folds, so it cannot cut
    # through itself.
    folded = int((nrm[:, 2] <= 0.0).sum())
    top_ids = np.unique(top)
    thin = float(v[top_ids, 2].min())
    fit, angle = ("", 0.0)
    if bed is not None:
        fit, angle = fit_on_bed(v[:, :2], bed)
    return PrintReport(
        size_mm=size,
        volume_cm3=abs(vol) / 1000.0,
        mass_pla_g=abs(vol) / 1000.0 * PLA_DENSITY,
        triangles=len(f),
        thinnest_mm=thin,
        steepest_deg=steep,
        open_edges=open_edges,
        bad_edges=bad,
        flipped=vol <= 0.0,
        degenerate=degenerate,
        folded=folded,
        bed=bed,
        bed_fit=fit,
        bed_angle_deg=angle,
    )


__all__ = ["ControlNet", "Mesh", "PLA_DENSITY", "PrintReport", "Topology",
           "assemble", "build_mesh", "build_topology", "control_net",
           "edge_distance", "net_spacing",
           "edge_band", "edge_check", "estimate_triangles", "fit_on_bed",
           "report", "signed_volume", "top_heights", "topology_for"]
