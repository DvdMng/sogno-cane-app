"""The printable solid: a closed, manifold triangle mesh in millimetres.

The plate stands on a flat base at z = 0 (no supports needed: every point
of the top is held up by the material under it). The top is meshed in
rings from the centre to the outline, each ring with as many points as
its length needs for the chosen resolution, consecutive rings stitched by
a zipper; the outline ring is joined to the base by a vertical wall, and
the base is a fan from its centre. Every edge belongs to exactly two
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
    heights,
    outline,
    perimeter,
)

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
    outline and resolution. The top vertices come first (x, y and their
    distance from the outline), then the base ring and the base centre."""

    x: np.ndarray
    y: np.ndarray
    edge_mm: np.ndarray
    faces: np.ndarray
    top_faces: int
    outline_xy: np.ndarray
    info: dict

    @property
    def n_top(self) -> int:
        return len(self.x)


def build_topology(width_mm: float, length_mm: float, squareness: float,
                   resolution_mm: float) -> Topology:
    res = min(5.0, max(0.25, float(resolution_mm)))
    a, b, n = width_mm / 2.0, length_mm / 2.0, squareness
    count = max(24, int(math.ceil(perimeter(a, b, n) / res)))
    rings = max(2, int(math.ceil(max(a, b) / res)))
    edge = outline(a, b, n, count)                   # unit-fraction ring
    edge_len = np.hypot(edge[:, 0], edge[:, 1])
    frac_full = np.arange(count) / count

    xs = [np.zeros(1)]
    ys = [np.zeros(1)]
    dist = [np.array([min(a, b)])]
    ring_idx: list[np.ndarray] = []
    ring_frac: list[np.ndarray] = []
    start = 1
    for k in range(1, rings + 1):
        rho = k / rings
        m = count if k == rings else max(8, int(round(count * rho)))
        # Alternate rings start half a step later: better triangles.
        frac = (np.arange(m) + (0.5 if (k % 2 and k != rings) else 0.0)) / m
        px = np.interp(frac, frac_full, edge[:, 0], period=1.0)
        py = np.interp(frac, frac_full, edge[:, 1], period=1.0)
        if k == rings:
            px, py = edge[:, 0].copy(), edge[:, 1].copy()
        reach = np.interp(frac, frac_full, edge_len, period=1.0)
        xs.append(px * rho)
        ys.append(py * rho)
        dist.append((1.0 - rho) * reach)
        ring_idx.append(np.arange(start, start + m))
        ring_frac.append(frac)
        start += m
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    d = np.concatenate(dist)
    n_top = len(x)

    tris = []
    first = ring_idx[0]
    tris.append(np.stack([np.zeros(len(first), np.int64), first,
                          np.roll(first, -1)], axis=1))
    for k in range(rings - 1):
        tris.append(_zipper(ring_idx[k], ring_frac[k],
                            ring_idx[k + 1], ring_frac[k + 1]))
    top = np.concatenate(tris)

    # Base: the outline again at z = 0, and its centre.
    rim_top = ring_idx[-1]
    base_ring = np.arange(n_top, n_top + count)
    base_centre = n_top + count
    t_next = np.roll(rim_top, -1)
    b_next = np.roll(base_ring, -1)
    wall = np.concatenate([
        np.stack([base_ring, b_next, t_next], axis=1),
        np.stack([base_ring, t_next, rim_top], axis=1),
    ])
    base = np.stack([np.full(count, base_centre), b_next, base_ring], axis=1)
    faces = np.concatenate([top, wall, base]).astype(np.int64)
    return Topology(x=x, y=y, edge_mm=d, faces=faces, top_faces=len(top),
                    outline_xy=edge,
                    info={"resolution_mm": res, "rings": rings,
                          "outline": count})


def assemble(topo: Topology, z: np.ndarray) -> Mesh:
    """The solid from a topology and the heights of its top vertices."""
    count = len(topo.outline_xy)
    vx = np.concatenate([topo.x, topo.outline_xy[:, 0], [0.0]])
    vy = np.concatenate([topo.y, topo.outline_xy[:, 1], [0.0]])
    vz = np.concatenate([z, np.zeros(count), [0.0]])
    mesh = Mesh(vertices=np.stack([vx, vy, vz], axis=1), faces=topo.faces,
                top_faces=topo.top_faces)
    mesh.info = dict(topo.info)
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
    topo = build_topology(p.width_mm, p.length_mm, p.squareness, res)
    z = heights(p, fld, topo.x, topo.y, topo.edge_mm)
    return assemble(topo, z)


def estimate_triangles(params: ReliefParams,
                       resolution_mm: float | None = None) -> int:
    """The triangle count ``build_mesh`` will give, without building."""
    p = params.clamped()
    res = float(resolution_mm if resolution_mm is not None
                else p.resolution_mm)
    res = min(5.0, max(0.25, res))
    a, b, n = p.width_mm / 2.0, p.length_mm / 2.0, p.squareness
    count = max(24, int(math.ceil(perimeter(a, b, n) / res)))
    rings = max(2, int(math.ceil(max(a, b) / res)))
    ms = [count if k == rings else max(8, int(round(count * k / rings)))
          for k in range(1, rings + 1)]
    return ms[0] + sum(ms[k] + ms[k + 1] for k in range(rings - 1))         + 3 * count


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


__all__ = ["Topology", "assemble", "build_topology", "Mesh", "PLA_DENSITY", "PrintReport", "build_mesh", "edge_check",
           "estimate_triangles",
           "fit_on_bed", "report", "signed_volume"]
