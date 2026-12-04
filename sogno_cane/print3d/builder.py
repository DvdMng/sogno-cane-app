"""Models built in stages, each kept while its inputs stay the same.

A change to a control redoes only the stages it touches:

* the heights (creste, valli, quota media, profilo delle creste, bordo,
  cornice, transizione, spessore minimo): a few milliseconds, the field and the mesh are kept;
* the field (sorgente, banda, finestra, direzioni, posizione delle
  famiglie, ventaglio, bilanciamento, curvatura, levigatura): read again on a coarser raster while a
  control is moving (``DRAFT``), at full detail when it stops;
* the topology (contorno, larghezza, lunghezza, angoli, lati,
  rastremazione, profilo del bordo, rientro alla base, risoluzione).

The checks that depend only on the topology (closed, manifold, no folds,
no degenerate triangles) are made once per topology; the rest of the
report (size, volume, thinnest point, steepest slope, bed) is cheap and
made for every mesh. The export does the complete check on the final
mesh anyway.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict

import numpy as np

from sogno_cane.print3d.relief import (
    FIELD_KEYS,
    Field,
    ReliefParams,
    Waves,
    compute_field,
    effective_chamfer,
    raster_step,
)
from sogno_cane.print3d.solid import (
    PLA_DENSITY,
    Mesh,
    PrintReport,
    Topology,
    assemble,
    control_net,
    edge_band,
    edge_check,
    estimate_triangles,
    fit_on_bed,
    signed_volume,
    top_heights,
    topology_for,
)
from sogno_cane.print3d.shape import outline_for

DRAFT = "bozza"
PREVIEW = "anteprima"

_TRIANGLES = {DRAFT: 26000, PREVIEW: 90000}


def _key(params: ReliefParams, names) -> tuple:
    out = []
    for n in names:
        v = getattr(params, n)
        out.append(round(v, 6) if isinstance(v, float) else v)
    return tuple(out)


def quality_resolution(params: ReliefParams, quality: str) -> float:
    """The mesh spacing for a preview quality: about so many triangles,
    never finer than the export's."""
    target = _TRIANGLES[quality]
    res = max(params.resolution_mm, 0.5)
    # Triangles scale with the inverse square of the spacing.
    tri = estimate_triangles(params, res)
    if tri > target:
        res *= math.sqrt(tri / target)
    return round(min(5.0, res), 3)


def quality_step(params: ReliefParams, quality: str) -> float:
    longest = max(params.width_mm, params.length_mm)
    if quality == DRAFT:
        return max(1.0, longest / 240.0)
    return max(raster_step(params), longest / 600.0)


class Builder:
    """Keeps the last fields, topologies and readings. Thread-safe: one
    lock around the caches (a build holds it only while it reads or
    stores)."""

    def __init__(self, keep: int = 4) -> None:
        self._keep = keep
        self._fields: OrderedDict = OrderedDict()
        self._topos: OrderedDict = OrderedDict()
        self._reads: OrderedDict = OrderedDict()
        self._checks: dict = {}
        self._lock = threading.Lock()

    def _get(self, cache: OrderedDict, key):
        with self._lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
        return None

    def _put(self, cache: OrderedDict, key, value) -> None:
        with self._lock:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > self._keep:
                cache.popitem(last=False)

    def field(self, params: ReliefParams, waves: Waves,
              step: float) -> tuple[tuple, Field]:
        key = _key(params, FIELD_KEYS) + (round(step, 4),)
        fld = self._get(self._fields, key)
        if fld is None:
            fld = compute_field(params, waves, step=step)
            self._put(self._fields, key, fld)
        return key, fld

    def topology(self, params: ReliefParams, res: float) -> tuple[tuple,
                                                                  Topology]:
        key = (outline_for(params).key, round(res, 4),
               edge_band(params),
               round(effective_chamfer(params), 4))
        topo = self._get(self._topos, key)
        if topo is None:
            topo = topology_for(params, res)
            self._put(self._topos, key, topo)
        return key, topo

    def net(self, params: ReliefParams, waves: Waves, quality: str):
        """The control net of the subdivided surface (cached)."""
        p = params.clamped()
        fkey, fld = self.field(p, waves, quality_step(p, quality))
        nkey = ("net", fkey, p.subdivision)
        net = self._get(self._reads, nkey)
        if net is None:
            net = control_net(p, fld)
            self._put(self._reads, nkey, net)
        return net

    def build(self, params: ReliefParams, waves: Waves, quality: str = PREVIEW,
              resolution_mm: float | None = None) -> tuple[Mesh, tuple]:
        """The mesh at a preview quality (or at ``resolution_mm`` with the
        full-detail field). Returns the mesh and its topology key."""
        p = params.clamped()
        if resolution_mm is None:
            res = quality_resolution(p, quality)
            step = quality_step(p, quality)
        else:
            res = float(resolution_mm)
            step = raster_step(p)
        fkey, fld = self.field(p, waves, step)
        tkey, topo = self.topology(p, res)
        if p.subdivision > 0:
            nkey = ("net", fkey, p.subdivision)
            net = self._get(self._reads, nkey)
            if net is None:
                net = control_net(p, fld)
                self._put(self._reads, nkey, net)
            z = top_heights(p, topo, fld, net=net)
        else:
            rkey = (fkey, tkey)
            r = self._get(self._reads, rkey)
            if r is None:
                r = fld.sample(topo.x, topo.y)
                self._put(self._reads, rkey, r)
            z = top_heights(p, topo, fld, r=r)
        mesh = assemble(topo, z)
        mesh.info["quality"] = quality if resolution_mm is None else "export"
        mesh.info["topology"] = tkey
        return mesh, tkey

    def topology_checks(self, tkey: tuple, mesh: Mesh) -> tuple[int, int,
                                                               int, int]:
        """(open edges, bad edges, degenerate, folded) of a topology. The
        top and the base are checked on their plan (their area there does
        not depend on the heights); the wall needs a rim above zero, which
        the parameters guarantee (at least 1 mm)."""
        with self._lock:
            if tkey in self._checks:
                return self._checks[tkey]
        f = mesh.faces
        v = mesh.vertices
        open_edges, bad = edge_check(f)
        top = f[:mesh.top_faces]
        base = f[mesh.top_faces + mesh.info["wall_faces"]:]

        def plan_area(faces):
            p0, p1, p2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
            return ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                    - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))

        a_top = plan_area(top)
        a_base = plan_area(base)
        folded = int((a_top <= 0).sum())
        degenerate = int((np.abs(a_top) < 1e-9).sum()
                         + (np.abs(a_base) < 1e-9).sum())
        out = (open_edges, bad, degenerate, folded)
        with self._lock:
            self._checks[tkey] = out
            if len(self._checks) > 4 * self._keep:
                self._checks.pop(next(iter(self._checks)))
        return out

    def report(self, mesh: Mesh, tkey: tuple, bed) -> PrintReport:
        open_edges, bad, degenerate, folded = self.topology_checks(tkey,
                                                                   mesh)
        v, f = mesh.vertices, mesh.faces
        vol = signed_volume(v, f)
        top = f[:mesh.top_faces]
        nrm = np.cross(v[top[:, 1]] - v[top[:, 0]],
                       v[top[:, 2]] - v[top[:, 0]])
        length = np.linalg.norm(nrm, axis=1)
        ok = length > 1e-12
        cosz = np.clip(nrm[ok, 2] / length[ok], -1.0, 1.0)
        steep = float(np.degrees(np.arccos(cosz)).max()) if ok.any() else 0.0
        n_top = int(np.max(top)) + 1 if len(top) else 0
        thin = float(v[:n_top, 2].min()) if n_top else 0.0
        fit, angle = ("", 0.0)
        if bed is not None:
            fit, angle = fit_on_bed(v[n_top:-1, :2], bed)    # the outline
        return PrintReport(
            size_mm=tuple(float(s) for s in np.ptp(v, axis=0)),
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


__all__ = ["Builder", "DRAFT", "PREVIEW", "quality_resolution",
           "quality_step"]
