"""The relief of a printable plate, drawn by EEG waves.

Every EEG channel becomes a wave that crosses the plate in a straight line:
the signal's time runs along the wave's direction, so a crest of the
signal is a ridge across the plate. The channels come in two families
(human and dog, or the front and the back of one headset), each with its
own direction; within a family the channels fan out by a few degrees.
Where the families cross, their sum gives the woven interference of the
reference model (``test3 smooth15.obj``): diagonal ridges in two
directions, with knots where they meet.

The pipeline, all in millimetres:

1. the signals: a stretch of simulated EEG (a seed per variant) or of a
   recording in the archive, band-pass filtered (zero phase) and each
   channel scaled to unit RMS, so no electrode outweighs the others;
2. the field: on a regular raster over the plate, each channel's signal
   read at the point's position along its direction (``field_s`` seconds
   over the length of the plate), summed per family and weighted by the
   balance; each family can be shifted along its direction (where its
   crests fall); the coordinates are first bent by a slow random warp, so
   the ridges are not ruled lines;
3. smoothing (Gaussian, in mm), then a robust scale (99.5th percentile),
   a soft limit and the exact scale to [-1, 1] over the plate, and the
   character curve (rounder or sharper crests);
4. heights: crests rise up to ``peaks_mm`` over the mean level, valleys
   sink down to ``valleys_mm`` under it; a flat border ``border_mm`` wide
   stays at the rim height, then the relief rises from it over
   ``fade_mm``; nowhere thinner than ``min_mm``; the top edge takes its
   profile (fillet, elliptical fillet or bevel).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from functools import lru_cache

import numpy as np

# name -> (caption, low Hz, high Hz)
BANDS: dict[str, tuple[str, float, float]] = {
    "delta": ("delta 1–4 Hz", 1.0, 4.0),
    "theta": ("theta 4–8 Hz", 4.0, 8.0),
    "alfa": ("alfa 8–13 Hz", 8.0, 13.0),
    "beta": ("beta 13–30 Hz", 13.0, 30.0),
    "theta-alfa": ("theta e alfa 4–13 Hz", 4.0, 13.0),
    "ampia": ("banda ampia 1–30 Hz", 1.0, 30.0),
}

SIMULATED = ("sim:uomo+cane", "sim:uomo", "sim:cane")
OUTLINE_KINDS = ("ellisse", "rettangolo", "poligono")
EDGE_PROFILES = ("raccordo", "ellittico", "bisello")
"""The top edge: a circular fillet (radius), an elliptical one (width and
height apart) or a straight bevel (width and height)."""
SIM_SECONDS = 90.0           # simulated EEG per variant


@dataclass
class ReliefParams:
    """Everything that defines a model. Lengths in mm, angles in degrees."""

    # The waves.
    source: str = "sim:uomo+cane"
    variant: int = 1
    start_s: float = 10.0
    band: str = "theta-alfa"
    field_s: float = 3.0
    direction_deg: float = 90.0
    cross_deg: float = 80.0
    fan_deg: float = 20.0
    balance: float = 0.0
    warp_mm: float = 8.0
    shift_a_mm: float = 0.0
    shift_b_mm: float = 0.0
    # The relief.
    mean_mm: float = 13.0
    peaks_mm: float = 6.0
    valleys_mm: float = 5.0
    character: float = 0.0
    smooth_mm: float = 1.5
    # The plate.
    outline_kind: str = "ellisse"
    width_mm: float = 180.0
    length_mm: float = 300.0
    squareness: float = 2.0
    corner_mm: float = 20.0
    sides: int = 6
    taper: float = 0.0
    rim_mm: float = 4.0
    border_mm: float = 0.0
    fade_mm: float = 25.0
    min_mm: float = 2.0
    edge_profile: str = "raccordo"
    edge_round_mm: float = 0.0
    edge_drop_mm: float = 2.0
    base_chamfer_mm: float = 0.0
    # The mesh.
    resolution_mm: float = 0.8
    subdivision: int = 0

    RANGES = {
        "variant": (1, 9999),
        "start_s": (0.0, 3600.0),
        "field_s": (0.3, 20.0),
        "direction_deg": (0.0, 180.0),
        "cross_deg": (0.0, 90.0),
        "fan_deg": (0.0, 30.0),
        "balance": (-1.0, 1.0),
        "warp_mm": (0.0, 30.0),
        "shift_a_mm": (-150.0, 150.0),
        "shift_b_mm": (-150.0, 150.0),
        "mean_mm": (3.0, 40.0),
        "peaks_mm": (0.0, 25.0),
        "valleys_mm": (0.0, 25.0),
        "character": (-1.0, 1.0),
        "smooth_mm": (0.0, 10.0),
        "width_mm": (30.0, 400.0),
        "length_mm": (30.0, 400.0),
        "squareness": (2.0, 10.0),
        "corner_mm": (0.0, 200.0),
        "sides": (3, 12),
        "taper": (-0.5, 0.5),
        "rim_mm": (1.0, 30.0),
        "border_mm": (0.0, 40.0),
        "fade_mm": (0.0, 80.0),
        "min_mm": (0.6, 10.0),
        "edge_round_mm": (0.0, 25.0),
        "edge_drop_mm": (0.2, 15.0),
        "base_chamfer_mm": (0.0, 3.0),
        "resolution_mm": (0.3, 3.0),
        "subdivision": (0, 3),
    }

    def clamped(self) -> "ReliefParams":
        """A copy with every value inside its range and a known band."""
        out = ReliefParams(**{f.name: getattr(self, f.name)
                              for f in fields(self)})
        for name, (lo, hi) in self.RANGES.items():
            value = getattr(out, name)
            kind = type(getattr(ReliefParams, name))
            try:
                value = kind(value)
            except (TypeError, ValueError):
                value = getattr(ReliefParams, name)
            setattr(out, name, kind(min(hi, max(lo, value))))
        if out.band not in BANDS:
            out.band = ReliefParams.band
        if out.outline_kind not in OUTLINE_KINDS:
            out.outline_kind = ReliefParams.outline_kind
        if out.edge_profile not in EDGE_PROFILES:
            out.edge_profile = ReliefParams.edge_profile
        if not isinstance(out.source, str) or not out.source:
            out.source = ReliefParams.source
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> "ReliefParams":
        """Known keys only; anything missing or wrong takes the default."""
        known = {f.name for f in fields(cls)}
        params = cls()
        if isinstance(data, dict):
            for key, value in data.items():
                if key in known:
                    setattr(params, key, value)
        return params.clamped()


# ---------------------------------------------------------------------- #
# Signals                                                                #
# ---------------------------------------------------------------------- #
@dataclass
class Waves:
    """The signals of the two families, (samples, channels) each, at
    ``rate`` Hz; ``label`` says where they come from."""

    family_a: np.ndarray
    family_b: np.ndarray
    rate: float
    label: str

    @property
    def seconds(self) -> float:
        n = max(len(self.family_a), len(self.family_b))
        return n / self.rate if self.rate > 0 else 0.0


@lru_cache(maxsize=8)
def _simulated(being: str, variant: int) -> tuple[np.ndarray, float]:
    """Simulated EEG of one being for a variant, always the same."""
    from sogno_cane.eeg.profiles import DOG_PROFILE, HUMAN_PROFILE
    from sogno_cane.eeg.simulator import EEGSimulator
    from sogno_cane.eeg.unicorn_packet import EEG_SLICE

    profile = HUMAN_PROFILE if being == "uomo" else DOG_PROFILE
    seed = int(variant) * 7919 + (0 if being == "uomo" else 104729)
    sim = EEGSimulator(profile, seed=seed)
    rate = float(profile.sample_rate_hz)
    n = int(SIM_SECONDS * rate)
    packet = sim.next_packet(n_samples=n, wall_clock=0.0)
    eeg = np.asarray(packet.samples[:, EEG_SLICE], dtype=np.float64)
    eeg.setflags(write=False)
    return eeg, rate


def simulated_waves(source: str, variant: int) -> Waves:
    """``sim:uomo+cane``: human against dog; ``sim:uomo`` / ``sim:cane``:
    the front half of the headset against the back half."""
    being = source.split(":", 1)[1] if ":" in source else "uomo+cane"
    if being == "uomo+cane":
        human, rate = _simulated("uomo", variant)
        dog, _ = _simulated("cane", variant)
        return Waves(human, dog, rate, "EEG simulato, uomo e cane")
    if being not in ("uomo", "cane"):
        being = "uomo"
    eeg, rate = _simulated(being, variant)
    half = eeg.shape[1] // 2
    name = "uomo" if being == "uomo" else "cane"
    return Waves(eeg[:, :half], eeg[:, half:], rate, f"EEG simulato, {name}")


def split_waves(eeg: np.ndarray, rate: float, label: str) -> Waves:
    """One recording: its first half of channels against the second."""
    eeg = np.asarray(eeg, dtype=np.float64)
    if eeg.ndim == 1:
        eeg = eeg[:, None]
    if eeg.shape[1] == 1:
        return Waves(eeg, eeg, rate, label)
    half = eeg.shape[1] // 2
    return Waves(eeg[:, :half], eeg[:, half:], rate, label)


def pair_waves(human: np.ndarray, dog: np.ndarray, rate_h: float,
               rate_d: float, label: str) -> Waves:
    """A session: the human recording against the dog's, at one rate."""
    human = np.asarray(human, dtype=np.float64)
    dog = np.asarray(dog, dtype=np.float64)
    if abs(rate_d - rate_h) > 1e-6 and len(dog) > 1:
        n = int(round(len(dog) * rate_h / rate_d))
        t_new = np.arange(n) / rate_h
        t_old = np.arange(len(dog)) / rate_d
        dog = np.stack([np.interp(t_new, t_old, dog[:, k])
                        for k in range(dog.shape[1])], axis=1)
    return Waves(human, dog, rate_h, label)


def bandpass(x: np.ndarray, rate: float, lo: float, hi: float) -> np.ndarray:
    """Zero-phase band-pass of each column, by FFT with cosine edges
    (a quarter of the band's low edge wide), after removing a straight
    line: the electrodes' slow offsets never leak in."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        return np.zeros_like(x)
    t = np.linspace(-1.0, 1.0, n)
    slope = (x * t[:, None]).sum(0) / (t * t).sum()
    x = x - x.mean(0) - t[:, None] * slope
    f = np.fft.rfftfreq(n, 1.0 / rate)
    edge_lo = max(0.25, 0.25 * lo)
    edge_hi = max(0.5, 0.15 * hi)
    gain = np.ones_like(f)
    gain *= _ramp((f - (lo - edge_lo)) / edge_lo)
    gain *= _ramp(((hi + edge_hi) - f) / edge_hi)
    spec = np.fft.rfft(x, axis=0) * gain[:, None]
    return np.fft.irfft(spec, n=n, axis=0)


def _ramp(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def _segment(x: np.ndarray, rate: float, start_s: float, seconds: float,
             band: tuple[float, float]) -> np.ndarray:
    """``seconds`` of every channel from ``start_s``, filtered with a
    second of signal on each side, each channel at unit RMS. A start too
    late for the signal slides back; a signal too short repeats."""
    n_need = max(4, int(math.ceil(seconds * rate)) + 1)
    pad = int(rate)
    total = len(x)
    if total < n_need + 2 * pad:
        reps = int(math.ceil((n_need + 2 * pad) / max(1, total)))
        x = np.concatenate([x] * reps, axis=0)
        total = len(x)
    i0 = int(round(start_s * rate))
    i0 = min(max(pad, i0), total - n_need - pad)
    chunk = bandpass(x[i0 - pad:i0 + n_need + pad], rate, band[0], band[1])
    seg = chunk[pad:pad + n_need]
    rms = np.sqrt((seg * seg).mean(0))
    rms[rms < 1e-12] = 1.0
    return seg / rms


# ---------------------------------------------------------------------- #
# The plate's outline                                                    #
# ---------------------------------------------------------------------- #
def radius_ratio(x: np.ndarray, y: np.ndarray, a: float, b: float,
                 n: float) -> np.ndarray:
    """Where a point lies between the centre (0) and the outline (1):
    the superellipse |x/a|^n + |y/b|^n = 1 (n = 2: an ellipse; larger: a
    rectangle with rounder or sharper corners)."""
    return (np.abs(x / a) ** n + np.abs(y / b) ** n) ** (1.0 / n)


def outline(a: float, b: float, n: float, count: int) -> np.ndarray:
    """``count`` points of the outline, counter-clockwise from +x, equally
    spaced along its length: (count, 2)."""
    phi = np.linspace(0.0, 2.0 * np.pi, 8192, endpoint=False)
    c, s = np.cos(phi), np.sin(phi)
    e = 2.0 / n
    px = a * np.sign(c) * np.abs(c) ** e
    py = b * np.sign(s) * np.abs(s) ** e
    closed_x = np.append(px, px[0])
    closed_y = np.append(py, py[0])
    seg = np.hypot(np.diff(closed_x), np.diff(closed_y))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    target = np.arange(count) / count * cum[-1]
    return np.stack([np.interp(target, cum, closed_x),
                     np.interp(target, cum, closed_y)], axis=1)


def perimeter(a: float, b: float, n: float) -> float:
    pts = outline(a, b, n, 2048)
    d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


# ---------------------------------------------------------------------- #
# The field                                                              #
# ---------------------------------------------------------------------- #
@dataclass
class Field:
    """The normalised relief r in [-1, 1] on a raster: r[iy, ix] at
    (x0 + ix * step, y0 + iy * step), in mm."""

    r: np.ndarray
    x0: float
    y0: float
    step: float

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear reading at any points (edges held)."""
        ny, nx = self.r.shape
        fx = np.clip((np.asarray(x) - self.x0) / self.step, 0.0, nx - 1.000001)
        fy = np.clip((np.asarray(y) - self.y0) / self.step, 0.0, ny - 1.000001)
        ix = fx.astype(np.int64)
        iy = fy.astype(np.int64)
        tx = fx - ix
        ty = fy - iy
        r = self.r
        top = r[iy, ix] * (1 - tx) + r[iy, ix + 1] * tx
        bot = r[iy + 1, ix] * (1 - tx) + r[iy + 1, ix + 1] * tx
        return top * (1 - ty) + bot * ty


def _warp(x: np.ndarray, y: np.ndarray, amount: float, seed: int):
    """A slow, smooth displacement up to about ``amount`` mm: three sine
    waves of 70–170 mm per axis, in random directions."""
    if amount <= 0.0:
        return x, y
    rng = np.random.default_rng(1000003 + seed)
    out = []
    for _axis in range(2):
        d = np.zeros_like(x)
        for _ in range(3):
            ang = rng.uniform(0.0, np.pi)
            k = 2.0 * np.pi / rng.uniform(70.0, 170.0)
            ph = rng.uniform(0.0, 2.0 * np.pi)
            d += np.sin(k * (x * np.cos(ang) + y * np.sin(ang)) + ph)
        out.append(d * (amount / 1.7))
    return x + out[0], y + out[1]


def _gaussian(r: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur by FFT, mirrored at the edges."""
    if sigma_px < 0.05:
        return r
    pad = int(min(max(r.shape), math.ceil(3.0 * sigma_px) + 2))
    big = np.pad(r, pad, mode="reflect")
    ky = np.fft.fftfreq(big.shape[0])
    kx = np.fft.rfftfreq(big.shape[1])
    g = np.exp(-2.0 * (np.pi * sigma_px) ** 2
               * (ky[:, None] ** 2 + kx[None, :] ** 2))
    out = np.fft.irfft2(np.fft.rfft2(big) * g, s=big.shape)
    return out[pad:-pad, pad:-pad]


def character_curve(r: np.ndarray, c: float) -> np.ndarray:
    """An odd, smooth curve on [-1, 1] keeping -1, 0 and 1: c > 0 makes
    the crests sharper (the bulk lower, the tops narrow), c < 0 rounder
    (broad, full crests); 0 leaves the relief as it is."""
    k = 3.0 * abs(c)
    if k < 1e-3:
        return r
    if c > 0:
        return np.sinh(k * r) / math.sinh(k)
    return np.arcsinh(math.sinh(k) * r) / k


def raster_step(params: ReliefParams) -> float:
    """Raster spacing: half the mesh resolution, between 0.3 and 1 mm,
    and never more than 900 x 900 points."""
    p = params
    step = min(1.0, max(0.3, 0.5 * p.resolution_mm))
    longest = max(p.width_mm, p.length_mm) + 4.0
    return max(step, longest / 900.0)


FIELD_KEYS = ("source", "variant", "start_s", "band", "field_s",
              "direction_deg", "cross_deg", "fan_deg", "balance", "warp_mm",
              "shift_a_mm", "shift_b_mm", "smooth_mm", "outline_kind",
              "width_mm", "length_mm", "squareness", "corner_mm", "sides",
              "taper")
"""The parameters the field depends on; the others act on the heights."""


def compute_field(params: ReliefParams, waves: Waves,
                  step: float | None = None) -> Field:
    """The relief in [-1, 1] before the character curve (applied with the
    heights, so changing it costs nothing). ``step`` overrides the raster
    spacing (a coarse draft while a control is moving)."""
    p = params.clamped()
    a, b = p.width_mm / 2.0, p.length_mm / 2.0
    step = raster_step(p) if step is None else float(step)
    margin = 2.0 * step
    xs = np.arange(-a - margin, a + margin + step, step)
    ys = np.arange(-b - margin, b + margin + step, step)
    gx, gy = np.meshgrid(xs, ys)
    wx, wy = _warp(gx, gy, p.warp_mm, p.variant)

    # Time along each direction: field_s seconds over the plate's length;
    # every direction reads the same span, from the plate's far side.
    half = math.hypot(a, b) + p.warp_mm * 2.0 + margin
    speed = 2.0 * max(a, b) / p.field_s            # mm per second
    span = 2.0 * half / speed
    lo, hi = BANDS[p.band][1], BANDS[p.band][2]
    fams = []
    for sig, base, shift in (
            (waves.family_a, p.direction_deg + p.cross_deg / 2.0,
             p.shift_a_mm),
            (waves.family_b, p.direction_deg - p.cross_deg / 2.0,
             p.shift_b_mm)):
        # A shift moves the family's crests along its direction: the
        # signal is read that much earlier (or later).
        seg = _segment(sig, waves.rate, p.start_s - shift / speed, span,
                       (lo, hi))
        m = seg.shape[1]
        t_axis = np.arange(len(seg)) / waves.rate
        total = np.zeros_like(gx)
        for j in range(m):
            off = (j / (m - 1) - 0.5) if m > 1 else 0.0
            th = math.radians(base + p.fan_deg * off)
            pos = wx * math.cos(th) + wy * math.sin(th)
            t = (pos + half) / speed
            total += np.interp(t.ravel(), t_axis, seg[:, j]).reshape(gx.shape)
        # Each family at unit RMS: correlated channels (one headset) add
        # up coherently and would outweigh the other family.
        rms = math.sqrt(float((total * total).mean()))
        fams.append(total / max(rms, 1e-12))
    wa = min(1.0, 1.0 + p.balance)
    wb = min(1.0, 1.0 - p.balance)
    r = wa * fams[0] + wb * fams[1]
    r = _gaussian(r, p.smooth_mm / step)

    from sogno_cane.print3d.shape import outline_for
    inside = outline_for(p).ratio(gx, gy) <= 1.0
    vals = np.abs(r[inside]) if inside.any() else np.abs(r).ravel()
    scale = float(np.percentile(vals, 99.5)) if vals.size else 1.0
    r = np.tanh(r / max(scale, 1e-12))
    top = float(np.abs(r[inside]).max()) if inside.any() else 1.0
    r = np.clip(r / max(top, 1e-12), -1.0, 1.0)
    return Field(r=r, x0=float(xs[0]), y0=float(ys[0]), step=step)


def soft_floor(z: np.ndarray, floor: float, k: float = 0.8) -> np.ndarray:
    """max(z, floor) with a rounded knee ``k`` mm wide: a valley that
    reaches the floor flattens smoothly instead of being cut."""
    return 0.5 * (z + floor + np.sqrt((z - floor) ** 2 + k * k))


WALL_MIN_MM = 0.5
"""The straight part of the outer wall left between the rounded top edge
and the chamfer at the base."""


def edge_height(params: ReliefParams) -> float:
    """The height of the top where it meets the outline, before rounding:
    the rim, never under the minimum thickness."""
    p = params
    return float(soft_floor(np.array(p.rim_mm), p.min_mm))


def effective_chamfer(params: ReliefParams) -> float:
    """The chamfer actually made: it leaves a straight wall above it."""
    room = edge_height(params) - WALL_MIN_MM
    return float(max(0.0, min(params.base_chamfer_mm, room)))


def edge_room(params: ReliefParams) -> float:
    """How far the top edge may come down: it keeps the minimum thickness
    and a short straight wall above the chamfer."""
    p = params
    return max(0.0, edge_height(p) - max(p.min_mm,
                                         effective_chamfer(p) + WALL_MIN_MM))


def edge_profile_dims(params: ReliefParams) -> tuple[float, float]:
    """(width, height) of the top edge's profile actually made: a circular
    fillet has both equal to its radius (limited by the room under the
    edge); an elliptical fillet and a bevel keep their width and are
    limited in height."""
    p = params
    w = max(0.0, float(p.edge_round_mm))
    room = edge_room(p)
    if w <= 1e-6 or room <= 1e-6:
        return 0.0, 0.0
    if p.edge_profile == "raccordo":
        r = min(w, room)
        return r, r
    return w, min(float(p.edge_drop_mm), room)


def effective_round(params: ReliefParams) -> float:
    """The width of the top edge's profile actually made (for a circular
    fillet: its radius)."""
    return edge_profile_dims(params)[0]


def effective_drop(params: ReliefParams) -> float:
    """How far the top edge's profile comes down at the outline."""
    return edge_profile_dims(params)[1]


def round_edge(params: ReliefParams, z: np.ndarray,
               edge_mm: np.ndarray) -> np.ndarray:
    """The top edge profiled: within the profile's width w of the outline
    the height is pulled towards rim - h along a quarter circle (or
    ellipse), or a straight line for a bevel; where the relief has come
    down to the rim the edge is the exact profile. A blend of two heights
    that both respect the minimum thickness, so the minimum holds."""
    w, h = edge_profile_dims(params)
    z = np.asarray(z, dtype=np.float64)
    if w <= 1e-6 or h <= 1e-6:
        return z
    t = np.clip(np.asarray(edge_mm, dtype=np.float64), 0.0, w) / w
    if params.edge_profile == "bisello":
        g = t
    else:
        g = np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 0.0, 1.0))
    low = edge_height(params) - h
    return low + (z - low) * g


def heights(params: ReliefParams, field: Field, x: np.ndarray, y: np.ndarray,
            edge_mm: np.ndarray) -> np.ndarray:
    """Top surface height at points ``edge_mm`` from the outline."""
    return heights_from(params, field.sample(x, y), edge_mm)


def heights_from(params: ReliefParams, r: np.ndarray,
                 edge_mm: np.ndarray) -> np.ndarray:
    """Heights from the field already read at the points: the cheap last
    stage (character, crests and valleys, rim, fade, floor)."""
    p = params.clamped()
    r = character_curve(r, p.character)
    rel = np.where(r >= 0.0, p.peaks_mm * r, p.valleys_mm * r)
    e = np.asarray(edge_mm) - p.border_mm
    if p.fade_mm > 1e-6:
        u = np.clip(e / p.fade_mm, 0.0, 1.0)
        w = u * u * (3.0 - 2.0 * u)
    else:
        w = (e > 1e-9).astype(np.float64)
    z = p.rim_mm + w * (p.mean_mm - p.rim_mm + rel)
    return soft_floor(z, p.min_mm)


__all__ = [
    "BANDS", "Field", "ReliefParams", "SIMULATED", "WALL_MIN_MM", "Waves",
    "EDGE_PROFILES", "OUTLINE_KINDS",
    "bandpass", "edge_height", "edge_profile_dims", "edge_room",
    "effective_chamfer", "effective_drop", "effective_round", "round_edge",
    "FIELD_KEYS", "character_curve", "compute_field", "heights",
    "heights_from", "outline", "pair_waves",
    "perimeter", "radius_ratio", "raster_step", "simulated_waves",
    "soft_floor", "split_waves",
]
