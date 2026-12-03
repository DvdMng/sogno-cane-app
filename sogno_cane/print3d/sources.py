"""Where the waves of a model come from.

Three kinds, as the STAMPA 3D tab offers them:

* ``sim``: simulated EEG (human and dog, or one of them), one variant per
  seed, always the same for the same variant;
* ``archive``: the recordings in the archive. Recordings started together
  with ● REGISTRA UOMO+CANE are offered as one session (the human against
  the dog); every other recording on its own (the front half of its
  channels against the back half);
* ``file``: an EEG file (EDF/BDF, CSV/TXT, NPZ/NPY, a g.tec Recorder
  file) read where it is, without copying it into the archive.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from sogno_cane.print3d.relief import (
    SIM_SECONDS,
    Waves,
    pair_waves,
    simulated_waves,
    split_waves,
)

SIM_CHOICES = (
    ("sim:uomo+cane", "uomo e cane", "le onde dell'uomo incrociano quelle del cane"),
    ("sim:uomo", "solo uomo", "elettrodi frontali contro posteriori"),
    ("sim:cane", "solo cane", "elettrodi frontali contro posteriori"),
)


@dataclass
class ArchiveChoice:
    """One line of the archive list."""

    key: str                 # "rec:<id>" or "session:<session>"
    title: str
    detail: str
    seconds: float
    pair: bool


def _duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.0f} s"
    m, s = divmod(int(round(seconds)), 60)
    if m < 60:
        return f"{m} min {s:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def _who(meta) -> str:
    profile = (meta.panel or meta.profile or "").upper()
    if profile in ("CANE", "DOG"):
        return "cane"
    if profile in ("UMANO", "UOMO", "HUMAN"):
        return "uomo"
    return profile.lower() or "EEG"


def archive_choices(archive) -> list[ArchiveChoice]:
    """Sessions with both beings first in their place (newest first), then
    the recordings that are not part of a complete pair."""
    try:
        metas = archive.list()
    except Exception:  # noqa: BLE001 - an unreadable archive lists nothing
        return []
    out: list[ArchiveChoice] = []
    sessions: dict[str, list] = {}
    for m in metas:
        if m.session:
            sessions.setdefault(m.session, []).append(m)
    paired = set()
    for sid, members in sessions.items():
        kinds = {_who(m) for m in members}
        if {"uomo", "cane"} <= kinds:
            paired.add(sid)
    done = set()
    for m in metas:
        if m.session in paired:
            if m.session in done:
                continue
            done.add(m.session)
            members = sessions[m.session]
            secs = min(x.duration_seconds for x in members)
            out.append(ArchiveChoice(
                key=f"session:{m.session}",
                title=f"{m.name}",
                detail=f"sessione uomo + cane · {_duration(secs)} · "
                       f"{m.created}",
                seconds=secs, pair=True))
        else:
            out.append(ArchiveChoice(
                key=f"rec:{m.rec_id}",
                title=m.name,
                detail=f"{_who(m)} · {len(m.channel_names)} canali · "
                       f"{_duration(m.duration_seconds)} · {m.created}",
                seconds=m.duration_seconds, pair=False))
    return out


def archive_waves(archive, key: str) -> Waves:
    """The waves of an archive choice (``rec:`` or ``session:``)."""
    kind, _, ident = key.partition(":")
    if kind == "session":
        members = [m for m in archive.list() if m.session == ident]
        human = next((m for m in members if _who(m) == "uomo"), None)
        dog = next((m for m in members if _who(m) == "cane"), None)
        if human is None or dog is None:
            raise ValueError("la sessione non ha entrambe le registrazioni")
        rh = archive.load(human.rec_id)
        rd = archive.load(dog.rec_id)
        return pair_waves(rh.eeg, rd.eeg, rh.meta.sample_rate_hz,
                          rd.meta.sample_rate_hz,
                          f"sessione «{human.name}», uomo e cane")
    if kind == "rec":
        rec = archive.load(ident)
        return split_waves(rec.eeg, rec.meta.sample_rate_hz,
                           f"registrazione «{rec.meta.name}»")
    raise ValueError(f"scelta sconosciuta: {key}")


def file_waves(path: str) -> Waves:
    from sogno_cane.io.loaders import load_eeg

    loaded = load_eeg(path)
    if loaded.n_samples < 8 or loaded.n_channels < 1:
        raise ValueError("il file non contiene abbastanza campioni")
    return split_waves(loaded.data, loaded.sample_rate_hz,
                       f"file «{os.path.basename(path)}»")


def sim_waves(source: str, variant: int) -> Waves:
    return simulated_waves(source, variant)


__all__ = ["ArchiveChoice", "SIM_CHOICES", "SIM_SECONDS", "archive_choices",
           "archive_waves", "file_waves", "sim_waves"]
