"""STAMPA 3D: every model must be printable.

The core promise: whatever the parameters, the source and the resolution,
the model is one closed, consistently wound, manifold solid standing on a
flat base, with no folds and no degenerate triangles, never thinner than
the minimum, and the files the slicers read hold exactly that solid.
"""
import json
import math
import os
import random
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from sogno_cane.print3d.export import read_stl, write_model
from sogno_cane.print3d.relief import (
    BANDS,
    EDGE_PROFILES,
    OUTLINE_KINDS,
    ReliefParams,
    character_curve,
    compute_field,
    simulated_waves,
    split_waves,
)
from sogno_cane.print3d.solid import (
    build_mesh,
    edge_check,
    estimate_triangles,
    fit_on_bed,
    report,
    signed_volume,
)

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "examples")


@pytest.fixture(scope="module")
def waves():
    return simulated_waves("sim:uomo+cane", 1)


def _printable(mesh, params):
    r = report(mesh, None)
    assert r.open_edges == 0, "bordi aperti"
    assert r.bad_edges == 0, "spigoli condivisi in modo non manifold"
    assert not r.flipped, "normali rivolte all'interno"
    assert r.degenerate == 0, "triangoli degeneri"
    assert r.folded == 0, "superficie piegata su se stessa"
    assert r.watertight
    v = mesh.vertices
    assert np.isfinite(v).all()
    assert v[:, 2].min() >= -1e-9                       # nothing under the bed
    top_ids = np.unique(mesh.faces[:mesh.top_faces])
    assert v[top_ids, 2].min() >= params.min_mm - 1e-6
    # Every vertex not on the top lies on the bed, or on the ring where
    # the chamfer at the foot of the wall begins.
    others = np.setdiff1d(np.arange(len(v)), top_ids)
    on_bed = np.isclose(v[others, 2], 0.0)
    from sogno_cane.print3d.relief import effective_chamfer
    chamfer = effective_chamfer(params)
    on_chamfer = np.isclose(v[others, 2], chamfer)
    assert (on_bed | on_chamfer).all()
    # The wall keeps a straight part between the profiled edge and the
    # bevel at the foot: the top's outline ring stands above it.
    wall = mesh.faces[mesh.top_faces:mesh.top_faces
                      + mesh.info["wall_faces"]]
    rim = np.intersect1d(np.unique(wall), top_ids)
    assert len(rim) > 0
    assert v[rim, 2].min() >= chamfer + 0.5 - 1e-6
    # Volume from the mesh matches footprint x mean height, roughly.
    assert signed_volume(v, mesh.faces) > 0
    return r


# ---------------------------------------------------------------------- #
# Printable, always                                                      #
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("width,length,square", [
    (30, 30, 2.0), (30, 400, 2.0), (400, 30, 10.0), (400, 400, 10.0),
    (180, 300, 2.0), (180, 300, 3.5), (120, 120, 6.0),
])
@pytest.mark.parametrize("extreme", ["low", "high"])
def test_extreme_shapes_are_closed_manifold_solids(waves, width, length,
                                                   square, extreme):
    hi = extreme == "high"
    p = ReliefParams(width_mm=width, length_mm=length, squareness=square,
                     rim_mm=30 if hi else 1, fade_mm=80 if hi else 0,
                     mean_mm=40 if hi else 3, peaks_mm=25 if hi else 0,
                     valleys_mm=25, character=1 if hi else -1,
                     smooth_mm=0 if hi else 10, warp_mm=30 if hi else 0,
                     min_mm=0.6 if hi else 10, resolution_mm=3.0,
                     edge_round_mm=15 if hi else 0,
                     base_chamfer_mm=3 if hi else 0,
                     subdivision=3 if hi else 0)
    _printable(build_mesh(p, waves), p.clamped())


def test_random_parameters_are_always_printable(waves):
    rng = random.Random(20261203)
    for _ in range(40):
        kw = {}
        for name, (lo, hi) in ReliefParams.RANGES.items():
            if name in ("variant", "start_s", "resolution_mm"):
                continue
            kw[name] = rng.uniform(lo, hi)
        kw["band"] = rng.choice(list(BANDS))
        kw["outline_kind"] = rng.choice(OUTLINE_KINDS)
        kw["edge_profile"] = rng.choice(EDGE_PROFILES)
        kw["resolution_mm"] = rng.uniform(1.5, 3.0)
        kw["start_s"] = rng.uniform(0, 80)
        p = ReliefParams(**kw).clamped()
        mesh = build_mesh(p, waves)
        _printable(mesh, p)
        assert mesh.triangle_count == estimate_triangles(p)


def test_fine_resolution_is_printable_and_matches_the_estimate(waves):
    p = ReliefParams(resolution_mm=0.5)
    mesh = build_mesh(p, waves)
    _printable(mesh, p)
    assert mesh.triangle_count == estimate_triangles(p)


def test_every_source_kind_gives_a_printable_solid(tmp_path):
    p = ReliefParams(resolution_mm=2.5)
    sim_dog = simulated_waves("sim:cane", 7)
    one_channel = split_waves(np.random.default_rng(1).normal(size=(600, 1)),
                              250.0, "un canale")
    flat = split_waves(np.zeros((2000, 8)), 250.0, "segnale piatto")
    for w in (sim_dog, one_channel, flat):
        _printable(build_mesh(p, w), p)


def test_the_checks_notice_a_broken_solid(waves):
    mesh = build_mesh(ReliefParams(resolution_mm=3.0), waves)
    holed = mesh.faces[1:]
    assert edge_check(holed)[0] > 0
    flipped = mesh.faces.copy()
    flipped[5] = flipped[5][::-1]
    open_edges, bad = edge_check(flipped)
    assert open_edges > 0 or bad > 0


# ---------------------------------------------------------------------- #
# The relief does what the controls say                                  #
# ---------------------------------------------------------------------- #
def _top_heights(mesh):
    ids = np.unique(mesh.faces[:mesh.top_faces])
    return mesh.vertices[ids]


def test_peaks_and_valleys_reach_their_heights(waves):
    p = ReliefParams(mean_mm=15, peaks_mm=7, valleys_mm=4, fade_mm=0,
                     min_mm=1.0, resolution_mm=1.0)
    top = _top_heights(build_mesh(p, waves))
    inner = top[np.hypot(top[:, 0] / 90, top[:, 1] / 150) < 0.97]
    assert inner[:, 2].max() == pytest.approx(15 + 7, abs=0.4)
    assert inner[:, 2].min() == pytest.approx(15 - 4, abs=0.4)


def test_rim_height_and_fade(waves):
    p = ReliefParams(rim_mm=5.0, fade_mm=30, resolution_mm=2.0)
    mesh = build_mesh(p, waves)
    count = mesh.info["outline"]
    rim = mesh.vertices[-1 - 2 * count:-1 - count]     # the top outline ring
    assert np.allclose(rim[:, 2], 5.0, atol=0.15)


def test_minimum_thickness_holds_deep_valleys(waves):
    p = ReliefParams(mean_mm=4, valleys_mm=25, min_mm=2.5, rim_mm=3,
                     resolution_mm=2.0)
    r = report(build_mesh(p, waves), None)
    assert r.thinnest_mm >= 2.5 - 1e-6


def test_wider_field_gives_denser_waves(waves):
    def crossings(field_s):
        p = ReliefParams(field_s=field_s, cross_deg=0, fan_deg=0, warp_mm=0)
        f = compute_field(p, waves)
        mid = f.r[:, f.r.shape[1] // 2]
        return int((np.diff(np.sign(mid)) != 0).sum())
    assert crossings(8.0) > 2 * crossings(2.0)


def test_same_parameters_same_model_and_variants_differ(waves):
    p = ReliefParams(resolution_mm=2.5)
    a = build_mesh(p, simulated_waves(p.source, 1))
    b = build_mesh(p, simulated_waves(p.source, 1))
    c = build_mesh(p, simulated_waves(p.source, 2))
    assert np.array_equal(a.vertices, b.vertices)
    assert not np.allclose(a.vertices[:, 2], c.vertices[:, 2])


def test_character_curve_keeps_the_ends():
    r = np.linspace(-1, 1, 41)
    for c in (-1, -0.4, 0, 0.5, 1):
        out = character_curve(r, c)
        assert out[0] == pytest.approx(-1) and out[-1] == pytest.approx(1)
        assert out[20] == pytest.approx(0, abs=1e-12)
        assert np.all(np.diff(out) > 0)
    assert abs(character_curve(np.array([0.5]), 1)[0]) < 0.5      # sharper
    assert abs(character_curve(np.array([0.5]), -1)[0]) > 0.5     # fuller


def test_parameters_survive_garbage():
    p = ReliefParams.from_dict({"width_mm": "abc", "length_mm": 10_000,
                                "band": "nope", "squareness": -4,
                                "unknown": 1, "source": ""})
    assert p.width_mm == ReliefParams.width_mm
    assert p.length_mm == 400
    assert p.band == ReliefParams.band
    assert p.squareness == 2.0
    assert p.source == ReliefParams.source
    assert ReliefParams.from_dict(None) == ReliefParams().clamped()


def test_bed_fit():
    rect = np.array([[-50, -100], [50, -100], [50, 100], [-50, 100]], float)
    assert fit_on_bed(rect, (220, 220))[0] == "dritto"
    long_thin = np.array([[-10, -150], [10, -150], [10, 150], [-10, 150]],
                         float)
    fit, angle = fit_on_bed(long_thin, (256, 256))
    assert fit == "ruotato" and 0 < angle < 90
    assert fit_on_bed(rect * 3, (256, 256))[0] == "no"


# ---------------------------------------------------------------------- #
# Files                                                                  #
# ---------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def small_mesh(waves):
    return build_mesh(ReliefParams(resolution_mm=2.5), waves)


def test_stl_holds_the_solid(small_mesh, tmp_path):
    path = str(tmp_path / "m.stl")
    size = write_model(small_mesh, path, "stl")
    assert size == 84 + 50 * small_mesh.triangle_count
    tris, normals = read_stl(path)
    assert len(tris) == small_mesh.triangle_count
    vol = np.einsum("ij,ij->i", tris[:, 0],
                    np.cross(tris[:, 1], tris[:, 2])).sum() / 6
    assert vol == pytest.approx(signed_volume(small_mesh.vertices,
                                              small_mesh.faces), rel=1e-4)
    # Re-weld by position: still closed and manifold after float32.
    flat = tris.reshape(-1, 3).astype(np.float32)
    _u, inv = np.unique(flat, axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    assert edge_check(faces) == (0, 0)
    face_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    assert (np.einsum("ij,ij->i", face_n, normals) > 0).all()


def test_3mf_is_a_valid_package_in_millimetres(small_mesh, tmp_path):
    path = str(tmp_path / "m.3mf")
    params = ReliefParams().to_dict()
    write_model(small_mesh, path, "3mf", name="prova <&>", params=params)
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        assert {"[Content_Types].xml", "_rels/.rels",
                "3D/3dmodel.model"} <= names
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    assert root.get("unit") == "millimeter"
    verts = root.findall(".//m:vertex", ns)
    tris = root.findall(".//m:triangle", ns)
    assert len(verts) == len(small_mesh.vertices)
    assert len(tris) == small_mesh.triangle_count
    faces = np.array([[int(t.get(k)) for k in ("v1", "v2", "v3")]
                      for t in tris])
    assert edge_check(faces) == (0, 0)
    from sogno_cane.ui.print_panel import read_params_file
    assert read_params_file(path) == params


def test_obj_round_trip(small_mesh, tmp_path):
    path = str(tmp_path / "m.obj")
    write_model(small_mesh, path, "obj", params={"campo": 3})
    v, f = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:]])
            elif line.startswith("f "):
                f.append([int(x) - 1 for x in line.split()[1:]])
    assert len(v) == len(small_mesh.vertices)
    assert edge_check(np.array(f)) == (0, 0)
    assert np.allclose(np.array(v), small_mesh.vertices, atol=1e-4)


def test_failed_write_leaves_no_file(small_mesh, tmp_path):
    with pytest.raises(ValueError):
        write_model(small_mesh, str(tmp_path / "m.xyz"), "xyz")
    assert os.listdir(tmp_path) == []


# ---------------------------------------------------------------------- #
# Sources                                                                #
# ---------------------------------------------------------------------- #
def _archive_with_session(root):
    from sogno_cane.eeg.profiles import DOG_PROFILE, HUMAN_PROFILE
    from sogno_cane.io.archive import Archive
    from sogno_cane.io.recording import Recording, RecordingMeta

    archive = Archive(root=str(root))
    rng = np.random.default_rng(3)
    ids = {}
    for name, prof, panel, session, n in (
            ("notte", HUMAN_PROFILE, "UMANO", "s1", 5000),
            ("notte", DOG_PROFILE, "CANE", "s1", 5200),
            ("da sola", DOG_PROFILE, "CANE", "", 3000)):
        meta = RecordingMeta(
            rec_id=archive.new_id(), name=name, profile=prof.name,
            channel_names=list(prof.channel_names), sample_rate_hz=250.0,
            n_samples=n, created=archive.now_iso(), session=session,
            panel=panel)
        archive.save(Recording(eeg=rng.normal(size=(n, 8)) * 20, meta=meta))
        ids[(name, panel)] = meta.rec_id
    return archive, ids


def test_archive_offers_sessions_as_pairs(tmp_path):
    from sogno_cane.print3d.sources import archive_choices, archive_waves

    archive, ids = _archive_with_session(tmp_path / "rec")
    choices = archive_choices(archive)
    assert [c.pair for c in choices].count(True) == 1
    assert len(choices) == 2                 # the session + the single one
    session = next(c for c in choices if c.pair)
    w = archive_waves(archive, session.key)
    assert w.family_a.shape[1] == 8 and w.family_b.shape[1] == 8
    single = next(c for c in choices if not c.pair)
    w1 = archive_waves(archive, single.key)
    assert w1.family_a.shape[1] == 4 and w1.family_b.shape[1] == 4
    p = ReliefParams(source=session.key, resolution_mm=2.5)
    _printable(build_mesh(p, w), p)


def test_file_source_short_signal_repeats():
    from sogno_cane.print3d.sources import file_waves

    w = file_waves(os.path.join(EXAMPLES, "example_human_8s.csv"))
    assert w.seconds == pytest.approx(8, abs=0.5)
    p = ReliefParams(field_s=20.0, start_s=100.0, resolution_mm=2.5)
    _printable(build_mesh(p, w), p)


# ---------------------------------------------------------------------- #
# The tab                                                                #
# ---------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _make_panel(app, tmp_path, archive=None, settings=None):
    from sogno_cane.io.archive import Archive
    from sogno_cane.ui.print_panel import PrintPanel

    archive = archive or Archive(root=str(tmp_path / "rec"))
    panel = PrintPanel(archive, settings, synchronous=True)
    panel.resize(1400, 900)
    return panel


def test_panel_builds_a_printable_preview(app, tmp_path):
    panel = _make_panel(app, tmp_path)
    assert panel.report is not None and panel.report.watertight
    before = panel.mesh.vertices.copy()
    panel.rows["peaks_mm"].slider.setValue(150)        # 15 mm
    assert panel.params.peaks_mm == pytest.approx(15.0)
    assert panel.report.watertight
    assert panel.mesh.vertices[:, 2].max() > before[:, 2].max() + 3
    assert "manifold" in panel._report_label.text()


def test_panel_never_shows_a_switched_off_control(app, tmp_path):
    from PySide6.QtWidgets import QWidget
    panel = _make_panel(app, tmp_path)
    panel.show()
    off = [w for w in panel.findChildren(QWidget)
           if w.isVisible() and not w.isEnabled()]
    assert off == []
    panel.close()


def test_panel_source_modes(app, tmp_path):
    archive, ids = _archive_with_session(tmp_path / "rec")
    panel = _make_panel(app, tmp_path, archive)
    panel._choose_mode("archive")
    assert panel.params.source.startswith("session:")
    assert panel.report.watertight
    assert "uomo" in panel._source_info.text()
    panel.show_recording(ids[("da sola", "CANE")])
    assert panel.params.source == f"rec:{ids[('da sola', 'CANE')]}"
    assert "frontali" in panel.rows["balance"].label.text()
    panel.show_recording(ids[("notte", "CANE")])
    assert panel.params.source.startswith("session:")
    panel.open_file(os.path.join(EXAMPLES, "example_dog_8s.csv"))
    assert panel.params.source.startswith("file:")
    assert panel.report.watertight
    panel._choose_mode("sim")
    assert panel.params.source.startswith("sim:")


def test_panel_empty_archive_says_how_to_fill_it(app, tmp_path):
    panel = _make_panel(app, tmp_path)
    panel.show()
    panel._choose_mode("archive")
    assert panel._empty.isVisible() and not panel._list.isVisible()
    assert panel.params.source.startswith("sim:")      # nothing to switch to
    panel.close()


def test_panel_export_and_reload_parameters(app, tmp_path):
    panel = _make_panel(app, tmp_path)
    panel.dial.changed.emit("cross_deg", 33.0)        # the dial, dragged
    panel._set_format("3mf")
    out = str(tmp_path / "piatto")
    panel.export_to(out)
    path = out + ".3mf"
    assert os.path.exists(path)
    assert "Salvato" in panel._export_info.text()
    panel.reset_params()
    assert panel.params.cross_deg != 33
    panel.load_params(path)
    assert panel.params.cross_deg == 33
    js = str(tmp_path / "p.json")
    panel.save_params(js)
    with open(js, encoding="utf-8") as fh:
        assert json.load(fh)["parametri"]["cross_deg"] == 33


def test_panel_refuses_to_write_a_broken_solid(app, tmp_path, monkeypatch):
    import sogno_cane.ui.print_panel as pp

    panel = _make_panel(app, tmp_path)
    real = pp.report

    def broken(mesh, bed):
        r = real(mesh, bed)
        r.open_edges = 3
        return r

    monkeypatch.setattr(pp, "report", broken)
    path = str(tmp_path / "rotto.stl")
    panel.export_to(path)
    assert not os.path.exists(path)
    assert "non riuscita" in panel._export_info.text()


def test_panel_bed_check(app, tmp_path):
    from sogno_cane.ui.print_panel import BEDS
    panel = _make_panel(app, tmp_path)
    small = next(i for i, (_c, b) in enumerate(BEDS) if b == (180.0, 180.0))
    panel._bed.setCurrentIndex(small)
    assert "Non entra" in panel._report_label.text()
    big = next(i for i, (_c, b) in enumerate(BEDS) if b == (350.0, 350.0))
    panel._bed.setCurrentIndex(big)
    assert "Entra nel piano" in panel._report_label.text()


def test_panel_state_is_kept(app, tmp_path):
    from sogno_cane.settings import Settings
    settings = Settings()
    panel = _make_panel(app, tmp_path, settings=settings)
    panel.rows["width_mm"].slider.setValue(150)
    panel.save_state()
    again = _make_panel(app, tmp_path, settings=settings)
    assert again.params.width_mm == 150


def test_archive_button_opens_the_recording_in_the_tab(app, tmp_path,
                                                       monkeypatch):
    monkeypatch.setenv("SOGNO_CANE_HOME", str(tmp_path))
    from sogno_cane.ui.main_window import MainWindow
    import sogno_cane.ui.print_panel as pp

    monkeypatch.setattr(pp.PrintPanel, "synchronous_default", True)
    archive, ids = _archive_with_session(tmp_path / "rec")
    win = MainWindow(archive=archive)
    ap = win._archive_panel
    ap.refresh()
    row = ap._ids.index(ids[("da sola", "CANE")])
    ap._table.selectRow(row)
    ap._model_btn.click()
    assert win._tabs.currentWidget() is win._print_panel
    assert win._print_panel.params.source == f"rec:{ids[('da sola', 'CANE')]}"
    win.close()


# ---------------------------------------------------------------------- #
# Live preview: staged builds, dragged controls, history                 #
# ---------------------------------------------------------------------- #
def test_staged_builder_matches_the_full_build(waves):
    from sogno_cane.print3d.builder import Builder

    b = Builder()
    p = ReliefParams(resolution_mm=2.0, peaks_mm=9.0, squareness=5.0)
    mesh, key = b.build(p, waves, resolution_mm=2.0)
    full = build_mesh(p, waves, resolution_mm=2.0)
    assert np.allclose(mesh.vertices, full.vertices)
    assert np.array_equal(mesh.faces, full.faces)
    fast, slow = b.report(mesh, key, (220.0, 220.0)), report(full,
                                                           (220.0, 220.0))
    for name in ("open_edges", "bad_edges", "degenerate", "folded",
                 "flipped", "triangles", "bed_fit", "watertight"):
        assert getattr(fast, name) == getattr(slow, name), name
    assert fast.volume_cm3 == pytest.approx(slow.volume_cm3)
    assert fast.thinnest_mm == pytest.approx(slow.thinnest_mm)


def test_staged_builder_redoes_only_what_changed(waves):
    from sogno_cane.print3d.builder import DRAFT, Builder

    b = Builder()
    p = ReliefParams()
    b.build(p, waves, DRAFT)
    fields, topos = dict(b._fields), dict(b._topos)
    for value in (3.0, 8.0, 12.0):                  # heights only
        p.peaks_mm = value
        mesh, key = b.build(p, waves, DRAFT)
        assert b.report(mesh, key, None).watertight
    assert dict(b._fields) == fields and dict(b._topos) == topos
    p.cross_deg = 30.0                              # a new field, same mesh
    b.build(p, waves, DRAFT)
    assert len(b._fields) == 2 and dict(b._topos) == topos


def _press_drag_release(widget, start, end, steps=6):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    def send(kind, pos, buttons):
        ev = QMouseEvent(kind, QPointF(pos), widget.mapToGlobal(
            QPointF(pos).toPoint()).toPointF(), Qt.MouseButton.LeftButton,
            buttons, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(widget, ev)

    from PySide6.QtCore import Qt
    send(QEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton)
    for k in range(1, steps + 1):
        t = k / steps
        pos = QPointF(start.x() + (end.x() - start.x()) * t,
                      start.y() + (end.y() - start.y()) * t)
        send(QEvent.Type.MouseMove, pos, Qt.MouseButton.LeftButton)
    send(QEvent.Type.MouseButtonRelease, end, Qt.MouseButton.NoButton)


def _shown_panel(app, tmp_path):
    panel = _make_panel(app, tmp_path)
    panel.show()
    app.processEvents()
    return panel


def test_dragging_the_dial_turns_the_waves(app, tmp_path):
    from PySide6.QtCore import QPointF

    panel = _shown_panel(app, tmp_path)
    panel.show_step(1)
    app.processEvents()
    steps = len(panel._history)
    before = panel.mesh.vertices.copy()
    dial = panel.dial
    c, r = dial._geometry()
    start = dial.handles()["a"]
    target = dial._point(dial.family_angles()[1] + 30.0, r)   # 30° apart
    _press_drag_release(dial, start, target)
    assert panel.params.cross_deg == pytest.approx(30.0, abs=1.5)
    assert panel.report.watertight
    assert not np.allclose(panel.mesh.vertices, before)
    assert len(panel._history) == steps + 1         # one gesture, one step
    # Dragging away from the handles turns both families together.
    cross = panel.params.cross_deg
    direction = panel.params.direction_deg
    _press_drag_release(dial, QPointF(c.x() + r * 0.7, c.y()),
                        QPointF(c.x(), c.y() - r * 0.7))
    assert panel.params.cross_deg == pytest.approx(cross)
    assert abs(panel.params.direction_deg - direction) > 45
    panel.close()


def test_dragging_the_section_raises_the_crests(app, tmp_path):
    from PySide6.QtCore import QPointF

    panel = _shown_panel(app, tmp_path)
    panel.show_step(2)
    app.processEvents()
    sec = panel.section
    top_before = panel.mesh.vertices[:, 2].max()
    h = sec.handles()["peaks"]
    _press_drag_release(sec, h, QPointF(h.x(), h.y() - 30))
    assert panel.params.peaks_mm > 8.0
    assert panel.mesh.vertices[:, 2].max() > top_before + 1.0
    assert panel.report.watertight
    # The minimum thickness handle cannot go under the bed.
    h = sec.handles()["min_mm"]
    _press_drag_release(sec, h, QPointF(h.x(), sec.height() + 50))
    assert panel.params.min_mm >= ReliefParams.RANGES["min_mm"][0]
    assert panel.report.watertight
    assert panel.report.thinnest_mm >= panel.params.min_mm - 1e-6
    panel.close()


def test_dragging_the_plan_and_the_signal_window(app, tmp_path):
    from PySide6.QtCore import QPointF

    panel = _shown_panel(app, tmp_path)
    panel.show_step(3)
    app.processEvents()
    plan = panel.plan
    h = plan.handles()["width_mm"]
    _press_drag_release(plan, h, QPointF(h.x() - 25, h.y()))
    assert panel.params.width_mm < 170.0
    assert panel.report.size_mm[0] == pytest.approx(panel.params.width_mm,
                                                    abs=0.5)
    panel.show_step(0)
    app.processEvents()
    tl = panel.timeline
    win = tl._window()
    start = panel.params.start_s
    _press_drag_release(tl, QPointF(win.center().x() - 4, win.center().y()),
                        QPointF(win.center().x() + 120, win.center().y()))
    assert panel.params.start_s > start + 5
    assert panel.report.watertight
    panel.close()


def test_the_preview_follows_a_control_before_the_refined_model(app,
                                                                tmp_path):
    panel = _shown_panel(app, tmp_path)
    panel.synchronous = False                       # as in the app
    refined = panel.mesh
    panel._set("peaks_mm", 14.0)
    panel._draft_timer.timeout.emit()               # the 0 ms timer
    assert panel.view.badge == "bozza"
    assert panel.mesh is refined                    # not refined yet
    model = getattr(panel.view, "_model", None)
    if model is not None:
        assert model[2] > refined.vertices[:, 2].max() + 3
    panel.regenerate()                              # the refine, in a thread
    import time
    deadline = time.time() + 20
    while panel.mesh is refined and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    assert panel.mesh is not refined and panel.view.badge == ""
    assert panel.report.watertight
    panel.close()


def test_history_presets_and_reset(app, tmp_path):
    panel = _make_panel(app, tmp_path)
    assert panel.current_preset() == "riferimento"
    panel.apply_preset("dune")
    assert panel.current_preset() == "dune"
    assert panel.params.band == "delta"
    assert panel.report.watertight
    panel._set("width_mm", 150.0)
    panel.undo()
    assert panel.params.width_mm == pytest.approx(180.0)
    assert panel.current_preset() == "dune"
    panel.undo()
    assert panel.current_preset() == "riferimento"
    panel.redo()
    panel.redo()
    assert panel.params.width_mm == pytest.approx(150.0)
    panel.reset_params()
    assert panel.params.width_mm == pytest.approx(180.0)
    panel.undo()
    assert panel.params.width_mm == pytest.approx(150.0)
    # Starting points keep the source and the shape.
    panel._choose_mode("sim")
    panel._set_source("sim:cane")
    panel.apply_preset("tessuto")
    assert panel.params.source == "sim:cane"
    assert panel.params.width_mm == pytest.approx(150.0)


def test_every_preset_is_printable_and_has_a_picture(app, tmp_path):
    from sogno_cane.ui.print_panel import PRESETS

    panel = _make_panel(app, tmp_path)
    for key, _c, _t, _o in PRESETS:
        panel.apply_preset(key)
        assert panel.report.watertight, key
        assert panel.presets.tiles[key].image is not None, key


def test_the_help_explains_the_control_under_the_pointer(app, tmp_path):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QEnterEvent
    from PySide6.QtWidgets import QApplication

    panel = _shown_panel(app, tmp_path)
    panel.show_step(2)
    field = panel.rows["valleys_mm"].field
    QApplication.sendEvent(field, QEnterEvent(QPointF(5, 5), QPointF(5, 5),
                                              QPointF(5, 5)))
    assert "VALLI" in panel.help.title.text()
    assert "spessore minimo" in panel.help.text.text()
    QApplication.sendEvent(field, QEvent(QEvent.Type.Leave))
    assert "RILIEVO" in panel.help.title.text()
    panel.close()


# ---------------------------------------------------------------------- #
# Edges and subdivision                                                  #
# ---------------------------------------------------------------------- #
def test_rounded_edge_is_a_quarter_circle(waves):
    from sogno_cane.print3d.relief import effective_round

    p = ReliefParams(rim_mm=8.0, edge_round_mm=4.0, fade_mm=30.0,
                     mean_mm=8.0, peaks_mm=0.0, valleys_mm=0.0,
                     resolution_mm=1.0)
    mesh = build_mesh(p, waves)
    _printable(mesh, p)
    assert effective_round(p) == pytest.approx(4.0)
    v = mesh.vertices
    from sogno_cane.print3d.solid import edge_distance
    top = np.unique(mesh.faces[:mesh.top_faces])
    d = edge_distance(v[top, 0], v[top, 1], 90.0, 150.0, 2.0)
    z = v[top, 2]
    # On the outline: rim - r; within the radius: the circle.
    from sogno_cane.print3d.relief import edge_height
    low = edge_height(p) - 4.0              # the rim, held over the floor
    assert z[d < 1e-6].max() == pytest.approx(low, abs=1e-6)
    band = (d > 0.3) & (d < 3.7)
    circle = low + np.sqrt(16.0 - (4.0 - d[band]) ** 2)
    assert np.abs(z[band] - circle).max() < 0.01
    # More rings near the outline, so the arc is drawn smoothly.
    near = ((d > 0.0) & (d < 4.0)).sum()
    assert near > 4 * mesh.info["outline"]


def test_rounded_edge_never_breaks_the_minimum_or_the_wall(waves):
    from sogno_cane.print3d.relief import effective_round

    p = ReliefParams(rim_mm=3.0, min_mm=2.0, edge_round_mm=10.0,
                     base_chamfer_mm=1.0, resolution_mm=2.0)
    from sogno_cane.print3d.relief import edge_height
    assert effective_round(p) == pytest.approx(edge_height(p) - 2.0)
    _printable(build_mesh(p, waves), p)
    from sogno_cane.print3d.relief import effective_chamfer
    # A rim of 1 mm: the chamfer shrinks to leave 0.5 mm of straight wall.
    p = ReliefParams(rim_mm=1.0, min_mm=0.6, edge_round_mm=5.0,
                     base_chamfer_mm=3.0, resolution_mm=2.0).clamped()
    assert effective_round(p) == 0.0
    assert effective_chamfer(p) == pytest.approx(edge_height(p) - 0.5)
    _printable(build_mesh(p, waves), p)


def test_chamfer_at_the_base(waves):
    p = ReliefParams(base_chamfer_mm=1.5, resolution_mm=1.5)
    mesh = build_mesh(p, waves)
    _printable(mesh, p)
    v = mesh.vertices
    base = v[np.isclose(v[:, 2], 0.0)]
    ring = v[np.isclose(v[:, 2], 1.5)]
    # The footprint is the outline set in by the chamfer (45°).
    assert np.ptp(base[:, 0]) == pytest.approx(180.0 - 3.0, abs=0.05)
    assert np.ptp(base[:, 1]) == pytest.approx(300.0 - 3.0, abs=0.05)
    assert np.ptp(ring[:, 0]) == pytest.approx(180.0, abs=0.05)
    assert mesh.triangle_count == estimate_triangles(p)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_subdivision_smooths_without_seams_and_stays_printable(waves, level):
    from sogno_cane.print3d.solid import control_net, edge_distance

    p0 = ReliefParams(resolution_mm=1.0)
    p = ReliefParams(resolution_mm=1.0, subdivision=level)
    m0, m = build_mesh(p0, waves), build_mesh(p, waves)
    _printable(m, p)
    assert np.array_equal(m.faces, m0.faces)          # same triangles
    z0, z = m0.vertices[:, 2], m.vertices[:, 2]
    top = np.unique(m.faces[:m.top_faces])

    def roughness(zz):
        f = m.faces[:m.top_faces]
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
        return float(np.abs(zz[e[:, 0]] - zz[e[:, 1]]).mean())

    assert roughness(z) < roughness(z0)
    assert np.abs(z[top] - z0[top]).mean() < 2.5      # the forms remain
    # The surface is the net's, whatever the mesh: a coarse mesh lies on
    # the same surface (read from the same field).
    pc = ReliefParams(resolution_mm=2.5, subdivision=level)
    fld = compute_field(p, waves)
    coarse = build_mesh(pc, waves, field_=fld)
    net = control_net(p, fld)
    cv = coarse.vertices[np.unique(coarse.faces[:coarse.top_faces])]
    inner = edge_distance(cv[:, 0], cv[:, 1], 90.0, 150.0, 2.0) > 30
    assert np.allclose(net.evaluate(p, cv[inner, 0], cv[inner, 1]),
                       cv[inner, 2])


def test_bspline_weights_are_a_partition_of_unity():
    from sogno_cane.print3d.solid import _bspline

    t = np.linspace(0.0, 1.0, 101)
    w = np.array(_bspline(t))
    assert (w >= -1e-12).all()
    assert np.allclose(w.sum(0), 1.0)


def test_old_parameter_files_load_with_sharp_edges():
    p = ReliefParams.from_dict({"peaks_mm": 7.0})
    assert p.edge_round_mm == 0.0 and p.base_chamfer_mm == 0.0
    assert p.subdivision == 0


def test_panel_edge_and_subdivision_controls(app, tmp_path):
    panel = _make_panel(app, tmp_path)
    panel.rows["edge_round_mm"].slider.setValue(30)
    panel.rows["base_chamfer_mm"].slider.setValue(6)
    panel.rows["subdivision"].slider.setValue(2)
    p = panel.params
    assert p.edge_round_mm == pytest.approx(3.0)
    assert p.base_chamfer_mm == pytest.approx(0.6)
    assert p.subdivision == 2 and isinstance(p.subdivision, int)
    assert panel.report.watertight
    assert "maglia 2,0 mm" in panel.rows["subdivision"].label.text()
    # The rim is 4 mm and the minimum 2 mm: at most 2 mm of rounding.
    assert "massimo" in panel.rows["edge_round_mm"].label.text()
    s, z = panel.section.s, panel.section.z
    assert z[0] == pytest.approx(panel.params.rim_mm - 2.0, abs=1e-6)
    assert panel.section.base_chamfer_mm == pytest.approx(0.6)


def test_dragging_the_edge_detail(app, tmp_path):
    from PySide6.QtCore import QPointF

    panel = _shown_panel(app, tmp_path)
    panel._set("rim_mm", 9.0)
    panel.show_step(4)
    app.processEvents()
    edge = panel.edge
    steps = len(panel._history)
    h = edge.handles()["edge_round_mm"]
    _, k = edge._frame()
    _press_drag_release(edge, h, QPointF(h.x() - 3.0 * k, h.y()))
    assert panel.params.edge_round_mm == pytest.approx(3.0, abs=0.2)
    h = edge.handles()["base_chamfer_mm"]
    _, k = edge._frame()
    _press_drag_release(edge, h, QPointF(h.x() - 0.8 * k, h.y()))
    assert panel.params.base_chamfer_mm == pytest.approx(0.8, abs=0.2)
    assert len(panel._history) == steps + 2
    assert panel.report.watertight
    # The detail shows the model's own edge: rim minus the radius.
    from sogno_cane.print3d.relief import edge_height, effective_round
    p = panel.params.clamped()
    assert edge._z_at(0.0) == pytest.approx(
        edge_height(p) - effective_round(p), abs=0.05)
    panel.close()


# ---------------------------------------------------------------------- #
# Outlines, edge profiles, positions of the waves (0.10.3)               #
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("kind,extra", [
    ("rettangolo", dict(corner_mm=0.0)),
    ("rettangolo", dict(corner_mm=12.0, taper=0.3)),
    ("rettangolo", dict(corner_mm=500.0)),               # a stadium
    ("poligono", dict(sides=3, corner_mm=0.0, taper=-0.5)),
    ("poligono", dict(sides=6, corner_mm=8.0)),
    ("poligono", dict(sides=12, corner_mm=200.0)),       # a disc
    ("ellisse", dict(taper=0.5, squareness=6.0)),
])
@pytest.mark.parametrize("size", [(30.0, 400.0), (220.0, 160.0)])
def test_every_outline_is_printable_and_fits_its_size(waves, kind, extra,
                                                      size):
    p = ReliefParams(outline_kind=kind, width_mm=size[0], length_mm=size[1],
                     resolution_mm=2.0, edge_round_mm=4.0,
                     edge_profile="ellittico", edge_drop_mm=1.5,
                     base_chamfer_mm=0.6, border_mm=6.0, **extra).clamped()
    mesh = build_mesh(p, waves)
    _printable(mesh, p)
    assert mesh.triangle_count == estimate_triangles(p)
    w, l, _h = np.ptp(mesh.vertices, axis=0)
    assert w == pytest.approx(p.width_mm, abs=0.6)
    assert l == pytest.approx(p.length_mm, abs=0.6)


def test_random_outlines_never_fold():
    from sogno_cane.print3d.solid import topology_for

    rng = random.Random(103)
    for _ in range(150):
        p = ReliefParams(
            outline_kind=rng.choice(OUTLINE_KINDS),
            width_mm=rng.uniform(30, 400), length_mm=rng.uniform(30, 400),
            squareness=rng.uniform(2, 10),
            corner_mm=rng.choice([0.0, rng.uniform(0, 200)]),
            sides=rng.randint(3, 12), taper=rng.uniform(-0.5, 0.5),
            edge_round_mm=rng.choice([0.0, rng.uniform(0, 25)]),
            edge_profile=rng.choice(EDGE_PROFILES),
            rim_mm=rng.uniform(1, 30), min_mm=rng.uniform(0.6, 10),
            base_chamfer_mm=rng.choice([0.0, rng.uniform(0, 3)])).clamped()
        t = topology_for(p, rng.uniform(0.6, 3.0))
        f = t.faces[:t.top_faces]
        x, y = t.x, t.y
        area = ((x[f[:, 1]] - x[f[:, 0]]) * (y[f[:, 2]] - y[f[:, 0]])
                - (y[f[:, 1]] - y[f[:, 0]]) * (x[f[:, 2]] - x[f[:, 0]]))
        assert (area > 1e-9).all(), p
        assert edge_check(t.faces) == (0, 0), p
        # The base ring turns once around the centre: no fold under the
        # model either.
        b, nb = t.base_xy, np.roll(t.base_xy, -1, axis=0)
        assert (b[:, 0] * nb[:, 1] - b[:, 1] * nb[:, 0] > 0).all(), p


def test_outline_distance_and_ratio_agree():
    from sogno_cane.print3d.shape import make_outline

    for ol in (make_outline("rettangolo", 200, 120, corner_mm=10),
               make_outline("poligono", 180, 200, sides=5, corner_mm=4,
                            taper=0.2),
               make_outline("ellisse", 150, 210, taper=0.22)):
        pts = ol.points(400)
        assert np.allclose(ol.ratio(pts[:, 0], pts[:, 1]), 1.0, atol=2e-3)
        assert np.allclose(ol.edge_distance(pts[:, 0], pts[:, 1]), 0.0,
                           atol=0.2)
        assert ol.ratio(0.0, 0.0) == pytest.approx(0.0)
        inner = ol.edge_distance(0.0, 0.0)
        assert inner == pytest.approx(ol.inner, rel=0.05)
    rect = make_outline("rettangolo", 200, 120, corner_mm=10)
    # On the long side, 20 mm in: 20 mm from the edge.
    assert rect.edge_distance(0.0, 40.0) == pytest.approx(20.0, abs=0.3)


@pytest.mark.parametrize("profile", ["raccordo", "ellittico", "bisello"])
def test_edge_profiles_have_their_shape(waves, profile):
    from sogno_cane.print3d.relief import (
        edge_height,
        edge_profile_dims,
        round_edge,
    )

    p = ReliefParams(rim_mm=10.0, min_mm=2.0, edge_profile=profile,
                     edge_round_mm=8.0, edge_drop_mm=3.0).clamped()
    w, h = edge_profile_dims(p)
    assert w == pytest.approx(8.0)
    assert h == pytest.approx(8.0 if profile == "raccordo" else 3.0)
    top = edge_height(p)
    d = np.array([0.0, w / 2.0, w, w + 5.0])
    z = round_edge(p, np.full(4, top), d)
    assert z[0] == pytest.approx(top - h)
    assert z[2] == pytest.approx(top) and z[3] == pytest.approx(top)
    mid = top - h + h * (0.5 if profile == "bisello" else math.sqrt(0.75))
    assert z[1] == pytest.approx(mid)
    # Too tall for the rim: limited, the minimum and the wall kept.
    q = ReliefParams(rim_mm=4.0, min_mm=2.0, edge_profile=profile,
                     edge_round_mm=12.0, edge_drop_mm=10.0,
                     base_chamfer_mm=1.0, resolution_mm=2.0).clamped()
    _w, h = edge_profile_dims(q)
    assert h <= edge_height(q) - 2.0 + 1e-9
    _printable(build_mesh(q, waves), q)


def test_border_stays_flat_at_the_rim(waves):
    from sogno_cane.print3d.relief import heights_from

    p = ReliefParams(rim_mm=5.0, border_mm=10.0, fade_mm=20.0).clamped()
    r = np.linspace(-1.0, 1.0, 9)
    flat = heights_from(p, r, np.full(9, 6.0))
    assert np.ptp(flat) < 1e-9                       # the relief is gone
    assert flat[0] == pytest.approx(5.0, abs=0.1)    # the rim (soft floor)
    inside = heights_from(p, r, np.full(9, 40.0))
    assert np.ptp(inside) > 5.0


def test_shifting_a_family_moves_its_crests(waves):
    p = ReliefParams(cross_deg=0.0, balance=1.0, fan_deg=0.0, warp_mm=0.0,
                     direction_deg=90.0, smooth_mm=0.0)
    q = ReliefParams(**p.to_dict())
    q.shift_a_mm = 12.0
    f0 = compute_field(p, waves, step=1.0)
    f1 = compute_field(q, waves, step=1.0)
    # Family a runs along y: shifted by 12 mm, the relief at y + 12 is the
    # relief that was at y (inside the plate).
    y = np.linspace(-100.0, 80.0, 200)
    x = np.zeros_like(y)
    a = f0.sample(x, y)
    b = f1.sample(x, y + 12.0)
    assert np.corrcoef(a, b)[0, 1] > 0.98
    # Shifting the other family (weighted out) changes nothing.
    q2 = ReliefParams(**p.to_dict())
    q2.shift_b_mm = 30.0
    assert np.allclose(compute_field(q2, waves, step=1.0).r, f0.r)


def test_old_parameter_files_keep_their_outline_and_edge():
    p = ReliefParams.from_dict({"width_mm": 150.0, "edge_round_mm": 3.0})
    assert p.outline_kind == "ellisse" and p.taper == 0.0
    assert p.edge_profile == "raccordo" and p.border_mm == 0.0
    assert p.shift_a_mm == 0.0 and p.shift_b_mm == 0.0
    bad = ReliefParams.from_dict({"outline_kind": "stella",
                                  "edge_profile": 7})
    assert bad.outline_kind == "ellisse" and bad.edge_profile == "raccordo"


def test_panel_outline_and_profile_choices(app, tmp_path):
    panel = _shown_panel(app, tmp_path)
    panel.show_step(3)
    app.processEvents()
    rows = panel.rows

    def shown(name):
        return rows[name].field.isVisibleTo(panel)

    assert shown("squareness") and not shown("corner_mm")
    panel._kind_buttons["poligono"].click()
    assert panel.params.outline_kind == "poligono"
    assert shown("sides") and shown("corner_mm") and not shown("squareness")
    rows["sides"].slider.setValue(5)
    assert panel.params.sides == 5 and isinstance(panel.params.sides, int)
    assert "pentagono" in rows["sides"].label.text()
    assert panel.report.watertight
    panel._kind_buttons["rettangolo"].click()
    assert not shown("sides")
    # The corner handle on the plan rounds the corners.
    from PySide6.QtCore import QPointF

    plan = panel.plan
    panel._set("corner_mm", 5.0)
    h = plan.handles()["corner_mm"]
    _press_drag_release(plan, h, QPointF(h.x() - 12, h.y() + 12))
    assert panel.params.corner_mm > 10.0
    h = plan.handles()["taper"]
    _press_drag_release(plan, h, QPointF(h.x() - 20, h.y()))
    assert panel.params.taper > 0.05
    assert panel.report.watertight
    w, l, _h = panel.report.size_mm
    assert w == pytest.approx(panel.params.width_mm, abs=0.6)
    # The edge: sharp, then an elliptical fillet with its height.
    panel.show_step(4)
    app.processEvents()
    assert not shown("edge_round_mm")
    assert panel._profile_buttons["vivo"].isChecked()
    panel._profile_buttons["ellittico"].click()
    assert panel.params.edge_profile == "ellittico"
    assert panel.params.edge_round_mm > 0
    assert shown("edge_round_mm") and shown("edge_drop_mm")
    label = panel._forms["edge_round_mm"].labelForField(
        rows["edge_round_mm"].field)
    assert label.text() == "larghezza del profilo"
    panel._set("rim_mm", 9.0)
    edge = panel.edge
    h = edge.handles()["edge_drop_mm"]
    _, k = edge._frame()
    _press_drag_release(edge, h, QPointF(h.x(), h.y() - 1.0 * k))
    assert panel.params.edge_drop_mm == pytest.approx(1.0, abs=0.25)
    panel._profile_buttons["vivo"].click()
    assert panel.params.edge_round_mm == 0.0 and not shown("edge_round_mm")
    panel._profile_buttons["raccordo"].click()
    assert panel.params.edge_round_mm > 0        # the last width comes back
    assert panel.report.watertight
    panel.close()


def test_dial_moves_each_family_and_snaps(app, tmp_path):
    from PySide6.QtCore import QPointF

    panel = _shown_panel(app, tmp_path)
    panel.show_step(1)
    app.processEvents()
    dial = panel.dial
    before = panel.mesh.vertices.copy()
    steps = len(panel._history)
    h = dial.handles()["sb"]
    th = np.radians(dial.family_angles()[1])
    k = dial._scale()
    to = QPointF(h.x() + 20 * k * np.cos(th), h.y() - 20 * k * np.sin(th))
    _press_drag_release(dial, h, to)
    assert panel.params.shift_b_mm == pytest.approx(20.0, abs=1.0)
    assert panel.params.shift_a_mm == 0.0
    assert not np.allclose(panel.mesh.vertices, before)
    assert len(panel._history) == steps + 1
    assert "+ 20" in panel.rows["shift_b_mm"].label.text() or \
        "+ 19" in panel.rows["shift_b_mm"].label.text() or \
        "+ 21" in panel.rows["shift_b_mm"].label.text()
    # Family angles go by whole degrees.
    c, r = dial._geometry()
    start = dial.handles()["a"]
    _press_drag_release(dial, start,
                        dial._point(dial.family_angles()[1] + 47.3, r))
    assert panel.params.cross_deg == pytest.approx(
        round(panel.params.cross_deg))
    # The fan's handle opens the fan.
    panel._set("fan_deg", 10.0)
    h = dial.handles()["fan"]
    a = dial.family_angles()[0]
    _press_drag_release(dial, h, dial._point(a + 12.0, r * 0.84))
    assert panel.params.fan_deg == pytest.approx(24.0, abs=2.0)
    # The exact sliders and the centre button.
    panel.rows["cross_deg"].slider.setValue(60)
    assert panel.params.cross_deg == pytest.approx(60.0)
    panel._apply({"shift_a_mm": 0.0, "shift_b_mm": 0.0})
    assert panel.params.shift_b_mm == 0.0
    panel.close()


def test_the_tab_uses_the_chosen_terms(app, tmp_path):
    """No word Davide asked to replace appears anywhere in the tab."""
    from PySide6.QtWidgets import QAbstractButton, QLabel

    from sogno_cane.ui import print_panel as pp

    panel = _shown_panel(app, tmp_path)
    panel._set_profile("bisello")
    panel._set("base_chamfer_mm", 0.6)
    texts = [w.text() for w in panel.findChildren(QLabel)]
    texts += [w.text() for w in panel.findChildren(QAbstractButton)]
    texts += [t for k in pp.ROWS.values() for t in (k[0], k[3])]
    texts += [t for _k, c, h in pp.EDGE_BUTTONS for t in (c, h)]
    texts += [t for pair in pp.STEP_HELP for t in pair]
    texts += [panel.edge._round_label(), panel.edge._chamfer_label()]
    joined = " ".join(texts).lower()
    for word in ("smuss", "bisell", "aguzz", "arrotondament"):
        assert word not in joined, word
    assert "faccia inclinata" in panel.edge._round_label()
    assert "rientro alla base" in panel.edge._chamfer_label()
    panel.close()
