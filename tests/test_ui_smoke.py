"""Headless (offscreen) smoke tests for the Qt UI.

Skipped automatically if PySide6 cannot start an offscreen platform.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    a = QApplication.instance() or QApplication([])
    yield a


def test_main_window_builds(app, tmp_path, monkeypatch):
    monkeypatch.setenv("SOGNO_CANE_HOME", str(tmp_path))
    from sogno_cane.io.archive import Archive
    from sogno_cane.ui.main_window import MainWindow
    from sogno_cane.ui.theme import apply_theme

    apply_theme(app)
    win = MainWindow(archive=Archive(root=str(tmp_path / "rec")))
    win.show()
    assert win._tabs.count() == 4
    assert {win._tabs.tabText(i) for i in range(4)} == {
        "STUDIO", "MAPPATURA", "ARCHIVIO", "STAMPA 3D",
    }
    win.close()


def test_midi_channels_displayed_one_based(app):
    """Channel spinboxes show 1-16 (Ableton style) but store 0-15 on the wire."""
    from PySide6.QtWidgets import QSpinBox
    from sogno_cane.midi.presets import rich_vocabulary_preset
    from sogno_cane.ui.mapping_panel import MappingPanel

    b = rich_vocabulary_preset()
    panel = MappingPanel(b, "T")
    boxes = [
        sb for sb in panel.findChildren(QSpinBox)
        if sb.minimum() == 1 and sb.maximum() == 16
    ]
    assert boxes, "channel spinboxes must be 1..16"
    # per-channel band voices live on internal channels 0..7 -> shown as 1..8
    displayed = {sb.value() for sb in boxes}
    assert {v.midi_channel + 1 for v in b.per_channel_band.voices} <= displayed
    # Setting a box to displayed value 11 must store internal channel 10.
    boxes[0].setValue(11)
    stored = (
        [v.midi_channel for v in b.per_channel_band.voices]
        + [v.midi_channel for v in b.per_channel_cc.voices]
        + [b.threshold.channel, b.coherence.channel, b.markov.channel]
        + [r.midi_channel for r in b.clips.rules]
    )
    assert 10 in stored, "display 11 must map to internal channel 10"


def test_app_icon_present(app):
    import os
    from sogno_cane.ui.theme import app_icon, icon_path
    assert os.path.exists(icon_path()), "icon.ico must ship in assets"
    assert not app_icon().isNull()


def test_config_save_load_via_window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("SOGNO_CANE_HOME", str(tmp_path))
    from sogno_cane import config as appconfig
    from sogno_cane.io.archive import Archive
    from sogno_cane.ui.main_window import MainWindow

    win = MainWindow(archive=Archive(root=str(tmp_path / "rec")))
    # Mutate a value, save, mutate again, then load and confirm restore.
    win._human.bundle.markov.scale = "lydian"
    cfg = appconfig.build_config(win._collect_devices())
    p = tmp_path / "configs" / "t.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    appconfig.save_config(str(p), cfg)
    win._human.bundle.markov.scale = "blues"
    appconfig.apply_bundle_config(
        win._human.bundle, appconfig.load_config(str(p))["devices"]["human"]["bundle"]
    )
    win._rebuild_mapping_tabs()
    assert win._human.bundle.markov.scale == "lydian"
    win.close()


def test_record_and_archive_flow(app, tmp_path, monkeypatch):
    monkeypatch.setenv("SOGNO_CANE_HOME", str(tmp_path))
    from PySide6.QtCore import QEventLoop, QTimer
    from sogno_cane.io.archive import Archive
    from sogno_cane.ui.main_window import MainWindow

    arc = Archive(root=str(tmp_path / "rec"))
    win = MainWindow(archive=arc)
    win.show()

    def pump(ms):
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    win._human._toggle_stream()
    win._human._start_record()
    pump(700)
    win._human._stop_record(save=True)
    pump(100)
    assert len(arc.list()) >= 1
    win._stop_all()
    win.close()


def test_playback_via_device(app, tmp_path, monkeypatch):
    import numpy as np
    from PySide6.QtCore import QEventLoop, QTimer
    from sogno_cane.io.archive import Archive
    from sogno_cane.io.loaders import LoadedEEG
    from sogno_cane.ui.main_window import MainWindow

    win = MainWindow(archive=Archive(root=str(tmp_path / "rec")))
    loaded = LoadedEEG(
        data=np.random.default_rng(0).normal(0, 20, (500, 8)),
        sample_rate_hz=250.0,
        channel_names=[f"c{i}" for i in range(8)],
        source_name="synthetic.csv",
    )
    win._dog.play_loaded(loaded, autostart=True)

    def pump(ms):
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    pump(400)
    assert win._dog.is_streaming
    win._stop_all()
    win.close()
