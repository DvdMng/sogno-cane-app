"""The model to print, seen as an object on the printer's bed.

A matte, evenly lit solid (a key light from the upper left, a soft fill
from the opposite side, nothing glossy), on the bed drawn as its outline
and a 10 mm grid, so the size reads at a glance. The mouse turns the view
(left button), moves it (right button or Shift), brings it closer (wheel);
a double click goes back to the view of three quarters. ``set_view`` gives
the fixed views (tre quarti, dall'alto, di lato).

Where OpenGL is missing (and in the offscreen tests) the QPainter view
shows the model from above, shaded the same way.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMatrix4x4,
    QPainter,
    QPen,
    QVector3D,
)
from PySide6.QtWidgets import QWidget

from sogno_cane.print3d.solid import Mesh
from sogno_cane.ui.landscape_gl import gl_available
from sogno_cane.ui.theme import ACCENT_CYAN, BG_DEEP, BORDER_DIM, TEXT, TEXT_DIM

try:
    from PySide6.QtOpenGL import (
        QOpenGLBuffer,
        QOpenGLFramebufferObject,
        QOpenGLFramebufferObjectFormat,
        QOpenGLShader,
        QOpenGLShaderProgram,
    )
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
except ImportError:                  # a runtime without Qt's OpenGL modules
    QOpenGLWidget = None

_GL_FLOAT = 0x1406
_GL_LINES = 0x0001
_GL_TRIANGLES = 0x0004
_GL_DEPTH_TEST = 0x0B71
_GL_BLEND = 0x0BE2
_GL_CULL_FACE = 0x0B44
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_COLOR_BUFFER_BIT = 0x4000
_GL_DEPTH_BUFFER_BIT = 0x0100
_GL_LEQUAL = 0x0203
_GL_FRAMEBUFFER = 0x8D40
_GL_READ_FRAMEBUFFER = 0x8CA8
_GL_DRAW_FRAMEBUFFER = 0x8CA9
_GL_NEAREST = 0x2600
_SAMPLES = 4

MODEL_COLOUR = "#E9E3EC"     # the material: a warm off-white
VIEWS = {
    "tre quarti": (-35.0, 38.0),
    "dall'alto": (0.0, 89.0),
    "di lato": (-90.0, 6.0),
}
NAVIGATION_HINT = ("trascina: ruota · tasto destro o Maiusc: sposta · "
                   "rotella: avvicina · doppio clic: vista iniziale")

_VERTEX = """
attribute vec3 a_pos;
attribute vec3 a_nrm;
uniform mat4 u_mvp;
varying vec3 v_nrm;
varying float v_z;
void main() {
    v_nrm = a_nrm;
    v_z = a_pos.z;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_FRAGMENT = """
varying vec3 v_nrm;
varying float v_z;
uniform float u_iso;
uniform vec3 u_isocol;
uniform vec3 u_key;
uniform vec3 u_fill;
uniform vec3 u_colour;
uniform vec4 u_flat;
void main() {
    if (u_flat.a > 0.0) {
        gl_FragColor = u_flat;
        return;
    }
    vec3 n = normalize(v_nrm);
    float key = max(dot(n, u_key), 0.0);
    float fill = max(dot(n, u_fill), 0.0);
    float sky = 0.5 + 0.5 * n.z;
    float light = 0.16 + 0.62 * key + 0.14 * fill + 0.12 * sky;
    vec3 col = u_colour * light;
    if (u_iso > 0.0 && n.z > 0.15) {
        float q = v_z / u_iso;
        float d = abs(fract(q + 0.5) - 0.5);
        float w = max(fwidth(q), 1e-4);
        float line = 1.0 - smoothstep(0.0, 1.3 * w, d);
        col = mix(col, u_isocol, 0.8 * line);
    }
    gl_FragColor = vec4(col, 1.0);
}
"""

_KEY = np.array([-0.45, 0.55, 0.70])
_FILL = np.array([0.6, -0.4, 0.35])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def render_arrays(mesh: Mesh) -> np.ndarray:
    """(triangles * 3, 6) float32: position and normal of every corner.
    The top is smooth (normals averaged over its own triangles), the wall
    and the base are flat, so the rim keeps its edge."""
    v = mesh.vertices
    f = mesh.faces
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    top = f[:mesh.top_faces]
    # Sum of the face normals around each vertex (bincount: much faster
    # than np.add.at, which matters while a control is being dragged).
    idx = top.reshape(-1)
    tfn = np.repeat(fn[:mesh.top_faces], 3, axis=0)
    vn = np.stack([np.bincount(idx, weights=tfn[:, c], minlength=len(v))
                   for c in range(3)], axis=1)
    length = np.linalg.norm(vn, axis=1, keepdims=True)
    length[length < 1e-12] = 1.0
    vn /= length
    flat = fn[mesh.top_faces:]
    flen = np.linalg.norm(flat, axis=1, keepdims=True)
    flen[flen < 1e-12] = 1.0
    flat = flat / flen
    pos = v[f].reshape(-1, 3)
    nrm = np.concatenate([vn[top].reshape(-1, 3),
                          np.repeat(flat, 3, axis=0)])
    return np.ascontiguousarray(
        np.concatenate([pos, nrm], axis=1), dtype=np.float32)


def bed_lines(bed: tuple[float, float] | None, model_extent: float
              ) -> np.ndarray:
    """(segments * 2, 6) float32 lines at z = 0: the bed outline and a
    10 mm grid over it (normals unused)."""
    if bed is None:
        half_w = half_h = max(60.0, model_extent * 0.65)
    else:
        half_w, half_h = bed[0] / 2.0, bed[1] / 2.0
    segs = []
    x = -half_w
    while x <= half_w + 1e-6:
        segs.append(((x, -half_h), (x, half_h)))
        x += 10.0
    y = -half_h
    while y <= half_h + 1e-6:
        segs.append(((-half_w, y), (half_w, y)))
        y += 10.0
    out = np.zeros((len(segs) * 2, 6), np.float32)
    for i, (p0, p1) in enumerate(segs):
        out[2 * i, :2] = p0
        out[2 * i + 1, :2] = p1
    out[:, 2] = -0.05
    return out


class Orbit:
    """The point of view: turned by ``yaw`` around the vertical, raised
    by ``pitch``, at ``distance`` times the framing distance, looking at
    the model's centre moved by ``pan`` (mm)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, view: str = "tre quarti") -> None:
        self.yaw, self.pitch = VIEWS.get(view, VIEWS["tre quarti"])
        self.distance = 1.0
        self.pan = np.zeros(3)

    def turn(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.4
        self.pitch = min(89.5, max(-5.0, self.pitch + dy * 0.4))

    def zoom(self, steps: float) -> None:
        self.distance = min(4.0, max(0.15, self.distance * 0.88 ** steps))

    def matrices(self, size: tuple[float, float, float], w: int, h: int):
        """(model-view-projection, eye) for a model of ``size`` mm."""
        sx, sy, sz = size
        radius = 0.5 * math.sqrt(sx * sx + sy * sy + sz * sz)
        fov = 30.0
        dist = radius / math.sin(math.radians(fov / 2.0)) * 0.78
        dist *= self.distance
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        target = np.array([0.0, 0.0, sz * 0.4]) + self.pan
        eye = target + dist * np.array([
            math.cos(pitch) * math.sin(yaw),
            -math.cos(pitch) * math.cos(yaw),
            math.sin(pitch)])
        up = (0.0, 1.0, 0.0) if self.pitch > 89.0 else (0.0, 0.0, 1.0)
        m = QMatrix4x4()
        m.perspective(fov, max(1e-3, w / max(1, h)), dist * 0.05, dist * 4.0)
        m.lookAt(QVector3D(*eye), QVector3D(*target), QVector3D(*up))
        return m, eye

    def move(self, dx: float, dy: float, size, w: int, h: int) -> None:
        """Move the model with the pointer by (dx, dy) pixels."""
        radius = 0.5 * math.hypot(size[0], size[1])
        per_px = 2.2 * radius * self.distance / max(1, h)
        yaw = math.radians(self.yaw)
        right = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        up = np.array([-math.sin(yaw), math.cos(yaw), 0.0]) \
            if self.pitch > 45.0 else np.array([0.0, 0.0, 1.0])
        self.pan -= (dx * right - dy * up) * per_px


def iso_step(height_mm: float) -> float:
    """Contour spacing for a relief this high: 0.5, 1 or 2 mm."""
    if height_mm <= 8.0:
        return 0.5
    if height_mm <= 30.0:
        return 1.0
    return 2.0


class _Mouse:
    """The navigation shared by both views, the framing (eased, so the
    model keeps its size on screen while a control changes it and the
    view follows calmly afterwards) and the writing over the picture."""

    def _nav_init(self) -> None:
        self.orbit = Orbit()
        self._last: QPointF | None = None
        self._moving = False
        self.frame_goal = (180.0, 300.0, 20.0)
        self.frame_shown = (180.0, 300.0, 20.0)
        self._framed = False
        self.dims = ""
        self.badge = ""
        self.flash_text = ""
        self.isolines = False
        self._iso_step = 1.0
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.setInterval(1400)
        self._flash_timer.timeout.connect(self._clear_flash)
        self._ease = QTimer(self)
        self._ease.setInterval(16)
        self._ease.timeout.connect(self._ease_frame)

    def _size(self):
        return self.frame_shown

    def frame(self, size3, at_once: bool = False) -> None:
        """Frame a model (or bed) of ``size3`` mm."""
        self.frame_goal = tuple(float(v) for v in size3)
        if at_once or not self._framed:
            self.frame_shown = self.frame_goal
            self._framed = True
            self.update()
        elif not self._ease.isActive():
            self._ease.start()

    def _ease_frame(self) -> None:
        shown = np.array(self.frame_shown)
        goal = np.array(self.frame_goal)
        shown += (goal - shown) * 0.18
        if np.abs(goal - shown).max() < 0.2:
            shown = goal
            self._ease.stop()
        self.frame_shown = tuple(float(v) for v in shown)
        self.update()

    def flash(self, text: str) -> None:
        """Show what is changing, large, for a moment."""
        self.flash_text = text
        self._flash_timer.start()
        self.update()

    def _clear_flash(self) -> None:
        self.flash_text = ""
        self.update()

    def set_isolines(self, on: bool) -> None:
        self.isolines = bool(on)
        self.update()

    def _draw_overlay(self, p: QPainter) -> None:
        font = QFont(self.font())
        font.setPointSizeF(9.0)
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 106)
        p.setFont(font)
        if self.dims:
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(12, 8, self.width() - 24, 18),
                       Qt.AlignmentFlag.AlignLeft, self.dims)
        if self.isolines:
            p.setPen(QColor(ACCENT_CYAN))
            p.drawText(QRectF(12, 26, self.width() - 24, 18),
                       Qt.AlignmentFlag.AlignLeft,
                       "isolinee ogni " + f"{self._iso_step:g}".replace(
                           ".", ",") + " mm")
        if self.badge:
            p.setPen(QColor(TEXT_DIM))
            p.drawText(QRectF(12, self.height() - 24, self.width() - 24, 18),
                       Qt.AlignmentFlag.AlignRight, self.badge)
        if self.flash_text:
            big = QFont(font)
            big.setPointSizeF(15.0)
            big.setBold(True)
            p.setFont(big)
            p.setPen(QColor(ACCENT_CYAN))
            p.drawText(QRectF(0, 10, self.width(), 30),
                       Qt.AlignmentFlag.AlignHCenter, self.flash_text)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt name
        self._last = event.position()
        self._moving = (event.button() == Qt.MouseButton.RightButton
                        or bool(event.modifiers()
                                & Qt.KeyboardModifier.ShiftModifier))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt name
        if self._last is None:
            return
        pos = event.position()
        dx, dy = pos.x() - self._last.x(), pos.y() - self._last.y()
        self._last = pos
        if self._moving:
            self.orbit.move(dx, dy, self._size(), self.width(), self.height())
        else:
            self.orbit.turn(dx, dy)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt name
        self._last = None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.set_view("tre quarti")

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt name
        self.orbit.zoom(event.angleDelta().y() / 120.0)
        self.update()

    def set_view(self, view: str) -> None:
        self.orbit.reset(view)
        self.update()


_GLBase = QOpenGLWidget if QOpenGLWidget is not None else QWidget


class ModelGLView(_Mouse, _GLBase):
    """The model drawn by the graphics card."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._nav_init()
        self.setMinimumSize(320, 240)
        self._arrays: np.ndarray | None = None
        self._lines: np.ndarray | None = None
        self._bed_outline: np.ndarray | None = None
        self._dirty = False
        self._gl = None
        self._msaa = None
        self._msaa_ok = True

    def set_mesh(self, mesh: Mesh | None,
                 bed: tuple[float, float] | None = None,
                 reframe: bool = True) -> None:
        """Show ``mesh``. With ``reframe`` False (a control is moving) the
        framing stays, so the model is seen growing or shrinking."""
        if mesh is None:
            self._arrays = None
        else:
            self._arrays = render_arrays(mesh)
            size = tuple(float(v) for v in np.ptp(mesh.vertices, 0))
            self._iso_step = iso_step(size[2])
            if reframe or not self._framed:
                self.frame(size)
        extent = max(self.frame_goal[0], self.frame_goal[1])
        self._lines = bed_lines(bed, extent)
        self._bed_outline = _outline_lines(bed)
        self._dirty = True
        self.update()

    def initializeGL(self) -> None:  # noqa: N802 - Qt name
        p = QOpenGLShaderProgram()
        ok = (p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex,
                                        _VERTEX)
              and p.addShaderFromSourceCode(
                  QOpenGLShader.ShaderTypeBit.Fragment, _FRAGMENT))
        p.bindAttributeLocation("a_pos", 0)
        p.bindAttributeLocation("a_nrm", 1)
        self._gl = {"program": p, "vbo": None, "lines": None,
                    "edge": None} if ok and p.link() else None
        self._dirty = True
        ctx = self.context()
        if ctx is not None:
            ctx.aboutToBeDestroyed.connect(self._release)

    def _release(self) -> None:
        self.makeCurrent()
        if self._gl:
            for key in ("vbo", "lines", "edge"):
                if self._gl[key] is not None:
                    self._gl[key].destroy()
        self._gl = None
        self._msaa = None
        self.doneCurrent()

    def _upload(self) -> None:
        gl = self._gl
        for key, data in (("vbo", self._arrays), ("lines", self._lines),
                          ("edge", self._bed_outline)):
            if gl[key] is not None:
                gl[key].destroy()
                gl[key] = None
            if data is None or not len(data):
                continue
            buf = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            buf.create()
            buf.bind()
            buf.allocate(data.tobytes(), data.nbytes)
            gl[key] = buf
        gl["counts"] = {
            "vbo": 0 if self._arrays is None else len(self._arrays),
            "lines": 0 if self._lines is None else len(self._lines),
            "edge": 0 if self._bed_outline is None
            else len(self._bed_outline)}
        self._dirty = False

    def _sampled(self, w: int, h: int):
        if not self._msaa_ok:
            return None
        if self._msaa is not None and self._msaa.width() == w \
                and self._msaa.height() == h:
            return self._msaa
        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setSamples(_SAMPLES)
        fmt.setAttachment(QOpenGLFramebufferObject.Attachment.Depth)
        fbo = QOpenGLFramebufferObject(w, h, fmt)
        if not fbo.isValid():
            self._msaa_ok = False
            return None
        self._msaa = fbo
        return fbo

    def paintGL(self) -> None:  # noqa: N802 - Qt name
        dpr = self.devicePixelRatioF()
        w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        ctx = self.context()
        f = ctx.functions()
        target = self.defaultFramebufferObject()
        fbo = self._sampled(w, h)
        if fbo is not None:
            fbo.bind()
        self._render(f, w, h)
        if fbo is not None:
            ex = ctx.extraFunctions()
            ex.glBindFramebuffer(_GL_READ_FRAMEBUFFER, fbo.handle())
            ex.glBindFramebuffer(_GL_DRAW_FRAMEBUFFER, target)
            ex.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h,
                                 _GL_COLOR_BUFFER_BIT, _GL_NEAREST)
            f.glBindFramebuffer(_GL_FRAMEBUFFER, target)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_overlay(p)
        p.end()

    def _render(self, f, w: int, h: int) -> None:
        bg = QColor(BG_DEEP)
        f.glViewport(0, 0, w, h)
        f.glClearColor(bg.redF(), bg.greenF(), bg.blueF(), 1.0)
        f.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)
        if not self._gl:
            return
        if self._dirty:
            self._upload()
        gl = self._gl
        p = gl["program"]
        p.bind()
        mvp, _eye = self.orbit.matrices(self.frame_shown, w, h)
        p.setUniformValue("u_mvp", mvp)
        key, fill = _unit(_KEY), _unit(_FILL)
        p.setUniformValue("u_key", *[float(c) for c in key])
        p.setUniformValue("u_fill", *[float(c) for c in fill])
        col = QColor(MODEL_COLOUR)
        p.setUniformValue("u_colour", col.redF(), col.greenF(), col.blueF())
        p.setUniformValue1f("u_iso", float(self._iso_step
                                           if self.isolines else 0.0))
        iso = QColor(ACCENT_CYAN)
        p.setUniformValue("u_isocol", iso.redF() * 0.8, iso.greenF() * 0.8,
                          iso.blueF() * 0.8)
        f.glEnable(_GL_DEPTH_TEST)
        f.glDepthFunc(_GL_LEQUAL)
        f.glEnable(_GL_BLEND)
        f.glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)

        def draw(name: str, mode: int, flat: QColor | None,
                 alpha: float = 1.0) -> None:
            buf = gl.get(name)
            count = gl["counts"].get(name, 0)
            if buf is None or not count:
                return
            buf.bind()
            p.enableAttributeArray(0)
            p.enableAttributeArray(1)
            p.setAttributeBuffer(0, _GL_FLOAT, 0, 3, 24)
            p.setAttributeBuffer(1, _GL_FLOAT, 12, 3, 24)
            if flat is None:
                p.setUniformValue("u_flat", 0.0, 0.0, 0.0, 0.0)
            else:
                p.setUniformValue("u_flat", flat.redF(), flat.greenF(),
                                  flat.blueF(), alpha)
            f.glDrawArrays(mode, 0, count)
            buf.release()

        grid = QColor(BORDER_DIM)
        draw("lines", _GL_LINES, grid, 0.55)
        draw("edge", _GL_LINES, QColor(TEXT_DIM), 0.9)
        draw("vbo", _GL_TRIANGLES, None)
        # Leave the state as QPainter expects it (the overlay follows).
        p.disableAttributeArray(0)
        p.disableAttributeArray(1)
        p.release()
        f.glDisable(_GL_DEPTH_TEST)

    def grab_image(self) -> QImage:
        return self.grabFramebuffer()


def _outline_lines(bed: tuple[float, float] | None) -> np.ndarray | None:
    if bed is None:
        return None
    hw, hh = bed[0] / 2.0, bed[1] / 2.0
    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    out = np.zeros((8, 6), np.float32)
    for i in range(4):
        out[2 * i, :2] = corners[i]
        out[2 * i + 1, :2] = corners[(i + 1) % 4]
    out[:, 2] = -0.04
    return out


class ModelPainterView(_Mouse, QWidget):
    """Without OpenGL: the model from above, shaded like the 3D view, on
    its bed. The mouse only zooms and moves it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._nav_init()
        self.setMinimumSize(320, 240)
        self._image: QImage | None = None
        self._model = (180.0, 300.0, 20.0)
        self._bed: tuple[float, float] | None = None

    def set_mesh(self, mesh: Mesh | None,
                 bed: tuple[float, float] | None = None,
                 reframe: bool = True) -> None:
        self._bed = bed
        if mesh is None:
            self._image = None
        else:
            self._model = tuple(float(v) for v in np.ptp(mesh.vertices, 0))
            self._iso_step = iso_step(self._model[2])
            if reframe or not self._framed:
                self.frame(self._model)
            draft = mesh.info.get("quality") == "bozza"
            self._image = top_image(mesh, 0.8 if draft else 2.0)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG_DEEP))
        if self._image is None:
            p.end()
            return
        sx, sy = self._model[0], self._model[1]
        span_w = max(self.frame_shown[0], self._bed[0] if self._bed else 0.0)
        span_h = max(self.frame_shown[1], self._bed[1] if self._bed else 0.0)
        scale = min(self.width() / span_w, self.height() / span_h) * 0.92
        scale /= self.orbit.distance
        cx = self.width() / 2.0 - self.orbit.pan[0] * scale
        cy = self.height() / 2.0 + self.orbit.pan[1] * scale
        if self._bed:
            p.setPen(QPen(QColor(TEXT_DIM), 1.0))
            bw, bh = self._bed[0] * scale, self._bed[1] * scale
            p.drawRect(QRectF(cx - bw / 2, cy - bh / 2, bw, bh))
        target = QRectF(cx - sx * scale / 2, cy - sy * scale / 2,
                        sx * scale, sy * scale)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(target, self._image)
        self._draw_overlay(p)
        p.end()

    def grab_image(self) -> QImage:
        return self.grab().toImage()


def top_image(mesh: Mesh, px_per_mm: float = 2.0) -> QImage:
    """The model from above, shaded: a raster of the top's vertices
    (holes filled from their neighbours), transparent outside."""
    v = mesh.vertices
    top = np.unique(mesh.faces[:mesh.top_faces])
    pts = v[top]
    x0, y0 = v[:, 0].min(), v[:, 1].min()
    w = max(2, int(np.ptp(v[:, 0]) * px_per_mm) + 1)
    h = max(2, int(np.ptp(v[:, 1]) * px_per_mm) + 1)
    acc = np.zeros((h, w))
    cnt = np.zeros((h, w))
    ix = np.clip(((pts[:, 0] - x0) * px_per_mm).astype(int), 0, w - 1)
    iy = np.clip(((pts[:, 1] - y0) * px_per_mm).astype(int), 0, h - 1)
    np.add.at(acc, (iy, ix), pts[:, 2])
    np.add.at(cnt, (iy, ix), 1.0)
    filled = cnt > 0
    z = np.where(filled, acc / np.maximum(cnt, 1.0), 0.0)
    for _ in range(12):
        if filled.all():
            break
        zp = np.pad(z, 1)
        cp = np.pad(filled.astype(float), 1)
        s = (zp[:-2, 1:-1] * cp[:-2, 1:-1] + zp[2:, 1:-1] * cp[2:, 1:-1]
             + zp[1:-1, :-2] * cp[1:-1, :-2] + zp[1:-1, 2:] * cp[1:-1, 2:])
        c = cp[:-2, 1:-1] + cp[2:, 1:-1] + cp[1:-1, :-2] + cp[1:-1, 2:]
        grow = (~filled) & (c > 0)
        z[grow] = s[grow] / c[grow]
        filled = filled | grow
    gy, gx = np.gradient(z * px_per_mm)
    n = np.stack([-gx, -gy, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=0)
    key, fill = _unit(_KEY), _unit(_FILL)
    light = (0.16 + 0.62 * np.clip(np.tensordot(key, n, 1), 0, None)
             + 0.14 * np.clip(np.tensordot(fill, n, 1), 0, None)
             + 0.12 * (0.5 + 0.5 * n[2]))
    col = QColor(MODEL_COLOUR)
    rgb = np.stack([light * col.red(), light * col.green(),
                    light * col.blue()], axis=-1)
    inside = _inside_mask(mesh, x0, y0, w, h, px_per_mm)
    alpha = np.where(inside, 255, 0)
    img = np.dstack([np.clip(rgb[..., 2], 0, 255), np.clip(rgb[..., 1], 0, 255),
                     np.clip(rgb[..., 0], 0, 255), alpha]).astype(np.uint8)
    img = np.ascontiguousarray(img[::-1])          # y up on screen
    out = QImage(img.data, w, h, 4 * w, QImage.Format.Format_ARGB32)
    return out.copy()


def _inside_mask(mesh: Mesh, x0, y0, w, h, ppm) -> np.ndarray:
    """Pixels inside the outline (the base ring, convex): a point is
    inside when it is left of every edge."""
    info = mesh.info or {}
    count = int(info.get("outline", 0))
    v = mesh.vertices
    if count < 3:
        return np.ones((h, w), bool)
    ring = v[-1 - count:-1, :2]
    gx = x0 + (np.arange(w) + 0.5) / ppm
    gy = y0 + (np.arange(h) + 0.5) / ppm
    px, py = np.meshgrid(gx, gy)
    # Distance-free test for a convex, centred outline: compare the
    # point's radius with the outline's radius in the same direction.
    ang = np.arctan2(ring[:, 1], ring[:, 0])
    rad = np.hypot(ring[:, 0], ring[:, 1])
    order = np.argsort(ang)
    a = np.arctan2(py, px)
    reach = np.interp(a, ang[order], rad[order], period=2 * np.pi)
    return np.hypot(px, py) <= reach


def make_model_view(parent: QWidget | None = None):
    if gl_available():
        return ModelGLView(parent)
    return ModelPainterView(parent)


__all__ = ["MODEL_COLOUR", "ModelGLView", "ModelPainterView", "NAVIGATION_HINT",
           "Orbit", "VIEWS", "bed_lines", "make_model_view", "render_arrays",
           "top_image"]
