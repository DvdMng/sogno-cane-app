"""Files for slicers: binary STL, 3MF and OBJ, all in millimetres.

* STL (binary): what every slicer reads; no units in the format, and
  slicers take them as millimetres.
* 3MF: the unit is written in the file (millimetre), the parameters that
  made the model are kept as metadata; preferred by PrusaSlicer, Bambu
  Studio, Cura, OrcaSlicer.
* OBJ: for modelling programs (Blender, Rhino); the parameters go in the
  header as comments.

Files are written to a temporary name and moved into place, so a failed
export never leaves half a file under the chosen name.
"""
from __future__ import annotations

import json
import os
import struct
import zipfile
from xml.sax.saxutils import escape

import numpy as np

from sogno_cane.print3d.solid import Mesh

FORMATS = {
    "stl": ("STL binario", ".stl"),
    "3mf": ("3MF", ".3mf"),
    "obj": ("OBJ", ".obj"),
}


def _normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    length[length < 1e-20] = 1.0
    return n / length


def stl_bytes(mesh: Mesh, name: str = "SOGNO_CANE") -> bytes:
    v = mesh.vertices.astype(np.float64)
    f = mesh.faces
    rec = np.zeros(len(f), dtype=np.dtype([
        ("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]))
    rec["n"] = _normals(v, f)
    rec["v"] = v[f]
    header = name.encode("ascii", "replace")[:80].ljust(80, b" ")
    return header + struct.pack("<I", len(f)) + rec.tobytes()


def obj_text(mesh: Mesh, name: str = "SOGNO_CANE",
             params: dict | None = None) -> str:
    lines = [f"# {name}", "# unità: millimetri"]
    if params:
        for key, value in params.items():
            lines.append(f"# {key} = {value}")
    lines.append(f"o {name.replace(' ', '_')}")
    v = mesh.vertices
    body = ["v %.4f %.4f %.4f" % tuple(row) for row in v]
    faces = ["f %d %d %d" % tuple(row) for row in (mesh.faces + 1)]
    return "\n".join(lines + body + faces) + "\n"


def model_xml(mesh: Mesh, name: str, params: dict | None) -> str:
    v = mesh.vertices
    f = mesh.faces
    meta = [f'  <metadata name="Title">{escape(name)}</metadata>',
            '  <metadata name="Application">SOGNO_CANE</metadata>']
    if params:
        meta.append('  <metadata name="sogno_cane:parametri">'
                    f'{escape(json.dumps(params, ensure_ascii=False))}'
                    '</metadata>')
    verts = "\n".join('     <vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(r)
                      for r in v)
    tris = "\n".join('     <triangle v1="%d" v2="%d" v3="%d"/>' % tuple(r)
                     for r in f)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="it-IT" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        + "\n".join(meta) + "\n"
        ' <resources>\n'
        '  <object id="1" type="model">\n'
        '   <mesh>\n'
        '    <vertices>\n' + verts + '\n    </vertices>\n'
        '    <triangles>\n' + tris + '\n    </triangles>\n'
        '   </mesh>\n'
        '  </object>\n'
        ' </resources>\n'
        ' <build>\n'
        '  <item objectid="1"/>\n'
        ' </build>\n'
        '</model>\n'
    )


_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
    'content-types">\n'
    ' <Default Extension="rels" ContentType="application/'
    'vnd.openxmlformats-package.relationships+xml"/>\n'
    ' <Default Extension="model" ContentType="application/'
    'vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
    '</Types>\n'
)
_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
    'relationships">\n'
    ' <Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/'
    '3dmodel"/>\n'
    '</Relationships>\n'
)


def write_model(mesh: Mesh, path: str, fmt: str, name: str = "SOGNO_CANE",
                params: dict | None = None) -> int:
    """Write ``mesh`` as ``fmt`` (stl, 3mf, obj) to ``path``; returns the
    file size in bytes."""
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ValueError(f"formato sconosciuto: {fmt}")
    tmp = path + ".tmp"
    try:
        if fmt == "stl":
            with open(tmp, "wb") as fh:
                fh.write(stl_bytes(mesh, name))
        elif fmt == "obj":
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(obj_text(mesh, name, params))
        else:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("[Content_Types].xml", _CONTENT_TYPES)
                z.writestr("_rels/.rels", _RELS)
                z.writestr("3D/3dmodel.model", model_xml(mesh, name, params))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return os.path.getsize(path)


def read_stl(path: str) -> tuple[np.ndarray, np.ndarray]:
    """A binary STL back as (triangles (m, 3, 3), normals (m, 3)): for
    the checks."""
    with open(path, "rb") as fh:
        data = fh.read()
    count = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * count], dtype=np.dtype([
        ("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]))
    return rec["v"].astype(np.float64), rec["n"].astype(np.float64)


__all__ = ["FORMATS", "model_xml", "obj_text", "read_stl", "stl_bytes",
           "write_model"]
