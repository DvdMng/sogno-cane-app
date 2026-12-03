"""Printable 3D models from EEG waves (the STAMPA 3D tab).

``relief``: parameters, signals and the height field; ``solid``: the
closed mesh and the checks for printing; ``export``: STL, 3MF and OBJ.
"""
from sogno_cane.print3d.relief import BANDS, ReliefParams, Waves  # noqa: F401
from sogno_cane.print3d.solid import Mesh, build_mesh, report  # noqa: F401
