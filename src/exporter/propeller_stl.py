"""Write the reconstructed propeller as binary STL."""

from pathlib import Path
import struct

import numpy as np

from .geometry import propeller_geometry


def export_propeller_stl(design, output, *, hub_height_mm=None, samples=81, smooth=False, smooth_passes=None):
    """Export an Individual or a result row with lengths in metres and pitch in degrees."""
    triangles, normals = propeller_geometry(
        design, hub_height_mm, samples, smooth=smooth, smooth_passes=smooth_passes,
    )
    facets = np.empty(len(triangles), dtype=[
        ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2"),
    ])
    facets["normal"] = normals
    facets["vertices"] = triangles
    facets["attribute"] = 0
    output = Path(output)
    with output.open("wb") as stream:
        stream.write(b"HyProp propeller (mm)".ljust(80, b"\0"))
        stream.write(struct.pack("<I", len(facets)))
        stream.write(facets.tobytes())
    return output
