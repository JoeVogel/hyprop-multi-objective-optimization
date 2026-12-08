"""Reconstruct the shared, closed propeller geometry in millimetres."""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np


PROFILE_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "airfoil_coords"


@lru_cache(maxsize=12)
def _profile(name, samples):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"Unsupported airfoil: {name}")
    path = PROFILE_DIRECTORY / f"{name.lower()}.csv"
    if not path.is_file():
        path = PROFILE_DIRECTORY / f"{name.lower()}-il.csv"
    if not path.is_file():
        raise ValueError(f"Unsupported airfoil: {name}")
    # CSV coordinates are stored as percentages of the chord.
    coordinates = np.loadtxt(path, delimiter=",", skiprows=1) / 100
    # Some files repeat the trailing edge to close the original contour.
    if len(coordinates) > 2 and coordinates[-1, 0] == coordinates[-2, 0]:
        coordinates = coordinates[:-1]
    leading_edge = np.argmin(coordinates[:, 0])
    upper = coordinates[:leading_edge + 1][::-1]
    lower = coordinates[leading_edge:]
    if coordinates[leading_edge, 0] > 0:
        # E63 samples the two sides of the nose without a point at x/c = 0.
        nose = [0, (upper[1, 1] + lower[0, 1]) / 2]
        upper = np.vstack((nose, upper[1:]))
        lower = np.vstack((nose, lower))
    x = (1 - np.cos(np.linspace(0, np.pi, samples))) / 2
    upper_z = np.interp(x, upper[:, 0], upper[:, 1])
    lower_z = np.interp(x, lower[:, 0], lower[:, 1])
    # Use a common vertex at each edge, including profiles with a blunt trailing edge.
    edge = [0, -1]
    upper_z[edge] = lower_z[edge] = (upper_z[edge] + lower_z[edge]) / 2
    return x - 0.5, upper_z, lower_z


def _values(value, convert):
    if isinstance(value, str):
        value = value.strip().strip("[]").split(";")
    return [convert(item) for item in value]


def _positive_integer(value, name):
    number = float(value)
    if not number.is_integer() or number < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def _section(radius, chord, pitch, profile):
    x, upper, lower = profile
    tangent = np.cos(pitch)
    axial = np.sin(pitch)

    def surface(z):
        return np.column_stack((
            np.full_like(x, radius),
            chord * (x * tangent - z * axial),
            chord * (x * axial + z * tangent),
        ))

    return surface(upper), surface(lower)


def _blade_and_hub_face(sections, hub_radius, half_height, half_sector):
    """Build one blade and its hub wall panel in local radial coordinates."""
    faces = []

    def quad(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    for (inner_upper, inner_lower), (outer_upper, outer_lower) in zip(sections, sections[1:]):
        for i in range(len(inner_upper) - 1):
            j = i + 1
            quad(inner_upper[i], outer_upper[i], outer_upper[j], inner_upper[j])
            quad(inner_lower[j], outer_lower[j], outer_lower[i], inner_lower[i])

    tip_upper, tip_lower = sections[-1]
    last = len(tip_upper) - 2
    for i in range(last + 1):
        if i != last:
            faces.append((tip_upper[i], tip_lower[i + 1], tip_upper[i + 1]))
        if i != 0:
            faces.append((tip_upper[i], tip_lower[i], tip_lower[i + 1]))

    upper, lower = sections[0]
    top = upper.copy()
    bottom = lower.copy()
    top[:, 2] = half_height
    bottom[:, 2] = -half_height
    for i in range(len(upper) - 1):
        quad(upper[i], upper[i + 1], top[i + 1], top[i])
        quad(bottom[i], bottom[i + 1], lower[i + 1], lower[i])

    radial = hub_radius * np.cos(half_sector)
    tangent = hub_radius * np.sin(half_sector)
    left_bottom = [radial, -tangent, -half_height]
    left_top = [radial, -tangent, half_height]
    right_bottom = [radial, tangent, -half_height]
    right_top = [radial, tangent, half_height]
    faces.extend((
        (left_bottom, bottom[0], upper[0]),
        (left_bottom, upper[0], left_top),
        (left_top, upper[0], top[0]),
        (right_bottom, lower[-1], bottom[-1]),
        (right_bottom, right_top, upper[-1]),
        (right_top, top[-1], upper[-1]),
    ))
    return np.asarray(faces), np.vstack((left_top, top, right_top)), np.vstack((
        left_bottom, bottom, right_bottom,
    ))


def _mesh(design, hub_height_mm, samples):
    blades = _positive_integer(design["B"], "B")
    count = _positive_integer(design["number_of_sections"], "number_of_sections")
    radius = float(design["D"]) * 500
    hub_radius = float(design["hub_radius"]) * 1000
    if not np.isfinite([radius, hub_radius]).all() or not 0 < hub_radius < radius:
        raise ValueError("Expected 0 < hub_radius < D / 2")

    foils = _values(design["foil_list"], lambda name: name.strip().upper())
    chords = np.asarray(_values(design["chord_list"], float)) * 1000
    pitches = np.deg2rad(_values(design["pitch_list"], float))
    if not len(foils) == len(chords) == len(pitches) == count:
        raise ValueError("foil_list, chord_list and pitch_list must match number_of_sections")
    if not np.isfinite(chords).all() or (chords <= 0).any() or not np.isfinite(pitches).all():
        raise ValueError("Expected finite pitches and strictly positive finite chords")

    profiles = [_profile(name, samples) for name in foils]
    width = (radius - hub_radius) / count
    # Same cell centres as Rotor.generate_rotor_section_points.
    centres = hub_radius + (np.arange(count) + 0.5) * width
    sections = [
        _section(r, chord, pitch, profile)
        for r, chord, pitch, profile in zip(centres, chords, pitches, profiles)
    ]
    root = _section(hub_radius, chords[0], pitches[0], profiles[0])
    tip = _section(radius, chords[-1], pitches[-1], profiles[-1])

    # Alternate blade attachment faces and plain faces around the hub.
    half_sector = np.pi / max(4, 2 * blades)
    attachment_radius = hub_radius * np.cos(half_sector)
    attachment_chord = min(chords[0], 1.6 * hub_radius * np.sin(half_sector))
    attachment = _section(attachment_radius, attachment_chord, 0, profiles[0])
    sections = [attachment, root, *sections, tip]
    if blades > 2:
        # Each blade must stay within its own angular sector. The sector is
        # convex, so testing its vertices also covers the loft triangles.
        points = np.asarray(sections)
        tangent_limit = points[..., 0] * np.tan(np.pi / blades)
        if (np.abs(points[..., 1]) >= tangent_limit).any():
            raise ValueError("The blade geometry extends beyond its angular sector")
    profile_height = np.max(np.abs(np.asarray(attachment)[..., 2]))
    if hub_height_mm is None:
        hub_height_mm = max(2 * hub_radius, 2.2 * profile_height)
    if not np.isfinite(hub_height_mm) or hub_height_mm <= 2 * profile_height:
        raise ValueError(f"hub height must exceed {2 * profile_height:.3f} mm")
    half_height = hub_height_mm / 2
    blade, top, bottom = _blade_and_hub_face(
        sections, hub_radius, half_height, half_sector,
    )

    angles = np.arange(blades) * (2 * np.pi / blades)
    rotations = np.asarray([
        [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]
        for a in angles
    ])
    rotated_blades = [blade @ rotation for rotation in rotations]
    top_panels = [top @ rotation for rotation in rotations]
    bottom_panels = [bottom @ rotation for rotation in rotations]
    top_rim = np.concatenate(top_panels)
    bottom_rim = np.concatenate(bottom_panels)
    bridge_faces = []
    for i in range(blades):
        j = (i + 1) % blades
        a, b = bottom_panels[i][-1], bottom_panels[j][0]
        c, d = top_panels[j][0], top_panels[i][-1]
        if blades == 1:
            # Add the back corners of the four-sided hub for a single blade.
            back = top_panels[0][[0, -1]].copy()
            back[:, :2] *= -1
            back_bottom = back.copy()
            back_bottom[:, 2] = -half_height
            top_rim = np.vstack((top_rim, back))
            bottom_rim = np.vstack((bottom_rim, back_bottom))
            for p, q, r, s in zip(
                [a, *back_bottom], [*back_bottom, b], [*back, c], [d, *back],
            ):
                bridge_faces.extend(((p, q, r), (p, r, s)))
        else:
            bridge_faces.extend(((a, b, c), (a, c, d)))

    caps = []
    for rim, z, direction in ((top_rim, half_height, 1), (bottom_rim, -half_height, -1)):
        for i in range(len(rim)):
            caps.append(([0, 0, z], rim[i], rim[(i + 1) % len(rim)])[::direction])
    return np.concatenate((*rotated_blades, bridge_faces, caps)).astype("<f4")


def propeller_geometry(design, hub_height_mm, samples):
    if not hasattr(design, "__getitem__"):
        design = vars(design)
    samples = _positive_integer(samples, "samples")
    if samples < 3:
        raise ValueError("samples must be at least 3")
    triangles = _mesh(design, hub_height_mm, samples)
    # Validate and orient normals using the coordinates common to both formats.
    edges = triangles[:, 1:].astype(float) - triangles[:, :1]
    normals = np.cross(edges[:, 0], edges[:, 1])
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("The design produces invalid or degenerate triangles")

    return triangles, normals / lengths[:, None]
