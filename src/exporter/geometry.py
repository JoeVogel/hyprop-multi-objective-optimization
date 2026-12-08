"""Reconstruct the shared, closed propeller geometry in millimetres."""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from ..blade_smoothing import DEFAULT_SMOOTH_PASSES, smooth_section_dimensions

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


def _smooth_sections(radii, chords, pitches, profiles, *, passes):
    from scipy.interpolate import PchipInterpolator

    dimensions = smooth_section_dimensions(chords[1:-1], pitches[1:-1], passes=passes)

    fractions = np.arange(4) / 4
    span = (radii[:-1, None] + np.diff(radii)[:, None] * fractions).ravel()
    dimensions = PchipInterpolator(radii, dimensions)(span)

    # Use the same blend for both sides so that a change of airfoil preserves
    # positive thickness and the common leading and trailing edge vertices.
    sections = []
    for i, (r, (chord, pitch)) in enumerate(zip(span, dimensions)):
        station, subdivision = divmod(i, len(fractions))
        t = fractions[subdivision]
        blend = t * t * (3 - 2 * t)
        x, upper, lower = profiles[station]
        _, next_upper, next_lower = profiles[station + 1]
        profile = (
            x,
            (1 - blend) * upper + blend * next_upper,
            (1 - blend) * lower + blend * next_lower,
        )
        sections.append(_section(r, chord, pitch, profile))
    sections.append(_section(radii[-1], chords[-1], pitches[-1], profiles[-1]))
    return sections


def _hub_arc(start, end, radius):
    """Sample the counterclockwise arc with a maximum angular step of 5 degrees."""
    start_angle = np.arctan2(start[1], start[0])
    end_angle = np.arctan2(end[1], end[0])
    sweep = (end_angle - start_angle) % (2 * np.pi)
    intervals = max(1, int(np.ceil(sweep / np.deg2rad(5))))
    angles = start_angle + sweep * np.arange(1, intervals) / intervals
    interior = np.column_stack((
        radius * np.cos(angles), radius * np.sin(angles), np.full_like(angles, start[2]),
    ))
    return np.vstack((start, interior, end))


def _blade_and_hub_face(sections, hub_radius, shoulder_z, base_z):
    """Build a blade and the cylindrical wall around its attachment."""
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
    rim = upper.copy()
    rim[:, 2] = shoulder_z
    rim_segments = []
    for i in range(len(upper) - 1):
        j = i + 1
        top = _hub_arc(rim[i], rim[j], hub_radius)
        bottom = top.copy()
        bottom[:, 2] = base_z
        faces.append((upper[i], upper[j], top[-1]))
        faces.append((bottom[-1], lower[j], lower[i]))
        for k in range(len(top) - 1):
            faces.append((upper[i], top[k + 1], top[k]))
            faces.append((bottom[k], bottom[k + 1], lower[i]))
        rim_segments.append(top[:-1])
    return np.asarray(faces), np.vstack((*rim_segments, rim[-1]))


def _hub_gap(start, end, near_edge, far_edge, radius, base_z):
    """Close the cylinder between two blade openings."""
    top = _hub_arc(start, end, radius)
    bottom = top.copy()
    bottom[:, 2] = base_z
    faces = []
    last = len(top) - 2
    for i in range(last + 1):
        a, b, c, d = bottom[i], bottom[i + 1], top[i + 1], top[i]
        if i == last:
            faces.extend(((a, b, far_edge), (a, far_edge, c)))
        else:
            faces.append((a, b, c))
        if i == 0:
            faces.extend(((a, c, near_edge), (near_edge, c, d)))
        else:
            faces.append((a, c, d))
    return faces, top[1:-1]


def _hub_nose(rim, top_z):
    """Revolve a tapered cubic profile with a rounded apex and shoulder."""
    shoulder_z = rim[0, 2]
    height = top_z - shoulder_z
    rings = [rim]
    for t in np.arange(1, 16) / 16:
        u = 1 - t
        # The control points give a vertical tangent at the wall and a
        # horizontal tangent at the apex, avoiding creases at either end.
        radial_fraction = u**3 + 3 * u**2 * t + 0.45 * u * t**2
        rise = 0.75 * u**2 * t + 3 * u * t**2 + t**3
        rings.append(np.column_stack((
            rim[:, :2] * radial_fraction, np.full(len(rim), shoulder_z + height * rise),
        )))

    faces = []
    for lower, upper in zip(rings, rings[1:]):
        for i in range(len(rim)):
            j = (i + 1) % len(rim)
            faces.extend(((lower[i], lower[j], upper[j]), (lower[i], upper[j], upper[i])))
    apex = [0, 0, top_z]
    last = rings[-1]
    faces.extend((last[i], last[(i + 1) % len(rim)], apex) for i in range(len(rim)))
    return faces


def _mesh(design, hub_height_mm, samples, *, smooth_passes=None):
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
    # Leave space for the loft from the curved attachment to a flat section.
    root_radius = hub_radius + min(0.1, 0.25 * width)
    radii = np.r_[root_radius, centres, radius]
    blade_chords = np.r_[chords[0], chords, chords[-1]]
    blade_pitches = np.r_[pitches[0], pitches, pitches[-1]]
    blade_profiles = [profiles[0], *profiles, profiles[-1]]
    if smooth_passes is not None:
        sections = _smooth_sections(
            radii, blade_chords, blade_pitches, blade_profiles, passes=smooth_passes,
        )
    else:
        sections = [
            _section(r, chord, pitch, profile)
            for r, chord, pitch, profile in zip(radii, blade_chords, blade_pitches, blade_profiles)
        ]

    # Wrap the attachment onto the cylindrical wall without changing its thickness.
    half_sector = np.pi / max(4, 2 * blades)
    attachment_chord = min(chords[0], 1.6 * hub_radius * np.sin(half_sector))
    attachment = _section(hub_radius, attachment_chord, 0, profiles[0])
    for surface in attachment:
        surface[:, 0] = np.sqrt(hub_radius**2 - surface[:, 1]**2)
    sections = [attachment, *sections]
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
    base_z = -half_height
    # Fit the nose above the blade opening while keeping the full hub height.
    shoulder_z = half_height - min(hub_radius, 0.8 * (half_height - profile_height))
    blade, top = _blade_and_hub_face(sections, hub_radius, shoulder_z, base_z)

    angles = np.arange(blades) * (2 * np.pi / blades)
    rotations = np.asarray([
        [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]
        for a in angles
    ])
    rotated_blades = [blade @ rotation for rotation in rotations]
    panels = [top @ rotation for rotation in rotations]
    edges = [attachment[0][[0, -1]] @ rotation for rotation in rotations]
    rim_segments = []
    bridge_faces = []
    for i in range(blades):
        j = (i + 1) % blades
        gap, interior_rim = _hub_gap(
            panels[i][-1], panels[j][0], edges[i][-1], edges[j][0], hub_radius, base_z,
        )
        bridge_faces.extend(gap)
        rim_segments.extend((panels[i], interior_rim))
    shoulder = np.concatenate(rim_segments)
    bottom_rim = shoulder.copy()
    bottom_rim[:, 2] = base_z

    nose = _hub_nose(shoulder, half_height)
    base = [
        ([0, 0, base_z], bottom_rim[(i + 1) % len(bottom_rim)], point)
        for i, point in enumerate(bottom_rim)
    ]
    return np.concatenate((*rotated_blades, bridge_faces, nose, base)).astype("<f4")


def propeller_geometry(design, hub_height_mm, samples, *, smooth=False, smooth_passes=None):
    if not hasattr(design, "__getitem__"):
        design = vars(design)
    samples = _positive_integer(samples, "samples")
    if samples < 3:
        raise ValueError("samples must be at least 3")
    if smooth_passes is None and smooth:
        smooth_passes = DEFAULT_SMOOTH_PASSES
    if smooth_passes is not None:
        smooth_passes = _positive_integer(smooth_passes, "smooth_passes")
    triangles = _mesh(design, hub_height_mm, samples, smooth_passes=smooth_passes)
    # Validate and orient normals using the coordinates common to both formats.
    edges = triangles[:, 1:].astype(float) - triangles[:, :1]
    normals = np.cross(edges[:, 0], edges[:, 1])
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("The design produces invalid or degenerate triangles")

    return triangles, normals / lengths[:, None]
