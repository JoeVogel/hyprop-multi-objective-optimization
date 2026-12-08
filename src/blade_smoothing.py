"""Spanwise smoothing shared by the mesh exporters and the BEMT evaluator."""

import numpy as np


DEFAULT_SMOOTH_PASSES = 2


def smooth_section_dimensions(chords, pitches, *, passes=DEFAULT_SMOOTH_PASSES):
    """Smooth section-centre values using fixed copies at the root and tip."""
    if passes < 1:
        raise ValueError("smooth_passes must be a positive integer")
    centres = np.column_stack((chords, pitches))
    dimensions = np.vstack((centres[0], centres, centres[-1]))
    for _ in range(passes):
        dimensions[1:-1] = (
            dimensions[:-2] + 2 * dimensions[1:-1] + dimensions[2:]
        ) / 4
    return dimensions
