# HyProp - Unified Framework for Multi-Objective Design and Optimization of Hybrid Aerial-Aquatic Propellers
Repository of artifacts generated for Master's dissertation.

## Experiment results used in the Dissertation

Because of the size of the result files, I've put them on Google Drive. You can find them [here](https://drive.google.com/drive/folders/1tcQXtOs6BNjN7plSd2KW7ACJvd1Ee3cZ?usp=sharing).

## Modules

### Propeller export (STL and STEP)

Run from the repository root to export one candidate from a results CSV. The
`--row` index starts at zero and excludes the header.

```bash
python -m src.exporter src/results/2026-03-14_09-20-56/pareto_front.csv candidate.stl --row 6
python -m src.exporter src/results/2026-03-14_09-20-56/pareto_front.csv candidate.step --row 6
```

Python callers can also use the exporter directly with an optimization
`Individual` or a result row (such as a `csv.DictReader` record).

```python
from src.exporter import export_propeller_step, export_propeller_stl

export_propeller_stl(individual, "candidate.stl", hub_height_mm=12)
export_propeller_step(individual, "candidate.step", hub_height_mm=12)
```

The exporter reads `D`, `B`, `hub_radius`, `number_of_sections`, `foil_list`,
`chord_list` and `pitch_list`. Input lengths are in metres and pitches are
in degrees. Both formats use millimetre coordinates. STEP (`.step` or `.stp`) stores the same geometry
as a solid with planar faces. Increasing `--samples` adds faces and improves
the chordwise approximation of each profile.

The repository includes three airfoil profiles for export: E63, NACA4412 and
NACA0018. To export a design with another profile, add its coordinate CSV to
`data/airfoil_coords/` using the lowercase profile name from `foil_list`
(for example, `NACA2412` uses `naca2412.csv`). Use the header `X,Y`, express
both coordinates as percentages of the chord, and list points from the
trailing edge along the upper surface to the leading edge, then back along
the lower surface to the trailing edge.

The surfaces connect corresponding airfoil points at the BEMT section
centres. The export aligns sections at mid-chord, extends the first and last
profiles toward the hub and to the tip plane, and closes the trailing edges.
The blades join a solid hub with a circular base and a tapered, rounded nose
on the positive Z side. The circumference is sampled at intervals of at
most 5 degrees. The hub height, measured from the base to the nose, defaults
to its diameter and increases if needed to fit the blade attachment.
Use `--hub-height-mm` to set the height and `--samples` to
change the default of 81 points per airfoil surface.

Use `--smooth` for STL or STEP to reduce abrupt changes along the blade span.
The option smooths the chord and pitch distributions, blends changes of
airfoil, and adds intermediate radial sections. It preserves the root and
tip profiles and the hub dimensions. It changes the reconstructed blade
geometry between those endpoints, and the STEP is still a faceted solid.
The default is two smoothing passes. Use `--smooth-passes 8` for stronger
smoothing. In Python, pass `smooth=True` or `smooth_passes=8` to either
exporter.

To compare a candidate with its smoothed version under the same BEMT
conditions, run `python src/evaluate_candidate.py path/to/pareto_front.csv
--row 0 --smooth`. The evaluator uses the same chord and pitch smoothing
as the exporters at the original radial section centres. BEMT uses the
original airfoil polar at each centre. The additional sections and the
profile blends between them are used to build the exported surfaces.
Use the same `--smooth-passes` value for evaluation and export when comparing
a custom smoothing intensity.

### Airfoil Module

This module provides tools for loading airfoil data and retrieving aerodynamic coefficients (lift and drag) for use in solvers such as Blade Element Momentum Theory (BEMT). It also supports visualization of the aerodynamic polars for different airfoils.

#### Features

- Load airfoil polar data in **AeroDyn format** (single polar table).
- Data must be available from -180° to 180°.
- Provides interpolated lift (Cl) and drag (Cd) coefficients using quadratic interpolation.
- Normalize angles automatically for use in solvers.
- Command-line execution to quickly plot Cl and Cd curves.

#### Repository Structure

- airfoils/    - Folder containing airfoil polar data in .dat format
- airfoil.py   - Module implementation

#### Usage from the Command Line

You can run the module directly to visualize the polar data of an airfoil:

```
python airfoil.py NACA_4412
```
This will plot the lift and drag coefficients across the full range of attack angles [−180°, 180°]

You can also restrict the x-axis range:

```
python airfoil.py NACA_4412 -20 20
```

This will plot only the range from −20° to 20°.

#### API Reference

##### class Airfoil

Represents an airfoil with lift and drag data.

- Attributes:

    - name: Airfoil name.
    - alpha_: Angle of attack samples (degrees).
    - Cl_: Lift coefficient samples.
    - Cd_: Drag coefficient samples.
    - Cl_func, Cd_func: Quadratic interpolation functions.
    - zero_lift: Reference angle offset.

- Methods:

    - Cl(alpha: float) -> float: Returns lift coefficient for angle alpha in radians.
    - Cd(alpha: float) -> float: Returns drag coefficient for angle alpha in radians.
    - plot(color='k'): Plots Cl and Cd vs angle of attack.

##### function load_airfoil(name: str) -> Airfoil

Loads an airfoil from the airfoils/ folder given its name (without extension).
