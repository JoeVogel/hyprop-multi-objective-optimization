"""Write a STEP AP214 solid with planar faces and shared boundary vertices."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .geometry import propeller_geometry


def _coordinates(vector):
    # Scientific notation distinguishes STEP REAL values from integers.
    return ",".join(f"{value:.16E}" for value in vector)


def _references(numbers):
    return ",".join(f"#{number}" for number in numbers)


def export_propeller_step(design, output, *, hub_height_mm=None, samples=81, smooth=False, smooth_passes=None):
    """Export an Individual or a result row as a faceted solid in millimetres."""
    triangles, normals = propeller_geometry(
        design, hub_height_mm, samples, smooth=smooth, smooth_passes=smooth_passes,
    )
    vertices, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    output = Path(output)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    with output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(
            "ISO-10303-21;\nHEADER;\n"
            "FILE_DESCRIPTION(('HyProp propeller'),'2;1');\n"
            f"FILE_NAME('HyProp propeller','{timestamp}',(''),(''),'HyProp','HyProp','');\n"
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n"
        )

        entity = 0

        def write(expression):
            nonlocal entity
            entity += 1
            stream.write(f"#{entity}={expression};\n")
            return entity

        first_point = entity + 1
        for vertex in vertices:
            write(f"CARTESIAN_POINT('',({_coordinates(vertex)}))")

        faces = []
        for corners, triangle, normal in zip(indices.reshape(-1, 3), triangles, normals):
            points = corners + first_point
            loop = write(f"POLY_LOOP('',({_references(points)}))")
            bound = write(f"FACE_OUTER_BOUND('',#{loop},.T.)")
            axis = write(f"DIRECTION('',({_coordinates(normal)}))")
            reference = triangle[1].astype(float) - triangle[0]
            tangent = write(f"DIRECTION('',({_coordinates(reference)}))")
            position = write(f"AXIS2_PLACEMENT_3D('',#{points[0]},#{axis},#{tangent})")
            plane = write(f"PLANE('',#{position})")
            faces.append(write(f"FACE_SURFACE('',(#{bound}),#{plane},.T.)"))

        # Wrap the potentially long shell aggregate across physical file lines.
        face_rows = ",\n".join(_references(faces[i:i + 16]) for i in range(0, len(faces), 16))
        shell = write(f"CLOSED_SHELL('',(\n{face_rows}\n))")
        solid = write(f"FACETED_BREP('HyProp propeller',#{shell})")

        length = write("(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))")
        angle = write("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
        solid_angle = write("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
        tolerance = write(
            f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#{length},'distance_accuracy_value','')"
        )
        context = write(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{tolerance})) "
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{angle},#{solid_angle})) REPRESENTATION_CONTEXT('',''))"
        )
        origin = write("CARTESIAN_POINT('',(0.,0.,0.))")
        placement = write(f"AXIS2_PLACEMENT_3D('',#{origin},$,$)")
        representation = write(f"FACETED_BREP_SHAPE_REPRESENTATION('',(#{placement},#{solid}),#{context})")

        application = write("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
        write(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{application})")
        product_context = write(f"PRODUCT_CONTEXT('',#{application},'mechanical')")
        product = write(f"PRODUCT('HyProp','HyProp propeller','',(#{product_context}))")
        formation = write(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
        definition_context = write(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{application},'design')")
        definition = write(f"PRODUCT_DEFINITION('design','',#{formation},#{definition_context})")
        shape = write(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")
        write(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{representation})")
        stream.write("ENDSEC;\nEND-ISO-10303-21;\n")
    return output
