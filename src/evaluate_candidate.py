"""Evaluate one propeller candidate in air and water using BEMT."""

import argparse
import csv
from itertools import islice
from math import isfinite
from pathlib import Path
import tomllib

from blade_smoothing import DEFAULT_SMOOTH_PASSES, smooth_section_dimensions
from fluid import Fluid, FluidType
from evaluation.aerial_methods import AerialBEMT
from evaluation.aquatic_methods import WaterBEMT
from evaluation.candidate import CandidateEvaluator
from rotor import Rotor
from scenario import Scenario


COMMON_METRICS = (
    "Empuxo T [N]",
    "Torque Q [N·m]",
    "Potência P [W]",
    "Razão de avanço J",
    "Coeficiente de empuxo CT",
    "Coeficiente de torque CQ",
    "Coeficiente de potência CP",
    "Eficiência η",
)
COMMON_KEYS = ("T", "Q", "P", "J", "CT", "CQ", "CP", "eta")


def print_results(medium, scenario, labels, results):
    print(f"\n{medium} — {scenario.rpm:.6g} rpm, V∞ = {scenario.v_inf:g} m/s")
    for label, value in zip(labels, results, strict=True):
        formatted = "—" if value is None else f"{value:.8g}"
        print(f"  {label:<28} {formatted}")


def load_candidate(row, diameter_unit, *, smooth_passes=None):
    blade_count = int(row["B"])
    sections = int(row["number_of_sections"])
    diameter = float(row["D"])
    if diameter_unit == "mm":
        diameter /= 1000
    hub_radius = float(row["hub_radius"])
    foils = [foil.strip().upper() for foil in row["foil_list"].split(";")]
    chords = [float(value) for value in row["chord_list"].split(";")]
    pitches = [float(value) for value in row["pitch_list"].split(";")]
    if blade_count < 1 or sections < 1:
        raise ValueError("B e number_of_sections devem ser inteiros positivos.")
    if not len(foils) == len(chords) == len(pitches) == sections or not all(foils):
        raise ValueError("Informe um aerofólio, uma corda e um ângulo para cada seção.")
    if not isfinite(diameter) or not 0 < hub_radius < diameter / 2:
        raise ValueError("O raio do cubo deve ser positivo e menor que a metade do diâmetro.")
    if any(not isfinite(value) or value <= 0 for value in chords):
        raise ValueError("As cordas devem ser positivas e finitas.")
    if not all(map(isfinite, pitches)):
        raise ValueError("Os ângulos devem ser finitos.")

    if smooth_passes is not None:
        dimensions = smooth_section_dimensions(chords, pitches, passes=smooth_passes)
        chords, pitches = dimensions[1:-1].T.tolist()

    return Rotor(
        n_blades=blade_count,
        diameter=diameter,
        hub_radius=hub_radius,
        number_of_sections=sections,
        foil_list=foils,
        chord_list=chords,
        pitch_list=pitches,
    )


def main():
    parser = argparse.ArgumentParser(description="Avalia no ar e na água um candidato de um CSV.")
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--row", type=int, default=0, help="Índice da linha de dados, começando em zero.")
    parser.add_argument("--smooth", action="store_true", help="Compara o candidato original e o suavizado.")
    parser.add_argument("--smooth-passes", type=int, help="Compara usando esta quantidade de passadas.")
    parser.add_argument(
        "--diameter-unit", choices=("m", "mm"), default="m",
        help="Unidade da coluna D. O raio do cubo e as cordas são sempre em metros.",
    )
    args = parser.parse_args()
    if args.row < 0:
        parser.error("--row deve ser não negativo.")
    smooth_passes = args.smooth_passes
    if smooth_passes is None and args.smooth:
        smooth_passes = DEFAULT_SMOOTH_PASSES
    if smooth_passes is not None and smooth_passes < 1:
        parser.error("--smooth-passes deve ser positivo.")

    try:
        with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
            row = next(islice(csv.DictReader(stream), args.row, None), None)
        if row is None:
            raise ValueError(f"O CSV não tem a linha de dados {args.row}.")

        air_rpm = float(row.get("aerial_rpm") or 4000)
        density_ratio = Fluid(FluidType.AIR).rho / Fluid(FluidType.WATER).rho
        water_rpm = float(row.get("aquatic_rpm") or air_rpm * density_ratio ** (1 / 3))
        air_scenario = Scenario(air_rpm, float(row.get("aerial_v_inf") or 0))
        water_scenario = Scenario(water_rpm, float(row.get("aquatic_v_inf") or 0))
        for scenario in (air_scenario, water_scenario):
            if not isfinite(scenario.rpm) or scenario.rpm <= 0 or not isfinite(scenario.v_inf):
                raise ValueError("Informe rotações positivas e velocidades de escoamento finitas.")
        rotor = load_candidate(row, args.diameter_unit)
        config_path = Path(__file__).resolve().parents[1] / "data" / "configuration.toml"
        with config_path.open("rb") as stream:
            variables = tomllib.load(stream)["variables"]
        max_blades = next(variable["max"] for variable in variables if variable["name"] == "n_blades")
    except KeyError as error:
        parser.error(f"Coluna obrigatória ausente: {error}")
    except (OSError, TypeError, ValueError, csv.Error) as error:
        parser.error(str(error))
    except StopIteration:
        parser.error("A configuração precisa definir o limite de n_blades.")

    print(f"Hélice: {rotor.n_blades} pás, {rotor.number_of_sections} seções, diâmetro de {rotor.diameter:g} m")

    evaluator = CandidateEvaluator(
        AerialBEMT(scenario=air_scenario), WaterBEMT(scenario=water_scenario), max_blades,
    )
    original = evaluate(evaluator, rotor, parser)
    print_evaluation(*original, air_scenario, water_scenario)

    if smooth_passes is not None:
        smooth_rotor = load_candidate(row, args.diameter_unit, smooth_passes=smooth_passes)
        smoothed = evaluate(evaluator, smooth_rotor, parser)
        print(f"\nCandidato suavizado ({smooth_passes} passadas) — mesmas condições de operação")
        print_evaluation(*smoothed, air_scenario, water_scenario)
        print("\nVariação do fitness (suavizado − original)")
        print(f"  Ar   {smoothed[0] - original[0]:+.8g}")
        print(f"  Água {smoothed[2] - original[2]:+.8g}")


def evaluate(evaluator, rotor, parser):
    air_fitness, air = evaluator.evaluate_air(rotor)
    water_fitness, water = evaluator.evaluate_water(rotor)
    if air is None or water is None:
        parser.exit(1, "A avaliação falhou. Consulte o diagnóstico acima.\n")
    return air_fitness, air, water_fitness, water


def print_evaluation(air_fitness, air, water_fitness, water, air_scenario, water_scenario):
    print_results(
        "Ar",
        air_scenario,
        (*COMMON_METRICS, "Figura de mérito FM", "Fitness aéreo"),
        (*(air[key] for key in COMMON_KEYS), air["FM"], air_fitness),
    )
    print_results(
        "Água",
        water_scenario,
        (*COMMON_METRICS, "Proporção cavitante [%]", "Índice de qualidade QI", "Fitness aquático"),
        (*(water[key] for key in COMMON_KEYS), 100 * water["cavitating_proportion"], water["QI"], water_fitness),
    )


if __name__ == "__main__":
    main()
