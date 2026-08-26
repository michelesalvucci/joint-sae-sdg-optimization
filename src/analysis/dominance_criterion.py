import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae.generation_manager.generation_manager import Individual, GenerationManager
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


def load_individuals_from_csv(csv_path: Path | str) -> list[Individual]:
    """Load individuals from a candidates CSV file."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path).rename(columns={"accuracy3": "accuracy", "runtime3": "runtime", "cost3": "cost"})
    individuals = []

    for _, row in df.iterrows():
        # Extract configuration parameters
        config_params = {k: v for k, v in row.to_dict().items() if k in AwsSdgConfigurationSet.get_dimensions().keys()}
        config = AwsSdgConfigurationSet(**config_params)

        # Create Individual with actual objectives
        individual = Individual(
            config=config,
            accuracy=float(row.get("accuracy", 0.0)),
            runtime=float(row.get("runtime", 0.0)),
            cost=float(row.get("cost", 0.0))
        )
        individual.strategy = row.get("strategy", "NSGA-II")
        individuals.append(individual)

    return individuals


def dominates_all(ps2_candidate: Individual, ps1: list[Individual]) -> bool:
    """Return True if ps2_candidate Pareto-dominates every individual in ps1."""
    return all(
        GenerationManager.assess_pareto_dominance(ps2_candidate, ind)
        for ind in ps1
    )


def count_dominated_in_ps1(ps2_candidate: Individual, ps1: list[Individual]) -> int:
    """Return how many individuals in ps1 are dominated by ps2_candidate."""
    return sum(
        1 for ind in ps1
        if GenerationManager.assess_pareto_dominance(ps2_candidate, ind)
    )


def analyse(ps1_path: Path | str, ps2_path: Path | str) -> None:
    """
    Load PS1 and PS2 from CSV files and, for each record in PS2, print:
      - whether it dominates ALL records in PS1
      - how many records in PS1 it dominates
    """
    ps1 = load_individuals_from_csv(ps1_path)
    ps2 = load_individuals_from_csv(ps2_path)

    print(f"PS1 size: {len(ps1)}  |  PS2 size: {len(ps2)}\n")
    print(f"{'#':<6} {'dominates_all_PS1':<20} {'dominated_in_PS1':<20} "
          f"{'accuracy':>10} {'runtime':>10} {'cost':>10}")
    print("-" * 80)

    n_dom_all = 0
    n_dom_at_least_1 = 0
    for idx, candidate in enumerate(ps2):
        dom_all = dominates_all(candidate, ps1)
        dom_count = count_dominated_in_ps1(candidate, ps1)
        if dom_all:
            n_dom_all += 1
        if dom_count > 0:
            n_dom_at_least_1 += 1
        print(
            f"{idx:<6} {str(dom_all):<20} {dom_count:<20} "
            f"{candidate.accuracy:>10.4f} {candidate.runtime:>10.4f} {candidate.cost:>10.4f}"
        )

    print("-" * 80)
    print(f"PS2 candidates that dominate ALL of PS1:     {n_dom_all}/{len(ps2)}")
    print(f"PS2 candidates that dominate at least 1 PS1: {n_dom_at_least_1}/{len(ps2)}")


if __name__ == "__main__":
    baseline_path = file_path = Path(__file__).parent.parent.parent / "results" / "practitioner_baseline_aws" / "efs-based" / "final_pareto_front_pb.csv"
    joint_path = file_path = Path(__file__).parent.parent.parent / "results" / "R2" / "final_pareto_front.csv"

    analyse(baseline_path, joint_path)