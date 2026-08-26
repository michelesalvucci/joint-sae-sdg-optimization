"""Extract Pareto front from evaluated candidates."""

import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae.generation_manager.generation_manager import Individual, GenerationManager
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


def _compute_pareto_front(individuals: list[Individual]) -> list[Individual]:
    pareto_front = []
    for i in individuals:
        if not i.config.compute_feasibility():
            continue
        dominated = any(
            GenerationManager.assess_pareto_dominance(j, i)
            for j in individuals
            if j is not i
        )
        if not dominated:
            pareto_front.append(i)
    return pareto_front


def load_individuals_from_csv(csv_path: Path | str) -> list[Individual]:
    """Load individuals from a candidates CSV file."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path).rename(columns={"accuracy2": "accuracy", "runtime2": "runtime", "cost2": "cost"})
    individuals = []
    
    for _, row in df.iterrows():
        # Extract configuration parameters
        config_params = {k: v for k, v in row.to_dict().items() if k in AwsSdgConfigurationSet.get_dimensions().keys()}

        # Map string-encoded fields to their integer indices
        sched = config_params.get("scheduler")
        if isinstance(sched, str):
            config_params["scheduler"] = AwsSdgConfigurationSet._SCHED_STR_TO_IDX[sched]

        config = AwsSdgConfigurationSet(**config_params)
        
        # Create Individual with actual objectives
        individual = Individual(
            config=config,
            accuracy=float(row.get("accuracy", 0.0)),
            runtime=float(row.get("runtime", 0.0)),
            cost=float(row.get("cost", 0.0))
        )
        individual.strategy=row.get("strategy", "NSGA-II")
        individuals.append(individual)
    
    return individuals


def save_pareto_front_to_csv(pareto_front: list[Individual], output_path: Path | str) -> Path:
    """Save Pareto front individuals to CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    rows = []
    for ind in pareto_front:
        rows.append({
            "strategy": ind.strategy,
            "num_inference_steps": ind.config.get_num_inference_steps(),
            "resolution": ind.config.get_resolution(),
            "scheduler": ind.config._scheduler,
            "scheduler_value": ind.config.get_scheduler(),
            "num_generated_images": ind.config.get_num_generated_images(),
            "generator_vcpus": ind.config._generator_vcpus,
            "generator_gpu_type": ind.config._generator_gpu_type,
            "generator_instance_type": ind.config.get_generator_instance_type(),
            "evaluator_vcpus": ind.config._evaluator_vcpus,
            "evaluator_gpu_type": ind.config._evaluator_gpu_type,
            "evaluator_instance_type": ind.config.get_evaluator_instance_type(),
            "compute_units": ind.config.get_compute_units(),
            "storage_type": ind.config._storage_type,
            "storage_type_value": ind.config.get_storage_type(),
            "feasible": ind.config.compute_feasibility(),
            "violation_score": ind.config.constraint_violations_score(),
            "accuracy": ind.accuracy,
            "runtime": ind.runtime,
            "cost": ind.cost
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Pareto front ({len(pareto_front)} individuals) saved to {output_path}")
    return output_path


def main():
    """Main entry point: load CSV, compute Pareto front, save results."""
    # Configuration
    input_csv = Path(__file__).resolve().parent.parent.parent / "results" / "merged-pareto-sets.csv"
    output_dir = Path(__file__).resolve().parent.parent.parent / "logs" / "final_results"

    output_csv = output_dir / f"final_pareto_front_{input_csv.stem}.csv"
    
    print(f"Loading individuals from: {input_csv}")
    individuals = load_individuals_from_csv(input_csv)
    print(f"Loaded {len(individuals)} individuals")
    
    print("Computing Pareto front...")
    pareto_front = _compute_pareto_front(individuals)
    print(f"Found {len(pareto_front)} individuals on Pareto front")
    
    # Save results
    save_pareto_front_to_csv(pareto_front, output_csv)
    
    # Print statistics
    print("\nPareto Front Statistics:")
    print(f"  Size: {len(pareto_front)} individuals")
    if pareto_front:
        accuracies = [ind.accuracy for ind in pareto_front]
        runtimes = [ind.runtime for ind in pareto_front]
        costs = [ind.cost for ind in pareto_front]
        
        print(f"  Accuracy:  min={min(accuracies):.4f}, max={max(accuracies):.4f}")
        print(f"  Runtime:   min={min(runtimes):.2f}s, max={max(runtimes):.2f}s")
        print(f"  Cost:      min=${min(costs):.4f}, max=${max(costs):.4f}")


if __name__ == "__main__":
    main()
