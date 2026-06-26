from pathlib import Path

from sae_algorithm import SaeAlgorithm
from ablation_studies.a1_linear_model.linear_model_sae_algorithm import LinearBasedSaeAlgorithm
import lhs_sampler
from baselines.model_only import mo_lhs_sampler
from baselines.cloud_only import co_lhs_sampler
from baselines.cloud_only.co_saea import CloudOnlySaeAlgorithm
from baselines.model_only.mo_saea import ModelOnlySaeAlgorithm


def compile_args(parser_p):
    mode = parser_p.add_subparsers(dest="mode", required=True)
    start_p = mode.add_parser("start")
    start_p.add_argument("--lhs-file", required=True, metavar="CSV")
    start_p.add_argument("--fe", type=int, required=True, metavar="N")
    start_p.add_argument("--provider", required=True, choices=["AWS", "AZURE"])
    start_p.add_argument("--crossover-seed", type=int, default=42, metavar="N")
    start_p.add_argument("--mutation-seed", type=int, default=99, metavar="N")
    start_p.add_argument("--ranking-seed", type=int, default=7, metavar="N")
    start_p.add_argument("--parent-sampler-seed", type=int, default=123, metavar="N")
    start_p.add_argument("--random-forest-state-seed", type=int, default=42, metavar="N")
    start_p.add_argument("--p0", type=float, default=0.45, metavar="F")
    start_p.add_argument("--bar-A", type=float, default=0.37, metavar="F") # The accuracy constraint
    start_p.add_argument("--bar-C", type=float, default=1.5, metavar="F") # The budget
    start_p.add_argument("--bar-T", type=float, default=3600.0, metavar="F") # The time limit in seconds (1 hour)

    resume_p = mode.add_parser("resume")
    resume_p.add_argument("--checkpoint", required=True, metavar="PKL")
    resume_p.add_argument("--candidates", required=True, metavar="CSV")
    resume_p.add_argument("--provider", required=True, choices=["AWS", "AZURE"])


def lhs_compile_args(parser_p):
    parser_p.add_argument("--provider", required=True, choices=["AWS", "AZURE"])
    parser_p.add_argument("--n-samples", type=int, default=45, metavar="N")
    parser_p.add_argument("--oversample", type=int, default=103, metavar="N")
    parser_p.add_argument("--seed", type=int, default=46, metavar="N")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SAE algorithm — start or resume.")
    algorithm = parser.add_subparsers(dest="algorithm", required=True)
    main_p = algorithm.add_parser("main")
    compile_args(main_p)

    baseline_model_only_p = algorithm.add_parser("model-only")
    compile_args(baseline_model_only_p)

    baseline_cloud_only_p = algorithm.add_parser("cloud-only")
    compile_args(baseline_cloud_only_p)

    lhs_sampler_p = algorithm.add_parser("lhs-sampler")
    lhs_compile_args(lhs_sampler_p)

    model_only_lhs_sampler_p = algorithm.add_parser("model-only-lhs-sampler")
    lhs_compile_args(model_only_lhs_sampler_p)

    cloud_only_lhs_sampler_p = algorithm.add_parser("cloud-only-lhs-sampler")
    lhs_compile_args(cloud_only_lhs_sampler_p)

    # Parse CLI arguments and execute the appropriate algorithm mode
    args = parser.parse_args()
    if args.algorithm == "main":
        algorithm = SaeAlgorithm()
    elif args.algorithm == "model-only":
        algorithm = ModelOnlySaeAlgorithm()
    elif args.algorithm == "cloud-only":
        algorithm = CloudOnlySaeAlgorithm()
    elif args.algorithm == "lhs-sampler":
        configurations = lhs_sampler.extract_lhs_samples(
            provider=args.provider,
            n_samples=args.n_samples,
            seed=args.seed
        )
        exit(0)
    elif args.algorithm == "model-only-lhs-sampler":
        configurations = mo_lhs_sampler.extract_lhs_samples(
            provider=args.provider,
            n_samples=args.n_samples,
            seed=args.seed
        )
        exit(0)
    elif args.algorithm == "cloud-only-lhs-sampler":
        configurations = co_lhs_sampler.extract_lhs_samples(
            provider=args.provider,
            n_samples=args.n_samples,
            seed=args.seed
        )
        exit(0)

    if args.mode == "start":
        algorithm.start(lhs_sampled_file=Path(args.lhs_file), FE=args.fe,
                        crossover_seed=args.crossover_seed,
                        mutation_seed=args.mutation_seed,
                        ranking_seed=args.ranking_seed,
                        parent_sampler_seed=args.parent_sampler_seed,
                        random_forest_state_seed=args.random_forest_state_seed,
                        provider=args.provider,
                        P_0=args.p0,
                        bar_A=args.bar_A,
                        bar_C=args.bar_C,
                        bar_T=args.bar_T
        )
    else:
        algorithm.resume(
            checkpoint_file=Path(args.checkpoint),
            candidates_evaluation_file=Path(args.candidates),
        )

