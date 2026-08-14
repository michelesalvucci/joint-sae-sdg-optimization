import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from sae.ablation_studies.linear_model.surrogate_models import LinearModelSurrogate
from analysis.surrogate_model._surrogate_evaluation import evaluate_surrogate_rank_correlation


if __name__ == "__main__":
    evaluate_surrogate_rank_correlation(
        model_class=LinearModelSurrogate,
        model_label="linear model",
        seed_label="Seed",
        n_runs=45
    )
