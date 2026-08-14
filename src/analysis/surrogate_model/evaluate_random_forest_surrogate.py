import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from sae.surrogate_models import SurrogateModel
from analysis.surrogate_model._surrogate_evaluation import evaluate_surrogate_rank_correlation


if __name__ == "__main__":
    evaluate_surrogate_rank_correlation(
        model_class=SurrogateModel,
        model_label="surrogate model",
        seed_label="RF Seed",
        n_runs=45
    )
