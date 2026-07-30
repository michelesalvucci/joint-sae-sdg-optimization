import numpy as np
import pandas as pd
from scipy import stats


def confidence_interval(data: list[float], confidence: float = 0.95) -> tuple[float, float]:
    """
    Calculate the confidence interval for a list of float values.

    :param data: List of float values.
    :param confidence: Confidence level (default is 0.95 for 95% confidence).
    :return: A tuple containing the lower and upper bounds of the confidence interval.
    """
    n = len(data)
    mean = np.mean(data)
    sem = stats.sem(data)  # Standard error of the mean
    h = sem * stats.t.ppf((1 + confidence) / 2, n - 1)  # Margin of error

    return mean - h, mean + h
