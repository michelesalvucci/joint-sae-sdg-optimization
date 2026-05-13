## Empirical Evidence of Multi-Objective Trade-offs

The scatter matrix below visualizes the pairwise relationships between the three
optimization objectives: **accuracy** (mAP), **runtime** (ms), and **cost** (USD).

### Accuracy vs Runtime
A moderate positive correlation is visible: higher mAP configurations tend to require longer runtimes. This is consistent with the expected behavior of the pipeline: more inference steps, higher resolution, or more powerful instances produce better image quality but increase execution time. Crucially, the relationship is **not perfectly linear**, meaning there exist configurations where runtime increases disproportionately without a corresponding accuracy gain, confirming that the trade-off is non-trivial and worth optimizing.

### Accuracy vs Cost
A moderate positive correlation is also observed between accuracy and cost.
Notably, several **inefficient configurations** are visible as outliers: points with high cost but only moderate accuracy. These represent configurations where resources are spent without proportional quality return. A Pareto-optimal approach would systematically exclude these, demonstrating the practical value
of the proposed SAE framework.

### Runtime vs Cost
This is the most informative relationship for multi-objective justification.
Runtime and cost show a positive but **imperfect** correlation: high runtime does not necessarily imply high cost, and vice versa. For example, some configurations exhibit low runtime but relatively high cost (powerful but expensive instances), while others show high runtime but low cost (cheap spot instances running longer). This confirms that **runtime and cost are not redundant dimensions**: the Pareto front is genuinely three-dimensional and cannot be reduced to a two-objective problem without loss of information.

### Distribution of Objectives (Diagonal)

The marginal distributions of each objective reveal important structural properties of the sampled space:

**Accuracy** follows an approximately **unimodal distribution** centered around mAP ≈ 0.25, with a smooth bell-shaped curve and a range of 0.15–0.40. The relatively narrow spread suggests that a large portion of the LHS configurations produce mediocre accuracy, with only a few configurations reaching the upper range. This indicates **significant room for improvement** through targeted optimization: a direct motivation for the SAE-driven search.

**Runtime** exhibits a **strongly bimodal distribution**, with a sharp primary peak at approximately 1,500 ms and a secondary heavier tail extending beyond 10,000 ms. This bimodality is unlikely to be an artifact of random sampling and most likely reflects the presence of **two distinct operational regimes** in the search space — presumably corresponding to the dominant effect of `num_images` on total execution time. This structural separation reinforces the relevance of cloud infrastructure parameters as a distinct and influential
dimension of the optimization problem.

**Cost** shows a **right-skewed unimodal distribution** with a sharp peak near zero and a long tail extending to ~10 USD. The majority of configurations are relatively cheap, but a non-negligible subset incurs significantly higher cost. This skewness suggests that cost is heavily influenced by a small number of high-impact parameters (likely instance type and num_images), and that the search space contains a large low-cost region worth exploring carefully to find configurations that are both cheap and accurate.

### Confirmation of Research Hypotheses

**Hypothesis C — Existence of a genuine multi-objective trade-off:**
The scatter matrix directly confirms that no single configuration dominates across all three objectives simultaneously. High-accuracy configurations consistently incur higher runtime and cost, while low-cost configurations tend to yield lower accuracy. The three objectives are in real conflict, with sufficient variation across the sampled space (accuracy: 0.15–0.40, runtime: ~500–16,000 ms, cost: ~0–10 USD) to justify a multi-objective optimization approach. Furthermore, the distinct distributional shapes of the three objectives — unimodal symmetric for accuracy, bimodal for runtime, and right-skewed for cost — confirm that each objective captures a structurally different aspect of system behavior, making their joint optimization non-reducible to any single-objective proxy.

**Joint optimization explores a better Pareto front?**
The non-redundancy of runtime and cost, combined with the presence of inefficient configurations in the LHS sample, suggests that the interaction between SD inference parameters and cloud infrastructure parameters creates a complex optimization landscape. This landscape cannot be adequately explored by optimizing either parameter block in isolation, as the cost-runtime trade-off is governed by cloud parameters while the accuracy-runtime trade-off is governed by inference parameters, yet they interact when evaluated end-to-end. The bimodal structure of runtime in particular suggests that switching between instance regimes — a decision
belonging to the cloud parameter block — **produces discontinuous effects on the accuracy-cost frontier** [NOT SURE ABOUT THIS] that cannot be captured without joint optimization.



TODO: update after new sampling, to verify whether it still holds true