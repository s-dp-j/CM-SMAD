# CM-SMAD
CM-SMAD: Counterfactual-Inspired Mechanism Consistency Learning with Directional-Dependency-Guided Semantic Retrieval for Multivariate Time Series Anomaly Detection.

## Overview
Multivariate time series anomaly detection commonly infers anomalies from prediction errors, reconstruction errors, or correlation deviations. These signals indicate whether an observation is difficult to fit, but do not determine whether it is consistent with the normal mechanisms governing how system variables evolve and respond to one another. Direct mechanism consistency testing faces two challenges: identifying which normal mechanisms are relevant under the current operating context, and determining whether an observation violates temporal mechanisms, structural mechanisms, or both. To address these challenges, we propose CM-SMAD, a counterfactual-inspired mechanism consistency learning framework with two coupled stages. First, directional-dependency-guided mechanism retrieval employs a variable-wise mechanism predictor to derive a dynamic directional dependency graph from Jacobian-based sensitivities. The graph captures the active response context and guides mechanism-relevant semantic retrieval, while temporal and structural representations are matched to their normal mechanism prototypes. This stage constructs context-specific normal mechanism references rather than relying on a single global representation of normality. Second, counterfactual-inspired mechanism consistency verification performs bounded latent replacements using the matched prototypes to construct temporal, structural, and joint mechanism-consistent normal explanations. An observation is identified as anomalous when its observed state remains inconsistent with these explanations, even if it can be accurately reconstructed. The decomposed inconsistencies directly quantify discrepancies relative to learned normal temporal and structural patterns, providing both anomaly detection and mechanism-level attribution. Reliability-adaptive fusion combines reconstruction and counterfactual-inspired residuals into the final anomaly score. Across five benchmarks without point adjustment, CM-SMAD significantly outperforms 16 baselines on all four averaged metrics.

## Requirements & Installation

Key dependencies (`requirements.txt`):

* `torch>=2.1.0`
* `numpy>=1.24.0,<2.0`
* `pandas>=2.0.0`
* `scikit-learn>=1.2.0`
* `scipy>=1.11.0`
* `transformers>=4.40.0`
* `safetensors>=0.4.0`
* `matplotlib>=3.8.0`
* `tqdm>=4.66.0`

Install dependencies and run a quick smoke test (no datasets or GPU required):

```bash
git clone <your-repo-url>
cd CM-SMAD
pip install -r requirements.txt
python tests/test_smoke.py
```
