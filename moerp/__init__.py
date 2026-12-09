"""moerp: estimators and simulators behind "How Predictable Is Expert Routing in MoE Models?".

Modules:
  ceiling      fork estimator: rho(N), Recall*, mutual information, routing memory
  scoring      frozen scorer, captured share kappa, prompt-clustered bootstraps
  router       router lens and physical gate reconstruction
  cache        per-layer expert-cache replay (LRU, LFU, Belady, forecast, time guard)
  cost_model   MI250X roofline and link profiles
  composition  batch composition, busiest-rank excess and the B^-1/2 slope fit
  predict      loader and inference API for the trained predictors (needs torch)
  summary      Table 2 and the medians (python -m moerp.summary)

The cache module needs numba; import it explicitly (moerp.cache) so the other
modules work without it.
"""
from .ceiling import (
    dense, branch_stats, fork_targets, summarize, bootstrap_weights, interval,
    aggregate_rows, profile_fit, entropy, information_stats, rho_tables,
    information_tables, request_rho, state_bootstrap_weights, state_components,
    state_scores, state_information, oracle_recall, memory_fit,
)
from .scoring import (
    score, cluster_sums, paired_ci, nested_weights, cluster_weights, components,
    fork_statistics, fork_kappa, describe, step_statistics,
)
from .router import gate, native_topk, physical, inclusion, calibrated_gate, router_lens, folded_router
from .cost_model import PROFILES, LINKS, model_dims, roofline, breakeven_precision, step_compute_ms
from .composition import (
    lpt_placement, random_pair, objective, solve, partition, metrics, scaling_metrics,
    reduction_stat, fit_slopes,
)

__all__ = [name for name in dir() if not name.startswith('_')]
