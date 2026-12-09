# Philosophy

This repository measures how much of an MoE model's future expert routing is fixed by its past, and how much of that a predictor can recover. It ships the code and the aggregated numbers of one paper, and it stays frozen at the paper version.

- **Separate the Knowable from the Recovered.** Prediction error mixes two things. The fork estimator sets the ceiling ρ(N) from K = 8 branches sampled at the same state, and the captured share κ scores a predictor against that ceiling. Every predictor number is reported as κ for this reason.
- **Noise-Corrected, Prompt-Level Statistics.** Within-fork spread is sampling noise and is subtracted, never fitted. Train and test split by whole prompts, and every interval is a bootstrap over prompts.
- **Routing Memory on a Floor.** τ is fitted to per-expert mutual information with a jackknife bias correction, so the decay is measured above what the prompt alone fixes.
- **Systems Numbers Are Modeled.** Cache and batching results replay recorded routes through an event-level roofline cost model and charge the predictor's own cost. They are not wall-clock serving measurements.
- **Every Number Traces to a Row.** Each figure redraws from `results/` on CPU, and `results/README.md` names the file and row behind each number of the paper.

Out of scope are serving-system integration, speculative decoding with draft models, and routing or architecture changes. Raw traces stay out of the repository because they take tens of gigabytes per model and regenerate from `collect/`.

The repository is frozen so that the code, the tables and the paper agree. A reported number changes only with a new paper version, and that change gets a `CHANGELOG.md`.
