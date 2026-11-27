# Results

Regenerated CSV and JSON summaries from training, baseline evaluation, downstream clinical/myoelectric evaluation, compute profiling, and statistical aggregation are written here (or to a user-specified `--out-dir`). No trained checkpoints or raw recordings are stored in git.

Key statistical conventions preserved across all analysis scripts:
- **Capacity equivalence:** Matched-seed paired-t 95% CIs against practical margins `+-0.005` CC and `+-0.10` dB SDR, verified with 20,000-resample two-way pigeonhole source bootstraps (`scripts/analyze_source_cluster_bootstrap.py`).
- **Downstream inference:** Patient, recording, or subject is always the independent inferential unit; denoiser and classifier seeds are averaged within unit prior to hypothesis testing with Benjamini--Hochberg FDR within each declared family.
- **Metric--utility inference:** Unit fixed-effects regressions evaluated with CR1, CR2/Satterthwaite, Monte Carlo Webb wild cluster bootstrap (99,999 draws), and two-stage unit-slope t/Wilcoxon tests, plus two-way Subject + Width fixed-effects decomposition (`scripts/analyze_emg_metric_utility_width_fe.py`).
