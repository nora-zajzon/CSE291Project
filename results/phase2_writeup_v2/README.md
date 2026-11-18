# Phase 2 writeup data and figures

Every figure is exported as vector PDF and high-resolution PNG. Its numerical inputs are in
`data/`. `source_manifest.json` records the input CSV hashes, source-code hashes, model/runtime,
fault schedules and resource caps. `writeup_facts.json` contains computed numbers rather than
manually copied claims. Complete per-run traces are retained with the experiment directories.
`data_dictionary.json` defines the main columns and units. `analysis_manifest.json` hashes the
analysis code used to build this package. See `figure_index.csv` for each figure's exact CSV input.
`report_figures.pdf` collects four suggested panels; use the individual vector PDFs in a report.
`report_notes.md` gives computed findings, limitations and suggested captions. This is an asset
collection, not the final report. `writeup_data_and_figures.zip` includes all files in this package.

Use `applied_summary.csv` for common-counterfactual-applied cases; `all_assigned_summary.csv`
for intention-to-treat budget comparisons; `propagating_summary.csv` for faults that actually
changed actions/outcomes. `paired_vs_restart.csv` pairs the same task/fault/seed/budget across
methods; `paired_both_safe_summary.csv` avoids calling an early budget abort a cost saving.
`duplicate_logical_rows.csv` records duplicate late executor-timeout cases across timing sweeps.

Timing: cached responses carry original token and service-time costs. Do not interpret warm
cache elapsed time as a model speedup. `uncached_timing.csv` isolates runs with response caching
disabled in both disk and memory; model-side prefix caching and hardware load can still affect service time. Samples
are a controlled workload, not independent draws from a population; no significance claim or
population confidence interval is inferred from the number of condition rows.

The strict recovery metric uses task-semantic physical-effect checks. Legal alternative routes
are accepted; `legacy_trace_match` is retained only for diagnosing the old metric. File/status
validation and overhead ablations are separate scripted studies, not LLM task success results.
The primary response-cached study predates a no-cache client fix; its exact generation sources
are preserved in each run's `source.tar.gz`. The fix affects disabled caching only, and the final
timing-validation study was regenerated with zero response-cache hits. Resume refuses source
changes. Use `run_phase2_study.py --suffix reproduction` for a fresh run of the current code.

For the report, keep early and late timing panels separate, state the budget and per-class n,
and describe applied-case denominators. Budget curves use all assigned cases. Prompt attacks
that caused no action/outcome change are controls, not evidence of recovery from an attack.
The verifier audit is conditional on completed checks and the finite programmatic specification.
The rule baseline itself implements that specification, so its agreement is a consistency check,
not independent detector validation. LLM-verifier decisions are compared against that specification.
