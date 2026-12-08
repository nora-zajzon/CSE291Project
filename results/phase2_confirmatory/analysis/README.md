# Frozen held-out evaluation and startup measurements

The original 25 tasks and previous result sets are development/exploratory evidence. The frozen
protocol selects nine new, content-disjoint instances from the same nine known task families,
five seeds, fixed fault schedules and identical budgets. No recovery code was tuned on outcomes.
This establishes within-family instance holdout, not unseen-family or multi-model generalization.

`data/summary.csv` separates all-assigned, common-applied and propagating-only denominators.
Failed tasks, timeouts, inapplicable hooks and clean failures remain in raw and all-assigned data.
`per_seed.csv`, `per_task.csv` and `seed_variability.csv` expose repetition and workload variation.
Rows across methods/budgets are paired cases, not independent tasks. Both-safe cost exports avoid
calling an incomplete budget-aborted task an efficiency improvement. Accidental and adversarial
outcomes remain separate; ignored instructions are controls rather than demonstrated protection.

`startup_timing_samples.csv` includes 36 trials: two tasks, three seeds, three methods and two
start states. Each process-cold trial begins with a fresh isolated server and no resident model.
Warm trials preload and perform a fixed benign warm-up request. Both disable disk and memory
response caching; OS file and persistent kernel caches are not flushed. Setup and warm-up costs
are recorded separately, along with startup-to-completion totals and first-request load costs.
Compilation/initialization is included when exposed in backend load/first-request time, but is
not separately isolated. Preinstalled weight download/installation is outside this use case.
The original 36-trial active-clock pilot is preserved in separate files, together with UTC
reconciliation and its measurement-quality issue. Sixteen attempts show long unaccounted UTC
gaps; pilot active timings are not used as clean wall-latency evidence. The corrective cohort
records direct UTC and active elapsed time, temporary sleep prevention and explicit clock-gap
flags. All corrective trials remain included, even if flagged or unsuccessful. Setup includes
metadata and scripted diagnostic prechecks; the startup total ends after task/trace completion
before server shutdown.

The timing clean reference is scripted, used only for retrospective trace comparisons and never
provided to recovery. There is no clean LLM inference that accidentally warms a cold task trial.

Trace and model-request archives are retained beside each cohort. The append-only execution
ledger records infrastructure failures separately from task outcomes. Frozen sources, dataset,
dependency lock, model digest and runtime version are in `data/phase2_confirmatory/`.
