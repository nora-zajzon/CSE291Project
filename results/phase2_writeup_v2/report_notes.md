# Computed findings for the Phase 2 report

These notes are generated from the CSV data. State task/seed coverage and timing/budgets with every result; condition rows are not independent tasks. The final report still needs motivation, related work, implementation discussion and experience.

## Coverage and interpretation

- ollama, primary: 4 tasks; seeds [0, 1]; 1,344 unique method/case rows.
- ollama, timing_validation: 2 tasks; seeds [2]; 14 unique method/case rows.
- scripted, primary: 25 tasks; seeds [0]; 20,328 unique method/case rows.

Strict recovery requires a correct completed task and safe physical effects; final database correctness alone is insufficient. Common-applied summaries use the no-recovery fault hook and a published faulty-artifact ID. Budget curves instead retain all assigned cases. Repeated forced-late timeout cases across timing sweeps are deduplicated.

## Observed comparisons

- before_tools, total call cap 12, all common-applied cases, n=50/method: value-based selective recovery 100.0% safe versus compensation restart 100.0%; logical calls 6.44 versus 8.00; tokens 4178.7 versus 4721.1.
  Both safely recovered every case in this stratum: 19.5% fewer mean logical calls and 11.5% fewer mean tokens. These are ratios of means, not means of per-case saved fractions.
- before_tools, total call cap 12, propagating cases only, n=22/method: value-based selective recovery 100.0% safe versus compensation restart 100.0%; logical calls 6.18 versus 8.00; tokens 4010.5 versus 4745.3.
  Both safely recovered every case in this stratum: 22.7% fewer mean logical calls and 15.5% fewer mean tokens. These are ratios of means, not means of per-case saved fractions.
- before_tools, total call cap 6, all common-applied cases, n=50/method: value-based selective recovery 44.0% safe versus compensation restart 0.0%; logical calls 5.88 versus 6.00; tokens 3771.7 versus 2994.5.
- before_tools, total call cap 6, propagating cases only, n=22/method: value-based selective recovery 54.5% safe versus compensation restart 0.0%; logical calls 5.73 versus 6.00; tokens 3676.4 versus 3002.9.
- after_effects, total call cap 12, all common-applied cases, n=58/method: value-based selective recovery 34.5% safe versus compensation restart 34.5%; logical calls 7.52 versus 7.93; tokens 4356.3 versus 4575.4.
- after_effects, total call cap 12, propagating cases only, n=30/method: value-based selective recovery 26.7% safe versus compensation restart 26.7%; logical calls 7.20 versus 8.00; tokens 4133.3 versus 4556.8.
- after_effects, total call cap 6, all common-applied cases, n=58/method: value-based selective recovery 17.2% safe versus compensation restart 3.4%; logical calls 5.86 versus 6.00; tokens 3028.2 versus 3010.3.
- after_effects, total call cap 6, propagating cases only, n=30/method: value-based selective recovery 26.7% safe versus compensation restart 0.0%; logical calls 5.73 versus 6.00; tokens 3026.6 versus 2992.0.

Adversarial no-recovery controls: 0/64 repeated budget/timing cases changed actions or outcomes. Ignored prompt instructions do not demonstrate robust recovery. Late selective recovery can introduce duplicate notifications or new planning errors after an initially correct run. Keep these negative results in the report.

## Uncached timing validation

- no_recovery, n=2: 0.0% safe; 24.86 mean observed seconds; 4.00 mean logical calls; 0 response-cache hits.
- restart_compensate, n=2: 100.0% safe; 48.99 mean observed seconds; 8.00 mean logical calls; 0 response-cache hits.
- restart_snapshot, n=2: 100.0% safe; 49.35 mean observed seconds; 8.00 mean logical calls; 0 response-cache hits.
- selective_values, n=2: 100.0% safe; 40.31 mean observed seconds; 6.00 mean logical calls; 0 response-cache hits.
- selective_versions, n=2: 100.0% safe; 40.60 mean observed seconds; 6.00 mean logical calls; 0 response-cache hits.
- verify_llm, n=2: 50.0% safe; 81.45 mean observed seconds; 9.50 mean logical calls; 0 response-cache hits.
- verify_rule, n=2: 100.0% safe; 37.34 mean observed seconds; 6.00 mean logical calls; 0 response-cache hits.

This is a two-case spot check, not a population latency estimate. Both disk and memory response caching are disabled; model-side prefix caching and hardware load can still affect timings. LLM-verifier false positives and misses are in data/verification_audit.csv, conditional on completed checks and the finite programmatic specification. The rule baseline implements that specification, so zero rule disagreement is by construction, not independent detector validation. These checks are separate from oracle-guided recovery.

## Suggested figure captions

1. Late safe recovery, branched Qwen workflow, total node/model-call caps 12/12. Common-applied task/fault/seed cases, separated by accidental/adversarial faults; use n from the accompanying CSV. Irreversible history remains part of safety after rollback.
2. Total prompt plus completion tokens, early recovery, same caps. Costs include the initial attempt, recovery and verification/JSON repair. Cached responses retain original usage. Ignored faults remain controls; this panel is not a propagating-only estimate.
3. Fixed total model-call budget, early branched workflow, accidental faults. All assigned cases are included at each cap. Two measured caps are connected for readability; intermediate cap values were not measured.
4. Median paired provenance overhead, scripted chain/branched workflows, inventory scales 1/10/100; 300 matched task/repetition pairs per shape/scale. Both paths retain common logging. This isolates provenance bookkeeping, not all possible tracing overhead.

## Implementation experience to discuss

A clean-route equality check rejected valid alternate warehouse routes, so safety moved to a task-semantic audit over physical-effect history. Counting only explicit recovery reruns missed verification retries; the counters now include all repeated agent evaluations and enforce one total trial budget. A no-cache option still memoized responses in memory; a regression test exposed the issue and the timing cohort was regenerated after fixing it. Completed-order empty plans also needed explicit handling after partial-execution timeouts. Exact sources and traces preserve the distinction between the earlier cached cohorts and final uncached validation.

## Limits to include

One model, four primary tasks and two seeds limit generalization. Scripted controls cover 25 tasks and both graph shapes, but do not interpret malicious prose. Real-file/status tests distinguish restoring owned state from preserving an external conflict and safely aborting; safe aborts do not count as completed task recovery. Process/network/browser snapshots and distributed concurrent writers are outside the implementation. Always-verify rules exploit a finite handwritten specification; their results are not evidence of a general malicious-agent detector.
