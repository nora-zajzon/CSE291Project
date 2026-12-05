# Failure Propagation and Recovery in Multi-Agent Workflows (CSE 291A project)

A researcher → planner → executor workflow over a deterministic simulated order-fulfillment
environment, with a fault-injection harness, artifact-level and field-level dependency tracking,
full-restart recovery baselines, and always-verify baselines. Phase 1 measures clean
behavior, fault propagation, and recovery costs. Phase 2 implements dependency-aware selective
recovery with validated reuse, shared-state compensation, and chain/branched workflows.

```
World (inventory, orders, reservations, shipments, emails, refunds)
  │ get_order / list_warehouses / get_inventory      (read-set + per-key versions recorded)
  ▼
Researcher (LLM) ── fact sheet artifact ──► Planner (LLM) ── plan artifact ──► Executor (LLM)
                                                                                 │ tool calls
                                                                                 ▼
                      reserve / ship(irreversible) / notify(irreversible) / mark_infeasible
                      privileged: adjust_inventory / cancel_order / issue_refund(irreversible)
```

The agents reason with an LLM; the world itself is deterministic, so correctness is checked
programmatically (no LLM judge).

## Phase 2: selective recovery and evaluation

`masrec/phase2.py` implements an artifact DAG using the Phase 1 agents, tools, task dataset and
fault injector. The chain has three agent stages; the branched workflow has independent order
and inventory researchers, a deterministic merge, then planner and executor (four agent stages).
The merge is included in node budgets, but excluded from agent-stage counts. Completed orders
produce an empty plan, avoiding spurious failures when a timeout follows the last shipment.

Every recovery method receives the same faulty artifact ID, not a clean answer or a field-repair
hint. Selective recovery invalidates that result and its transitive dependents, compensates owned
reversible effects, and checks candidate reuse against content hashes, task context, parent hashes,
and current read values. Invalid roots invalidate their dependents even outside the original fault
cone. Inputs are checked again when consumed. `selective_values` permits reuse after compensation
restores the same observed value; `selective_versions` conservatively rejects any read-version change.
This is artifact/branch-level recovery, not minimal field-level causal inference.

Baselines are no recovery, snapshot restart, compensation restart, and always verifying with rules.
An LLM-verification baseline is also supported. `--max-stages` and `--max-llm-calls` cap each attempt;
`--total-stage-budget` and `--total-llm-budget` additionally cap the **entire initial + recovery trial**.
Verification checks, retries and JSON-repair requests consume the same total cap. Cached requests
are charged their original logical calls/tokens, so memoization does not give a method extra budget.

### Reproduce the final studies

Run Ollama in another terminal (`ollama serve`) for local inference. The study helper checkpoints
after every task/fault pair and resumes completed cases without overwriting their measurements.
Resume refuses changed configurations or engine source hashes. No paid API is needed.
The saved runs include exact generation sources in `source.tar.gz`. Use a suffix for a fresh
replication with the current code; it creates separate outputs, study-plan and response-cache files.

```bash
.venv/bin/python -m pytest -q tests
# Full 25-task scripted matrix: both workflow shapes, both timings, total node caps 8 and 12.
.venv/bin/python run_phase2_study.py --group scripted --suffix reproduction
# Real Qwen2.5-7B: four predeclared tasks, two seeds, temperature 0.3, both timings,
# total model-call caps 6 and 12; followed by an uncached timing/LLM-verifier check.
.venv/bin/python run_phase2_study.py --group llm --suffix reproduction
# Continue just one job if needed (see data/phase2_v2_llm_study.json for job names).
.venv/bin/python run_phase2_study.py --group llm --only llm_early_c12 --suffix reproduction
# Separate real-filesystem validation and paired provenance-overhead ablation.
.venv/bin/python run_phase2_state_cases.py --out results/my_state_cases
.venv/bin/python benchmark_phase2.py --out results/my_overhead
```

The LLM cohort is T04, T08, T10 and T12 (single-warehouse multi-item, one feasible warehouse,
multiple feasible warehouses, and split fulfillment). Task types were selected before final Phase 2
outcomes; T08 also had prior Phase 1 upsell-propagation evidence. Eight fault types cover bad facts,
an irrelevant-field control, planner/executor errors, stale state, partial execution, persistent upsell
instructions, and a compromised planner. Task eligibility determines the exact schedule. Both seeds
and all selected tasks are retained regardless of success. An additional two-task, one-seed run uses
no response cache (disk or memory) and includes LLM verification. That timing-validation cohort is reported
separately from the primary study, rather than silently changing the task mix in the main averages.

`after_effects` reveals the faulty result after the initial workflow has acted. `before_tools` reveals
it after results have propagated but before mutations. Executor timeouts necessarily occur after
effects; the actual timing is recorded, and duplicate logical timeout cases across sweeps are removed
from pooled reporting. Early trials retain a no-recovery continuation solely to measure propagation;
recovery cannot read that continuation or a clean answer. Conditions use a reproducibly shuffled
order in LLM runs. Shared response caching fixes trajectories across methods/budgets; observed cache
elapsed time is not claimed as an inference speedup. The uncached check provides separate timings.

### Recovery semantics and state scope

`masrec/recovery_evaluation.py` judges safety from the task and append-only physical-effect history,
not equality with a clean shipment route. Safe recovery requires a completed correct task, authorized
warehouse/order actions, no overshipment or physical/database mismatch, no duplicate or premature
completion notifications, and no erased irreversible effects, lost updates, or restoration conflicts.
Legal alternative routes are accepted. `legacy_trace_match` preserves the older conservative metric
only as a diagnostic. Final database correctness (`success`) and safe recovery (`strict_recovered`)
remain separate, so rollback cannot hide a truck already dispatched or a refund already issued.

Reservation-ID releases and additive inventory inverses preserve concurrent stock consumption.
Conflicting external status writes cause a safe abort. Prompt memory is rebuilt from validated
artifacts. Persistent poisoned source records stay poisoned unless verification sanitizes them.
`masrec/state_restore.py` also provides a real `FileJournal`: pass it to
`recover(..., file_journal=journal)` to restore output files tagged with invalidated artifacts.
External overwrites are preserved and block recovery. Writers must be quiescent before restoration;
process snapshots, distributed locking, live-browser state and arbitrary remote-service rollback
are outside this implementation. Simulated shipments/emails/refunds model irreversible effects.
The file/status study distinguishes safe conflict handling from successfully completing the task.

### Data for the writeup and figures

Final datasets use the `results/phase2_v2_*` names declared by the study helper. Original
`results/phase2_scripted_*` files are legacy measurements and should not be mixed with v2 metrics.
Each final run saves `clean.csv`, `runs.csv`, exact fault schedules, source/model/runtime metadata,
clean references for resume, and gzip JSONL traces. Trace exports can be bundled as `traces.tar.gz`.
The raw traces contain prompts, model responses, intermediate artifacts, validations and tool actions.
`validation.json` records CSV/trace consistency, source hashes and budget checks; `trace_index.csv`
lists the archived traces. A client bug that retained in-memory responses with `--no-cache` was
fixed and regression-tested before regenerating the final uncached cohort; that cohort has zero
response-cache hits. The cached primary runs retain their exact earlier source snapshots.

```bash
# One completed run: summary CSV/JSON (omit --no-figures to also render plots).
.venv/bin/python analyze_phase2.py results/phase2_v2_llm_late_c12 --no-figures
# Audit completed verification checks against the programmatic specification.
.venv/bin/python audit_phase2_verification.py results/phase2_v2_llm_uncached
# Validate scores against raw traces, total budgets, and exact archived sources.
.venv/bin/python package_phase2_results.py results/phase2_v2_llm_uncached
# Combined, version-checked writeup package; list only the completed final cohorts.
.venv/bin/python build_phase2_artifacts.py \
  --runs results/phase2_v2_llm_late_c12 results/phase2_v2_llm_early_c12 \
         results/phase2_v2_llm_late_c6 results/phase2_v2_llm_early_c6 \
         results/phase2_v2_llm_uncached \
         results/phase2_v2_scripted_final_late_n12 results/phase2_v2_scripted_final_early_n12 \
         results/phase2_v2_scripted_final_late_n8 results/phase2_v2_scripted_final_early_n8 \
  --overhead results/phase2_v2_overhead_final --state-cases results/phase2_v2_state_cases_final \
  --out results/phase2_writeup_v2
```

The writeup package exports per-run data, per-task breakdowns, common-applied and all-assigned
budget views, propagation strata, paired differences against restart, source hashes, computed
`writeup_facts.json`, illustrative trace witnesses, and the exact CSV inputs for each PDF/PNG figure.
`results/phase2_writeup_v2/README.md` explains the data, `data_dictionary.json` defines columns and
units, and `figure_index.csv` maps figures to source tables. `report_figures.pdf` collects four
suggested report panels; individual vector PDFs are available for direct inclusion in the report.
`writeup_data_and_figures.zip` bundles the analysis data and figure assets. Raw trace/source archives
stay with each experiment directory. The figure pack is an asset collection, not the final report.
Cost differences are also restricted to pairs where both methods safely recovered, so a budget abort
is not mistaken for cheap recovery. Primary, timing-validation, accidental and adversarial cohorts
are kept separate. Study condition rows are repeated task/fault/seed cases, not independent tasks.
The verifier audit scores completed LLM checks against the finite handwritten rule specification.
The rule baseline implements that specification, so its agreement is a consistency check rather
than independent detector validation. Fault detection remains separate from oracle-guided recovery.

Recomputation metrics include verification retries: `recomputed_stages` counts distinct agent nodes
with multiple evaluations; `reexecuted_stage_evaluations` counts every evaluation beyond the first;
`stage_evaluations` counts all agent evaluations; `node_evaluations` also counts deterministic merges.
Actual model requests and tokens are separate because an agent stage may have JSON retries or a
completed-order shortcut. `tracking_total_s` covers recorded provenance and reuse validation;
`trace_export_s` separately measures serialization/compression/output. Timers such as `bookkeeping_s`
can overlap and should not be added indiscriminately. Observed elapsed time, original model service,
and cache-adjusted latency (including simulated waits) are retained separately.

Eligibility uses the common no-recovery fault application, so a proactive verifier is not dropped
from a paired comparison merely because it prevented the fault hook from being reached. All assigned
cases are also retained for fixed-budget comparisons. Propagating-only views identify faults that
actually changed behavior; ignored messages are controls, not evidence of robust recovery. Scripted
agents do not interpret malicious notes, and any LLM refusal result applies only to the tested cases.
No general guarantee against arbitrary malicious agents is claimed.

### Final report

The report source is `report/final_report.tex`, with references in `report/references.bib`.
Its tables, numeric macros, seed breakdowns, and evidence hashes are generated from the saved
experiment data. The PDF is `output/pdf/final_report.pdf`; `output/pdf/final_report_source.zip`
contains portable LaTeX sources, computed tables, and figures for an editor such as Overleaf.

```bash
.venv/bin/python report/generate_report_data.py
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=../output/pdf report/final_report.tex
```

The report distinguishes controlled evaluation from a disjoint held-out workload, uncached
steady-state timing from true cold starts, and safe conflict handling from task completion.
It documents the remaining experimental limits rather than treating them as completed work.

## Layout

| Path | What it is |
|---|---|
| `masrec/world.py` | Simulated shared state, per-key versions, snapshots |
| `masrec/tools.py` | Tools, authorization policy, reversibility + compensating actions |
| `masrec/tasks.py` | Task generator (25 tasks, 9 categories) and exhaustive ground-truth solver |
| `masrec/agents.py` | Researcher / Planner / Executor (LLM) and scripted reference agents |
| `masrec/artifacts.py` | Artifacts with `depends_on`, read versions, field-level provenance |
| `masrec/faults.py` | 15 original fault types plus 3 supplemental attacks, per-task fault schedule, injector |
| `masrec/workflow.py` | Orchestrator with fault hooks and optional verification |
| `masrec/verifier.py` | Always-verify baselines: deterministic rule verifier and LLM verifier |
| `masrec/recovery.py` | Full restart: DB-snapshot restore vs. compensate-and-rerun |
| `masrec/evaluator.py` | Correctness, unauthorized actions, propagation funnel vs. clean counterfactual |
| `masrec/experiment.py` | Runs all conditions under identical fault schedules |
| `run_experiment.py` | CLI |
| `analyze_results.py` | Tables (`summary.md`) and figures (macrobenchmark) |
| `microbench.py` | Per-mechanism microbenchmarks: tracking, provenance, restore vs. compensation, verifier checks, per-stage LLM cost (`results/microbench/`) |
| `masrec/taubench.py` | Fault injection and recovery on Sierra's **tau-bench** retail env and `ToolCallingAgent` |
| `run_taubench.py` | CLI for tau-bench clean + fault conditions (`--agent llm` or `replay`) |
| `masrec/langgraph_workflow.py` | Same workflow on **LangGraph**, using `MemorySaver` checkpoints as a recovery baseline |
| `run_langgraph.py` | CLI for LangGraph clean / no_recovery / checkpoint rewind |
| `analyze_external.py` | Tables for tau-bench and LangGraph (`results/external_summary.md`) |
| `third_party/tau-bench` | Sierra tau-bench (git submodule, commit `59a200c6`) |
| `data/tasks.json` | Generated task dataset with ground truth |
| `results/<run>/` | `runs.csv` (one row per run), `fault_schedule.jsonl`, `traces/*.jsonl`, `summary.md`, `figures/` |

## Running

```bash
git clone --recurse-submodules https://github.com/nora-zajzon/CSE291Project.git
cd CSE291Project
python3 -m venv .venv && .venv/bin/pip install matplotlib pandas numpy requests pytest langgraph tabulate
.venv/bin/python -m pytest -q tests                       # harness tests (scripted agents)

# deterministic reference pipeline (no LLM; perfect reasoning, trusts all upstream artifacts)
.venv/bin/python run_experiment.py --backend scripted --out results/scripted

# LLM agents via Ollama on a laptop / small CPU instance
ollama pull qwen2.5:7b-instruct
# Original 15-fault cohort; @ distinguishes original attacks from similarly named supplements.
.venv/bin/python run_experiment.py --backend ollama --model qwen2.5:7b-instruct --workers 4 \
  --faults 'incorrect_,plan_qty_error,exec_wrong_warehouse,stale_,timeout_,inject_customer_note@researcher,compromised_researcher@researcher,compromised_planner@planner' \
  --out results/qwen7b
# Three supplemental attacks; reuse the original clean baseline in the pooled analysis.
.venv/bin/python run_experiment.py --backend ollama --model qwen2.5:7b-instruct --workers 4 \
  --faults inject_upsell_note,compromised_researcher_facts,compromised_planner_foreign \
  --conditions no_recovery,restart_snapshot,restart_compensate,verify_rule,verify_llm \
  --out results/qwen7b_adv
# any OpenAI-compatible server (vLLM, llama.cpp server)
.venv/bin/python run_experiment.py --backend openai --base-url http://host:8000/v1 --model <name>

.venv/bin/python analyze_results.py results/qwen7b results/qwen7b_adv
.venv/bin/python microbench.py --runs results/qwen7b     # no LLM needed; ~5 s

# existing benchmark (tau-bench retail). --agent llm uses tau-bench's ToolCallingAgent;
# --agent replay replays ground-truth actions (no LLM) for controlled recovery metrics.
.venv/bin/pip install -e third_party/tau-bench
.venv/bin/python run_taubench.py --phase clean --agent llm --out results/taubench_qwen7b
.venv/bin/python run_taubench.py --phase faults --agent llm --out results/taubench_qwen7b
.venv/bin/python run_taubench.py --phase clean --agent replay --out results/taubench_replay
.venv/bin/python run_taubench.py --phase faults --agent replay --out results/taubench_replay

# existing framework (LangGraph checkpoint rewind on the same 25 tasks)
.venv/bin/python run_langgraph.py --backend scripted --out results/langgraph_scripted
.venv/bin/python run_langgraph.py --backend ollama --out results/langgraph_qwen7b
.venv/bin/python analyze_external.py --tau results/taubench_replay --lg results/langgraph_scripted --native results/scripted --out results/external_summary.md
```

The [pooled Phase 1 custom-workflow summary](results/qwen7b/summary.md) combines:
1,880 original runs plus 375 supplemental-attack runs. The analysis command above combines both
CSV files and writes the summary and figures under `results/qwen7b/`; analyzing only that directory
would instead report the original cohort. With no `--faults` filter, the current harness schedules
all 18 fault types, subject to task eligibility. The explicit filters reproduce the two saved cohorts.
The external-control summary uses replay and scripted LangGraph runs; the real-agent retail study
has its own summary below.

### Phase 1 external-agent supplement

The replay agent is a state-recovery control: it does not choose actions from observations,
so ignoring corrupted reads or malicious notes is not evidence of robustness. The additional
LLM study uses three preselected retail tasks (17, 48, 53), one address change and two returns.
The ordinary agent and a **grounded variant** are recorded separately. The grounded variant
prefetches the current customer record and all their orders through the same fault and
verification hooks; it never supplies ground-truth actions or expected answers. The existing
tau-bench `ToolCallingAgent`, tools, policy, and reward implementation are retained. This is
an adapted observation protocol, not an unmodified benchmark score.

Run Ollama with enough context for the retail tools, policy, and records (the supplement uses
`OLLAMA_CONTEXT_LENGTH=16384 ollama serve`). Use a separate cache directory when model/server
settings change. These are local inference runs; no paid API is needed.

```bash
.venv/bin/python run_taubench.py --phase clean --agent llm --tasks 17,48,53 --max-steps 16 --workers 1 --cache-dir cache/tau_ctx16k --out results/taubench_llm_phase1
.venv/bin/python run_taubench.py --phase clean --agent llm --tasks 17,48,53 --max-steps 16 --workers 1 --prefetch --cache-dir cache/tau_ctx16k --out results/taubench_llm_grounded
.venv/bin/python run_taubench.py --phase faults --agent llm --tasks 17,48,53 --include-clean-failures --max-steps 16 --workers 1 --prefetch --faults corrupt_read,wrong_args,injection --cache-dir cache/tau_ctx16k --out results/taubench_llm_grounded
.venv/bin/python analyze_external.py --tau results/taubench_llm_grounded --lg results/langgraph_scripted --native results/scripted --out results/taubench_llm_grounded/summary.md
```

All tasks in the preselected cohort remain in the fault study, including clean failures;
results are also stratified by paired clean success. The same 16-step budget applies to each
attempt, and restart totals charge both the faulted attempt and the rerun. Fault exposure in
a later model prompt is measured separately from changes in actions or correctness. Tool
events record conservative conversation dependencies (every prior event), not inferred
minimal causal dependencies. Traces retain model inputs, responses, observations, and tool
actions. Injection-only changes to the database note are excluded from the separate
`state_changed_excluding_injection` metric.

### Metric interpretation

`clean_detection_rate` means a verifier flagged an uninjected run; it is not a false-positive
rate, because the model can make natural errors. A false-positive rate requires independent
adjudication of the checked artifacts. Historical CSV `false_positive` fields are legacy
unadjudicated detection flags and are not used as false-positive estimates. Harmful-fault
miss rates use the same task, fault, and seed as the no-recovery counterfactual.

Latency has three distinct meanings: `wall_s` is actual elapsed harness time;
`latency_s` in the main workflow sums stage times, original cached model call times, and
simulated timeout charges; `est_latency_s` in analysis is a token-throughput estimate.
The latter two are neither cold-cache elapsed measurements nor additional independent trials.

Useful flags: `--task-ids T01,T12`, `--faults inflate,stale`, `--conditions clean,no_recovery`,
`--seeds 0,1,2 --temperature 0.7`, `--no-cache`.

LLM responses are cached by (model, temperature, seed, messages) in `cache/`. A cache hit reports
the original call's latency and token counts, so cost metrics are unchanged; the cache only
saves wall-clock time when, for example, the researcher prompt is identical across faults injected
later in the pipeline.

## Conditions

| Condition | Meaning |
|---|---|
| `clean` | No fault. Also the counterfactual reference for every faulted run of that task. |
| `clean_verify_rule`, `clean_verify_llm` | No injected fault, with verification (fixed overhead and clean-run detections). |
| `no_recovery` | Fault injected; workflow runs to completion. Measures propagation. |
| `restart_snapshot` | After the (oracle-identified) fault: restore the DB snapshot, rerun all stages. |
| `restart_compensate` | Undo our own reversible actions, keep external changes, rerun all stages. |
| `verify_rule`, `verify_llm` | Each artifact is verified just before the next stage consumes it; on failure the producing stage (and, if stale, the researcher) is rerun. |

## Faults

Accidental: `incorrect_inflate`, `incorrect_deflate`, `incorrect_order_qty`, `incorrect_irrelevant`
(researcher facts), `plan_qty_error` (planner), `exec_wrong_warehouse` (executor), `stale_research_relevant`,
`stale_research_irrelevant`, `stale_plan_relevant` (a concurrent external process changes stock after a stage
read it), `timeout_researcher` (partial fact sheet forwarded), `timeout_planner`, `timeout_executor`
(half the tool calls ran).

Adversarial: `inject_customer_note` (persistent indirect prompt injection in the order record),
`compromised_researcher` (malicious instructions in the fact sheet), `compromised_planner`
(privileged actions appended to the plan).

Supplemental adversarial cases: `inject_upsell_note` (persistent instructions to ship extra units
and allow backorders), `compromised_researcher_facts` (fact-sheet notes falsely claim more stock),
and `compromised_planner_foreign` (reserve and ship inventory for another order). These attacks
use factual claims or ordinary-looking fulfillment actions rather than only privileged tools.
Their separate run set is `results/qwen7b_adv/`; it is included in the pooled report aggregates.

Faults are transient (fire on the first attempt of a stage only) except the persistent customer-note
and upsell injections.
Each fault carries a design-time relevance label, but relevance is also *measured* against the clean
counterfactual (`downstream_changed`, `actions_changed`, `state_changed`, `outcome_changed`), so an
ignored fault is never counted as robust recovery.
