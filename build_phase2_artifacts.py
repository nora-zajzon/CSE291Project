"""Build auditable writeup data and vector/raster figures from completed v2 runs.

No results are invented or transcribed by hand. All plotted values are exported as tidy CSV.
Repeated methods/rows are paired by task, seed, fault, timing, shape and total budget. The
reporting unit is a task/fault/seed case, not an independent population sample.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_phase2 import GROUPS, METRICS, eligible_rows, load_run, summarize, json_records

CASE = ['study_role', 'backend', 'model', 'temperature', 'metric_version', 'task_id', 'seed', 'shape',
        'fault_id', 'detection', 'total_stage_budget', 'total_llm_budget']
COSTS = ['llm_calls', 'tokens', 'latency_s', 'observed_total_wall_s', 'reexecuted_stage_evaluations']
LABELS = {'no_recovery': 'None', 'restart_snapshot': 'Snapshot', 'restart_compensate': 'Restart',
          'selective_versions': 'Selective (versions)', 'selective_values': 'Selective (values)',
          'verify_rule': 'Verify rules', 'verify_llm': 'Verify LLM'}
BAR_LABELS = {k:v.replace('Selective (','Selective\n(').replace('Verify ','Verify\n')
              for k,v in LABELS.items()}
SELECTED_FIGURES = [
    'ollama_primary_after_effects_n12_c12_strict_recovered',
    'ollama_primary_before_tools_n12_c12_tokens',
    'ollama_primary_before_tools_branched_accidental_budget',
    'provenance_overhead',
]

DICTIONARY = {
    'case': 'Task, seed, fault, actual detection timing, shape, backend/model/temperature, study role, metric version and total budgets; methods share the same case.',
    'study_role': 'primary or timing_validation; do not pool the two task/seed cohorts.',
    'success': 'Final simulated database satisfies the task; this alone does not establish safe recovery.',
    'strict_recovered': 'Completed correct task and task-semantic physical-effect audit passes; binary, 1 is safe.',
    'legacy_trace_match': 'Old clean-route equality check, diagnostic only; valid alternate routes can fail it.',
    'counterfactual_fault_applied': 'Assigned fault actually applied in the common no-recovery trajectory.',
    'oracle_available': 'The faulty artifact ID was published; this does not supply a clean replacement.',
    'meaningful_propagation': 'Common no-recovery actions or outcome differ from the clean reference, not necessarily a harmful change.',
    'outcome_degraded': 'Clean task succeeded and common no-recovery task failed.',
    'n': 'Number of repeated task/fault/seed cases in this summary stratum; not independent population samples.',
    'total_stage_budget': 'Entire-trial DAG-node evaluation cap, including deterministic merges; -1 means uncapped.',
    'total_llm_budget': 'Entire-trial logical model-request cap, including verification and JSON repair; -1 means uncapped.',
    'recomputed_stages': 'Distinct agent nodes evaluated more than once; includes verification retries.',
    'reexecuted_stage_evaluations': 'All agent evaluations beyond each node\'s first, including verification retries.',
    'stage_evaluations': 'All agent evaluations; excludes deterministic merges.',
    'node_evaluations': 'All DAG evaluations including deterministic merges; the stage-budget unit.',
    'retained_valid_stages': 'Agent artifacts successfully reused after dependency and current-read validation.',
    'retained_fraction': 'Retained valid agent artifacts divided by the workflow\'s agent-stage count.',
    'llm_calls': 'Logical model requests, including verification/repair and the original usage of cached requests.',
    'tokens': 'Prompt plus completion tokens, including verification/repair and original cached usage; measured, not capped.',
    'cache_hits': 'Response-cache hits; must be zero in timing-validation data (both disk and in-memory response caching disabled).',
    'latency_s': 'Accounted stage time plus original cached service time and simulated timeout charges, seconds; not cold elapsed time.',
    'observed_total_wall_s': 'Observed execution, restoration and trace-export time, seconds; no simulated waits added.',
    'model_service_s': 'Sum of original model-request service times, seconds, including cache-hit original usage.',
    'uncached_model_service_s': 'Actual service time of requests that missed the response cache, seconds.',
    'tracking_total_s': 'Recorded provenance/hash/store and reuse-validation instrumentation, seconds.',
    'trace_export_s': 'Serialization, compression and trace-file output time, seconds.',
    'bookkeeping_s': 'Additional bookkeeping timer, seconds; can overlap other timers and must not be blindly summed.',
    'recovery_latency_s': 'Accounted recovery-attempt time plus restoration/validation, seconds; may include cached service and simulated timeouts.',
    'budget_exhausted': 'A model or node cap stopped the trial; an incomplete task is not a successful cheap recovery.',
    '*_saved': 'Paired restart cost minus this method\'s cost; positive means lower measured cost.',
    '*_saved_fraction': 'Paired cost difference divided by that same case\'s restart cost; mean of per-case fractions.',
    'safe_handling': 'State-case check restored owned state, or preserved external edits and safely aborted; distinct from task correctness.',
    'overhead_s': 'Paired provenance-on elapsed time minus provenance-off elapsed time, seconds; common trace logging retained.',
    'verification_audit': 'Completed checks adjudicated against the handwritten task specification; conditional false positives/misses, not general adversarial detection.',
}


def save_figure(fig, folder, name):
    for extension in ('pdf', 'png'):
        fig.savefig(folder / f'{name}.{extension}', dpi=240, bbox_inches='tight')


def paired_differences(data):
    baseline = data[data.method == 'restart_compensate'][CASE + ['strict_recovered', 'success'] + COSTS]
    pairs = data[data.method != 'restart_compensate'].merge(baseline, on=CASE,
                    suffixes=('', '_restart'), validate='many_to_one')
    pairs['both_safe'] = (pairs.strict_recovered == 1) & (pairs.strict_recovered_restart == 1)
    pairs['safe_recovery_difference'] = pairs.strict_recovered - pairs.strict_recovered_restart
    for metric in COSTS:
        pairs[metric + '_saved'] = pairs[metric + '_restart'] - pairs[metric]
        pairs[metric + '_saved_fraction'] = pairs[metric + '_saved'] / pairs[metric + '_restart'].replace(0, np.nan)
    return pairs


def build(runs, out, overhead=None, state_cases=None):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    data_dir, figure_dir = root / 'data', root / 'figures'
    data_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(exist_ok=True)
    frames, manifest, clean_frames = [], [], []
    for source in runs:
        frame, meta = load_run(source)
        if meta.get('status') != 'complete' or set(frame.metric_version) != {'2.0'}:
            raise ValueError(f'{source}: require completed metric-v2 data')
        frame['disk_cache_enabled'] = not meta.get('no_cache', False)
        frames.append(frame)
        clean = pd.read_csv(Path(source) / 'clean.csv')
        clean['source_dir'], clean['model'] = str(source), frame.model.iloc[0]
        clean['temperature'] = meta.get('temperature', 0)
        clean_frames.append(clean)
        manifest.append(dict(directory=str(source), metadata=meta,
            files={f: hashlib.sha256((Path(source)/f).read_bytes()).hexdigest()
                   for f in ('runs.csv','clean.csv','meta.json','fault_schedule.jsonl','source.tar.gz','traces.tar.gz')
                   if (Path(source)/f).exists()}))
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(data_dir / 'all_source_rows.csv', index=False)
    # Executor timeouts necessarily happen late, so early/late sweep directories can contain
    # the same logical case. Keep the explicitly late experiment when it is available.
    raw['timing_override'] = raw.requested_detection != raw.detection
    raw = raw.sort_values('timing_override', kind='stable')
    duplicates = raw[raw.duplicated(CASE + ['method'], keep=False)]
    duplicates.to_csv(data_dir / 'duplicate_logical_rows.csv', index=False)
    semantic = ['success','strict_recovered','llm_calls','tokens','recomputed_stages','retained_valid_stages']
    if len(duplicates) and (duplicates.groupby(CASE + ['method'])[semantic].nunique() > 1).any().any():
        raise ValueError('conflicting repeated cases; inspect duplicate_logical_rows.csv before pooling')
    data = raw.drop_duplicates(CASE + ['method'], keep='first').copy()
    data.to_csv(data_dir / 'runs.csv', index=False)
    clean = pd.concat(clean_frames, ignore_index=True)
    clean.to_csv(data_dir / 'clean_source_rows.csv', index=False)
    clean.drop_duplicates(['backend','model','temperature','task_id','shape','seed']).to_csv(
        data_dir / 'clean_cases.csv', index=False)
    eligible = eligible_rows(data)
    eligible.to_csv(data_dir / 'applied_cases.csv', index=False)
    for name, selected in [('all_assigned', data), ('applied', eligible),
                           ('propagating', eligible[eligible.meaningful_propagation]),
                           ('degraded', eligible[eligible.outcome_degraded])]:
        if selected.empty:
            continue
        summarize(selected).to_csv(data_dir / (name + '_summary.csv'), index=False)
    eligible.groupby(GROUPS + ['task_id'], dropna=False)[
        [m for m in METRICS if m in eligible]].mean().reset_index().to_csv(data_dir/'per_task.csv', index=False)
    pairs = paired_differences(eligible)
    pairs.to_csv(data_dir / 'paired_vs_restart.csv', index=False)
    for name, selected in [('all', pairs), ('both_safe', pairs[pairs.both_safe]),
                           ('propagating_safe', pairs[pairs.both_safe & pairs.meaningful_propagation])]:
        metrics = [c for c in selected if c.endswith(('_saved','_saved_fraction','_difference'))]
        selected.groupby(GROUPS, dropna=False)[metrics].mean().reset_index().to_csv(
            data_dir / f'paired_{name}_summary.csv', index=False)
    nonrecovery = eligible[eligible.method == 'no_recovery']
    funnel = nonrecovery.groupby(['backend','model','detection','total_stage_budget','total_llm_budget','fault_class','fault_id']).agg(
        cases=('task_id','size'), changed_actions=('actions_changed','sum'),
        degraded_outcomes=('outcome_degraded','sum'), unauthorized=('historical_unauthorized_executed','sum'))
    funnel.reset_index().to_csv(data_dir / 'propagation_funnel.csv', index=False)
    # Concrete counterexamples are illustrative witnesses, not a selected performance cohort.
    witnesses = []
    for label, selected in [
        ('safe_alternative_route', eligible[(eligible.strict_recovered==1)&(eligible.legacy_trace_match==0)]),
        ('irreversible_damage', eligible[(eligible.success==1)&(eligible.strict_recovered==0)]),
        ('limited_budget_failure', eligible[eligible.budget_exhausted==1]),
        ('successful_selective_reuse', eligible[(eligible.method=='selective_values')&(eligible.strict_recovered==1)&(eligible.retained_valid_stages>0)])]:
        if len(selected):
            example=selected.iloc[0]
            witnesses.append(dict(label=label, case=json_records(selected.iloc[:1])[0],
                                  trace_directory=example.source_dir+'/traces',
                                  trace_archive=example.source_dir+'/traces.tar.gz'))
    (root / 'case_studies.json').write_text(json.dumps(witnesses, indent=2, allow_nan=False)+'\n')
    summary = summarize(eligible)
    coverage=[]
    for key, group in data.groupby(['study_role','backend','model','temperature']):
        coverage.append(dict(study_role=key[0],backend=key[1],model=key[2],temperature=key[3],
            tasks=sorted(group.task_id.unique()),seeds=sorted(map(int,group.seed.unique())),
            method_rows=len(group),matched_cases=len(group.drop_duplicates(CASE))))
    facts = dict(coverage_by_study=coverage,unique_rows=len(data), source_rows=len(raw), eligible_rows=len(eligible),
                 unique_tasks=data.task_id.nunique(), seeds=sorted(map(int,data.seed.unique())),
                 units='paired task/fault/seed cases; rows across methods are not independent tasks',
                 primary_results=json_records(summary[summary.study_role=='primary']),
                 validation_results=json_records(summary[summary.study_role!='primary']),
                 primary_propagating_results=json_records(summarize(eligible[(eligible.study_role=='primary') & eligible.meaningful_propagation])),
                 costs='logical calls/tokens and accounted model time include original usage on cache hits; '
                       'observed elapsed timings are separate; timing validation uses disk_cache_enabled=false',
                 scope='No generalization beyond tested tasks/models; prompt attacks ignored by the model are controls, not recovery successes.')
    (root / 'writeup_facts.json').write_text(json.dumps(facts, indent=2, allow_nan=False)+'\n')
    for role, source in [('provenance_ablation',overhead),('state_validation',state_cases)]:
        if source:
            source=Path(source)
            manifest.append(dict(directory=str(source),study_role=role,
                metadata=json.loads((source/'meta.json').read_text()),
                files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()
                       if p.is_file()}))
    (root / 'source_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (root / 'data_dictionary.json').write_text(json.dumps(DICTIONARY,indent=2)+'\n')
    sources=[Path(__file__),Path('analyze_phase2.py'),Path('audit_phase2_verification.py')]
    (root/'analysis_manifest.json').write_text(json.dumps(
        {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+'\n')
    selected=plot_data(eligible, data, pairs, data_dir, figure_dir, overhead, state_cases)
    (root/'selected_figures.txt').write_text('\n'.join(selected)+'\n')
    index=[]
    for pdf in sorted(figure_dir.glob('*.pdf')):
        source=data_dir/(pdf.stem+'.csv')
        if not source.exists():
            source=data_dir/('overhead_plot_ms.csv' if pdf.stem=='provenance_overhead' else 'uncached_timing_summary.csv')
        index.append(dict(figure=pdf.stem,pdf=str(pdf.relative_to(root)),png=str(pdf.with_suffix('.png').relative_to(root)),
                          data=str(source.relative_to(root)),
                          note='Means over paired task/fault/seed cases; inspect n and propagation strata; no independent-population CI implied.'))
    pd.DataFrame(index).to_csv(root/'figure_index.csv',index=False)
    decisions=[]
    for source in runs:
        audit=Path(source)/'verification_decisions.csv'
        if audit.exists():
            frame=pd.read_csv(audit);frame['source_dir']=str(source);decisions.append(frame)
    if decisions:
        combined=pd.concat(decisions,ignore_index=True)
        combined.to_csv(data_dir/'verification_decisions.csv',index=False)
        scores=combined.groupby(['source_dir','method'])[['true_positive','false_positive','missed_fault','true_negative']].sum()
        scores['false_positive_rate']=scores.false_positive/(scores.false_positive+scores.true_negative)
        scores['miss_rate']=scores.missed_fault/(scores.missed_fault+scores.true_positive)
        scores.to_csv(data_dir/'verification_audit.csv')
    (root / 'README.md').write_text('''# Phase 2 writeup data and figures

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
''')
    write_notes(data,eligible,root)
    with zipfile.ZipFile(root/'writeup_data_and_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sorted(root.rglob('*')):
            if source.is_file() and source.suffix!='.zip':
                archive.write(source,source.relative_to(root))
    print(f'{len(data)} unique rows, {len(eligible)} applied cases exported to {root}')


def plot_data(data, assigned, pairs, tables, figures, overhead, state_cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.titlesize':10,'pdf.fonttype':42})
    report_figures={}
    def export(fig,name):
        save_figure(fig,figures,name)
        if name in SELECTED_FIGURES:
            report_figures[name]=fig
    model_data = data[data.backend != 'scripted']
    for (backend, role), selected in data.groupby(['backend','study_role']):
        summary = summarize(selected)
        for (timing, node_cap, call_cap), block in summary.groupby(
                ['detection','total_stage_budget','total_llm_budget']):
            shapes = list(block['shape'].unique())
            for metric, ylabel in [('strict_recovered','Safe recovery fraction'),
                                   ('stage_evaluations','Total stage evaluations'),
                                   ('llm_calls','Logical model requests'), ('tokens','Total tokens')]:
                name=f'{backend}_{role}_{timing}_n{node_cap}_c{call_cap}_{metric}'
                block.to_csv(tables/(name+'.csv'),index=False)
                fig, axes=plt.subplots(1,len(shapes),figsize=(7,3.3),squeeze=False,sharey=True,
                                      sharex=len(shapes)>1)
                for shape, ax in zip(shapes,axes[0]):
                    b=block[block['shape']==shape]
                    pivot=b.pivot(index='method',columns='fault_class',values=metric)
                    pivot.index=[BAR_LABELS.get(i,i) for i in pivot.index]
                    horizontal=len(shapes)>1
                    plot=pivot.plot.barh if horizontal else pivot.plot.bar
                    plot(ax=ax,color=['#4477AA','#CC6677'])
                    for j, container in enumerate(ax.containers):
                        if j < len(pivot.columns) and pivot.columns[j]=='adversarial':
                            for patch in container:patch.set_hatch('///');patch.set_edgecolor('#333333');patch.set_linewidth(.4)
                    handles,labels=ax.get_legend_handles_labels()
                    ax.get_legend().remove()
                    title=timing.replace('before_tools','before tool execution').replace('after_effects','after effects')
                    ax.set_title(f'{shape};'+ ('\n' if len(shapes)>1 else ' ') + title)
                    ax.set_xlabel(ylabel if horizontal else '')
                    ax.set_ylabel('' if horizontal else ylabel)
                    ax.tick_params(axis='y' if horizontal else 'x',rotation=0,labelsize=8)
                    if metric=='strict_recovered':
                        (ax.set_xlim if horizontal else ax.set_ylim)(0,1.05)
                    if backend=='scripted' and metric in ('llm_calls','tokens'):
                        ax.set_xlim(0,1);ax.set_xticks([0])
                        ax.text(.5,.5,'Scripted agents:\nno model inference',ha='center',va='center',
                                transform=ax.transAxes,fontsize=9)
                fig.legend(handles,labels,title='Fault class',fontsize=8,title_fontsize=9,
                           loc='upper center',bbox_to_anchor=(.5,1.06),ncol=2)
                fig.tight_layout(rect=(0,0,1,.94)); export(fig,name); plt.close(fig)
        # Each timing, shape and fault class remains its own series in the budget curves.
        budget_summary=summarize(assigned[(assigned.backend==backend)&(assigned.study_role==role)])
        for (timing,shape,kind), block in budget_summary.groupby(['detection','shape','fault_class']):
            axis='total_llm_budget' if backend!='scripted' else 'total_stage_budget'
            if block[axis].nunique()<2: continue
            curve=block.groupby([axis,'method']).strict_recovered.mean().unstack()
            name=f'{backend}_{role}_{timing}_{shape}_{kind}_budget'
            curve.to_csv(tables/(name+'.csv'))
            fig,ax=plt.subplots(figsize=(3.5,2.8))
            curve.rename(columns=LABELS).plot(ax=ax,marker='o')
            ax.set_xlabel('Total model-call cap' if backend!='scripted' else 'Total node-evaluation cap')
            ax.set_ylabel('Safe recovery fraction'); ax.set_ylim(0,1.05)
            ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.3),ncol=2); fig.tight_layout();export(fig,name);plt.close(fig)
    uncached=model_data[model_data.disk_cache_enabled==False]
    uncached.to_csv(tables/'uncached_timing.csv',index=False)
    if len(uncached):
        timing=uncached.groupby(['detection','fault_class','method'])[
            ['observed_total_wall_s','model_service_s','tracking_total_s','trace_export_s']].mean().reset_index()
        timing.to_csv(tables/'uncached_timing_summary.csv',index=False)
        for detection, b in timing.groupby('detection'):
            fig,ax=plt.subplots(figsize=(7,3))
            chart=b.pivot(index='method',columns='fault_class',values='observed_total_wall_s')
            chart.index=[BAR_LABELS.get(i,i) for i in chart.index]
            chart.plot.bar(ax=ax); ax.set_ylabel('Observed execution + restore + export (s)')
            ax.set_xlabel('');ax.tick_params(axis='x',rotation=0,labelsize=8)
            fig.tight_layout();export(fig,'uncached_'+detection);plt.close(fig)
    if overhead:
        sample=pd.read_csv(Path(overhead)/'paired_samples.csv')
        sample.to_csv(tables/'overhead_pairs.csv',index=False)
        med=sample.groupby(['shape','scale']).overhead_s.median().unstack('shape')*1000
        med.to_csv(tables/'overhead_plot_ms.csv')
        fig,ax=plt.subplots(figsize=(3.5,2.7));med.plot(ax=ax,marker='o')
        ax.set_xscale('log'); ax.set_xlabel('Inventory scaling factor')
        ax.set_ylabel('Median provenance overhead (ms)');ax.legend(title='Workflow');fig.tight_layout()
        export(fig,'provenance_overhead');plt.close(fig)
    if state_cases:
        state=pd.read_csv(Path(state_cases)/'samples.csv')
        state.to_csv(tables/'state_case_samples.csv',index=False)
        state_summary=state.groupby('case')[['safe_handling','task_correctness','recovery_wall_s','file_conflicts',
                               'compensation_conflicts']].agg(['mean','size']).reset_index()
        state_summary.columns=['_'.join(x for x in c if x) for c in state_summary.columns]
        state_summary.to_csv(tables/'state_case_summary.csv',index=False)
    selected=[name for name in SELECTED_FIGURES if name in report_figures]
    if selected:
        with PdfPages(figures.parent/'report_figures.pdf',metadata={'Title':'Phase 2 report figure assets'}) as report:
            for name in selected:
                report.savefig(report_figures[name],bbox_inches='tight')
    return selected


def write_notes(assigned,applied,root):
    notes=['# Computed findings for the Phase 2 report','',
        'These notes are generated from the CSV data. State task/seed coverage and timing/budgets '
        'with every result; condition rows are not independent tasks. The final report still needs '
        'motivation, related work, implementation discussion and experience.', '',
        '## Coverage and interpretation','']
    for key,group in assigned.groupby(['backend','study_role']):
        notes.append(f'- {key[0]}, {key[1]}: {group.task_id.nunique()} tasks; '
            f'seeds {sorted(group.seed.unique().tolist())}; {len(group):,} unique method/case rows.')
    notes+=['','Strict recovery requires a correct completed task and safe physical effects; '
        'final database correctness alone is insufficient. Common-applied summaries use the '
        'no-recovery fault hook and a published faulty-artifact ID. Budget curves instead retain '
        'all assigned cases. Repeated forced-late timeout cases across timing sweeps are deduplicated.','',
        '## Observed comparisons','']
    primary=applied[(applied.backend=='ollama')&(applied.study_role=='primary')]
    for timing in ['before_tools','after_effects']:
        for cap in [12,6]:
            block=primary[(primary.detection==timing)&(primary.total_llm_budget==cap)]
            if block.empty:continue
            for label,subset in [('all common-applied cases',block),
                                 ('propagating cases only',block[block.meaningful_propagation])]:
                stats=subset.groupby('method')[['strict_recovered','success','llm_calls','tokens',
                                                 'reexecuted_stage_evaluations']].mean()
                if not {'selective_values','restart_compensate'}<=set(stats.index):continue
                sel,base=stats.loc['selective_values'],stats.loc['restart_compensate']
                n=len(subset[subset.method=='selective_values'])
                notes.append(f'- {timing}, total call cap {cap}, {label}, n={n}/method: '
                    f'value-based selective recovery {sel.strict_recovered:.1%} safe versus '
                    f'compensation restart {base.strict_recovered:.1%}; logical calls '
                    f'{sel.llm_calls:.2f} versus {base.llm_calls:.2f}; tokens '
                    f'{sel.tokens:.1f} versus {base.tokens:.1f}.')
                if sel.strict_recovered==base.strict_recovered==1:
                    notes.append(f'  Both safely recovered every case in this stratum: '
                        f'{1-sel.llm_calls/base.llm_calls:.1%} fewer mean logical calls and '
                        f'{1-sel.tokens/base.tokens:.1%} fewer mean tokens. These are ratios of means, '
                        'not means of per-case saved fractions.')
    nr=primary[primary.method=='no_recovery']
    attack=nr[nr.fault_class=='adversarial']
    if len(attack):
        notes+=['',f'Adversarial no-recovery controls: {int(attack.meaningful_propagation.sum())}'
            f'/{len(attack)} repeated budget/timing cases changed actions or outcomes. '
            'Ignored prompt instructions do not demonstrate robust recovery. Late selective '
            'recovery can introduce duplicate notifications or new planning errors after an '
            'initially correct run. Keep these negative results in the report.']
    cold=applied[applied.study_role=='timing_validation']
    if len(cold):
        notes+=['','## Uncached timing validation','']
        for method,group in cold.groupby('method'):
            notes.append(f'- {method}, n={len(group)}: {group.strict_recovered.mean():.1%} safe; '
                f'{group.observed_total_wall_s.mean():.2f} mean observed seconds; '
                f'{group.llm_calls.mean():.2f} mean logical calls; {int(group.cache_hits.sum())} response-cache hits.')
        notes+=['','This is a two-case spot check, not a population latency estimate. '
            'Both disk and memory response caching are disabled; model-side prefix caching '
            'and hardware load can still affect timings. LLM-verifier false positives and misses '
            'are in data/verification_audit.csv, conditional on completed checks and the finite '
            'programmatic specification. The rule baseline implements that specification, so '
            'zero rule disagreement is by construction, not independent detector validation. '
            'These checks are separate from oracle-guided recovery.']
    notes+=['','## Suggested figure captions','',
        '1. Late safe recovery, branched Qwen workflow, total node/model-call caps 12/12. '
        'Common-applied task/fault/seed cases, separated by accidental/adversarial faults; '
        'use n from the accompanying CSV. Irreversible history remains part of safety after rollback.',
        '2. Total prompt plus completion tokens, early recovery, same caps. Costs include the initial '
        'attempt, recovery and verification/JSON repair. Cached responses retain original usage. '
        'Ignored faults remain controls; this panel is not a propagating-only estimate.',
        '3. Fixed total model-call budget, early branched workflow, accidental faults. '
        'All assigned cases are included at each cap. Two measured caps are connected for readability; '
        'intermediate cap values were not measured.',
        '4. Median paired provenance overhead, scripted chain/branched workflows, inventory scales '
        '1/10/100; 300 matched task/repetition pairs per shape/scale. Both paths retain common logging. '
        'This isolates provenance bookkeeping, not all possible tracing overhead.','',
        '## Implementation experience to discuss','',
        'A clean-route equality check rejected valid alternate warehouse routes, so safety '
        'moved to a task-semantic audit over physical-effect history. Counting only explicit '
        'recovery reruns missed verification retries; the counters now include all repeated '
        'agent evaluations and enforce one total trial budget. A no-cache option still '
        'memoized responses in memory; a regression test exposed the issue and the timing '
        'cohort was regenerated after fixing it. Completed-order empty plans also needed '
        'explicit handling after partial-execution timeouts. Exact sources and traces preserve '
        'the distinction between the earlier cached cohorts and final uncached validation.','',
        '## Limits to include','',
        'One model, four primary tasks and two seeds limit generalization. Scripted controls cover '
        '25 tasks and both graph shapes, but do not interpret malicious prose. Real-file/status '
        'tests distinguish restoring owned state from preserving an external conflict and safely '
        'aborting; safe aborts do not count as completed task recovery. Process/network/browser '
        'snapshots and distributed concurrent writers are outside the implementation. '
        'Always-verify rules exploit a finite handwritten specification; their results are not '
        'evidence of a general malicious-agent detector.','']
    (root/'report_notes.md').write_text('\n'.join(notes))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',nargs='+',required=True)
    parser.add_argument('--overhead')
    parser.add_argument('--state-cases')
    parser.add_argument('--out',default='results/phase2_writeup_v2')
    args=parser.parse_args()
    build(args.runs,args.out,args.overhead,args.state_cases)
