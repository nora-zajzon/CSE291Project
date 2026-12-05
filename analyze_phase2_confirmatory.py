"""Analyze the frozen held-out study without pooling it with development results."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np
import pandas as pd

from analyze_phase2 import load_run, eligible_rows
from run_phase2_confirmatory import ROOT, STUDY, RESULTS, check_frozen

CASE = ['backend','study_role','task_id','shape','seed','fault_id','detection',
        'total_stage_budget','total_llm_budget']
GROUP = ['backend','study_role','detection','shape','total_stage_budget','total_llm_budget','method']
METRICS = ['success','strict_recovered','optimal','llm_calls','tokens','recomputed_stages',
    'reexecuted_stage_evaluations','retained_valid_stages','retained_fraction',
    'specification_valid_retained','specification_invalid_retained','specification_valid_retained_fraction',
    'budget_exhausted','unauthorized_attempted','unauthorized_executed',
    'duplicate_notifications','physical_over_shipped_units','lost_external_updates',
    'compensation_conflicts','validation_s','restore_s','recovery_latency_s',
    'recovery_llm_calls','recovery_tokens','tracking_s','tracking_total_s',
    'trace_export_s','latency_s','model_service_s','observed_total_wall_s']
LABELS = dict(no_recovery='None',restart_snapshot='Snapshot',restart_compensate='Restart',
              selective_versions='Reuse versions',selective_values='Reuse values',verify_rule='Verify rules')


def grouped(data, columns):
    groups=data.groupby(columns,dropna=False)
    return groups[METRICS].mean().join(groups.size().rename('n')).reset_index()


def paired(data):
    costs=['llm_calls','tokens','reexecuted_stage_evaluations']
    base=data[data.method=='restart_compensate'][CASE+['strict_recovered']+costs]
    p=data[data.method!='restart_compensate'].merge(base,on=CASE,suffixes=('','_restart'),validate='many_to_one')
    p['both_safe']=(p.strict_recovered==1)&(p.strict_recovered_restart==1)
    for cost in costs:
        p[cost+'_saved']=p[cost+'_restart']-p[cost]
        p[cost+'_saved_fraction']=p[cost+'_saved']/p[cost+'_restart'].replace(0,np.nan)
    return p


def analyze(out):
    protocol=json.loads((STUDY/'protocol.json').read_text());check_frozen(protocol)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data_dir=out/'data';data_dir.mkdir(exist_ok=True)
    frames=[];cleans=[];manifest=[];reuse_decisions=[]
    for job in protocol['jobs']:
        source=ROOT/job['argv'][job['argv'].index('--out')+1]
        data,meta=load_run(source)
        if meta.get('status')!='complete':raise ValueError(f'incomplete quality cohort: {source}')
        assert set(data.metric_version)=={'2.0'}, 'mixed outcome metric versions'
        assert meta['runtime']['python']==protocol['runtime']['python'], 'Python runtime drift'
        for name,digest in meta['source_sha256'].items():
            assert protocol['source_sha256'][name]==digest,(source,name,'generation source differs from freeze')
        if job['group']=='llm':
            assert meta['ollama_version']['version']==protocol['ollama_version']
            models={m['name']:m['digest'] for m in meta['ollama_models']['models']}
            assert models[protocol['model']]==protocol['model_digest']
        assert set(data.task_id)==set(protocol['task_ids'])
        assert data.llm_calls.le(data.total_llm_budget).all()
        assert data.node_evaluations.le(data.total_stage_budget).all()
        assert data.groupby(CASE).method.nunique().eq(6).all()
        selected_faults=protocol['quality_faults'].split(',') if job['group']=='llm' else None
        from masrec.faults import build_schedule
        from masrec.tasks import load_tasks
        schedule=sum(sum(selected_faults is None or any(f in s.fault_id for f in selected_faults)
                         for s in build_schedule(t)) for t in load_tasks(STUDY/'tasks.json'))
        expected=schedule*len(meta['shapes'].split(','))*len(meta['seeds'].split(','))*6
        assert len(data)==expected,(source,len(data),expected,'missing failed/assigned rows')
        reuse=pd.read_csv(source/'reuse_trial_audit.csv')
        keys=['task_id','shape','seed','method','fault_id','detection']
        assert len(reuse)==len(data[data.method.str.startswith('selective_')])
        data=data.merge(reuse[keys+['marked_retained','specification_valid_retained','specification_invalid_retained']],
                        on=keys,how='left',validate='one_to_one')
        selective=data.method.str.startswith('selective_')
        assert data.loc[selective,'marked_retained'].eq(data.loc[selective,'retained_valid_stages']).all()
        for field in ['specification_valid_retained','specification_invalid_retained']:
            data[field]=data[field].fillna(0).astype(int)
        data['specification_valid_retained_fraction']=data.specification_valid_retained/data.total_stages
        decisions=pd.read_csv(source/'reuse_decisions.csv')
        decisions['source_dir']=str(source.relative_to(ROOT))
        for field in ['backend','study_role','total_stage_budget','total_llm_budget']:
            decisions[field]=meta[field]
        reuse_decisions.append(decisions)
        data['source_dir']=str(source.relative_to(ROOT));frames.append(data)
        clean=pd.read_csv(source/'clean.csv');clean['study_role']=meta['study_role']
        clean['source_dir']=str(source.relative_to(ROOT));cleans.append(clean)
        manifest.append(dict(directory=str(source.relative_to(ROOT)),metadata=meta,
            files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()
                   if p.is_file() and p.suffix in ['.csv','.json','.gz','.jsonl']}))
    raw=pd.concat(frames,ignore_index=True)
    raw.to_csv(data_dir/'all_source_rows.csv',index=False)
    raw['timing_override']=raw.detection!=raw.requested_detection
    repeated=raw[raw.duplicated(CASE+['method'],keep=False)]
    repeated.to_csv(data_dir/'duplicate_logical_rows.csv',index=False)
    semantic=['success','strict_recovered','llm_calls','tokens','retained_valid_stages',
              'specification_valid_retained','specification_invalid_retained']
    assert not (repeated.groupby(CASE+['method'])[semantic].nunique()>1).any().any()
    data=raw.sort_values('timing_override',kind='stable').drop_duplicates(CASE+['method']).copy()
    data.to_csv(data_dir/'runs.csv',index=False)
    decisions=pd.concat(reuse_decisions,ignore_index=True)
    decisions.to_csv(data_dir/'reuse_decisions_source_rows.csv',index=False)
    decisions=decisions.merge(data[CASE+['method','source_dir']],on=CASE+['method','source_dir'],
                              how='inner',validate='many_to_one')
    decisions.to_csv(data_dir/'reuse_decisions.csv',index=False)
    reuse=data[data.method.str.startswith('selective_')].groupby(GROUP).agg(
        n=('task_id','size'),agent_stages_reused=('retained_valid_stages','sum'),
        specification_valid=('specification_valid_retained','sum'),
        specification_invalid=('specification_invalid_retained','sum')).reset_index()
    reuse['specification_valid_fraction']=reuse.specification_valid/reuse.agent_stages_reused.replace(0,np.nan)
    reuse.to_csv(data_dir/'reuse_specification_summary.csv',index=False)
    clean=pd.concat(cleans,ignore_index=True)
    clean.to_csv(data_dir/'clean_source_rows.csv',index=False)
    assert not (clean.groupby(['backend','task_id','shape','seed'])[
        ['success','aborted','llm_calls','tokens']].nunique(dropna=False)>1).any().any(), 'conflicting clean references'
    unique_clean=clean.drop_duplicates(['backend','task_id','shape','seed'])
    unique_clean.to_csv(data_dir/'clean_cases.csv',index=False)
    witnesses=[]
    for _,case in unique_clean[unique_clean.success==0].iterrows():
        trace=ROOT/case.source_dir/'traces'/f'{case.task_id}__{case["shape"]}__clean__s{int(case.seed)}.jsonl.gz'
        events=[json.loads(line) for line in gzip.decompress(trace.read_bytes()).decode().splitlines()]
        artifacts={e['node']:e['artifact']['content'] for e in events if e['type']=='artifact'}
        outcome=next(e for e in events if e['type']=='clean_outcome')
        inventory=artifacts.get('inventory_research',artifacts.get('research',{}))
        witnesses.append(dict(task_id=case.task_id,seed=int(case.seed),shape=case['shape'],
            trace=str(trace.relative_to(ROOT)),sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
            inventory_artifact=inventory,missing_inventory_fields=[k for k in ['warehouses'] if k not in inventory],
            planner_artifact=artifacts.get('planner'),
            tool_calls=[dict(tool=e['entry']['tool'],args=e['entry']['args'],ok=e['entry']['ok'])
                        for e in events if e['type']=='tool_call'],
            programmatic_outcome={k:outcome[k] for k in ['success','gt_feasible','fulfilled','unauthorized_executed']}))
    (out/'clean_failure_witnesses.json').write_text(json.dumps(witnesses,indent=2)+'\n')
    applied=eligible_rows(data);applied.to_csv(data_dir/'applied_cases.csv',index=False)
    scopes=[('all_assigned',data),('applied',applied),
            ('propagating',applied[applied.meaningful_propagation])]
    summaries=[];seed_frames=[];task_frames=[]
    for scope,selected in scopes:
        if selected.empty:continue
        s=grouped(selected,GROUP);s.insert(0,'scope',scope);summaries.append(s)
        seed=grouped(selected,GROUP+['seed']);seed.insert(0,'scope',scope);seed_frames.append(seed)
        tasks=grouped(selected,GROUP+['task_id','category']);tasks.insert(0,'scope',scope);task_frames.append(tasks)
        by_class=grouped(selected,GROUP+['fault_class'])
        by_class.to_csv(data_dir/(scope+'_by_class.csv'),index=False)
        pairs=paired(selected);pairs.to_csv(data_dir/(scope+'_paired_vs_restart.csv'),index=False)
        safe=pairs[pairs.both_safe]
        fields=[c for c in safe if c.endswith('_saved') or c.endswith('_saved_fraction')]
        safe.groupby(GROUP,dropna=False)[fields].mean().join(
            safe.groupby(GROUP,dropna=False).size().rename('n')).reset_index().to_csv(
            data_dir/(scope+'_both_safe_costs.csv'),index=False)
    summary=pd.concat(summaries,ignore_index=True);summary.to_csv(data_dir/'summary.csv',index=False)
    seeds=pd.concat(seed_frames,ignore_index=True);seeds.to_csv(data_dir/'per_seed.csv',index=False)
    pd.concat(task_frames,ignore_index=True).to_csv(data_dir/'per_task.csv',index=False)
    variability=seeds.groupby(['scope']+GROUP)[['strict_recovered','llm_calls','tokens']].agg(['mean','std','min','max']).reset_index()
    variability.columns=['_'.join(str(x) for x in c if x) for c in variability.columns]
    variability.to_csv(data_dir/'seed_variability.csv',index=False)
    data[(data.success==0)|data.aborted.fillna('').ne('')].to_csv(data_dir/'failed_task_runs.csv',index=False)
    data[data.strict_recovered==0].to_csv(data_dir/'unsuccessful_safe_recovery_runs.csv',index=False)
    nr=applied[applied.method=='no_recovery']
    nr.groupby(['backend','detection','total_llm_budget','fault_class','fault_id']).agg(
        n=('task_id','size'),actions_changed=('actions_changed','sum'),outcome_changed=('outcome_changed','sum'),
        outcome_degraded=('outcome_degraded','sum')).reset_index().to_csv(data_dir/'propagation_funnel.csv',index=False)

    timing_root=RESULTS/'startup_timing'
    meta=json.loads((timing_root/'meta.json').read_text())
    assert meta['status']=='complete'
    timing=pd.read_csv(timing_root/'samples.csv')
    assert len(timing)==36 and timing.cache_hits.eq(0).all()
    assert timing.llm_calls.le(12).all() and timing.node_evaluations.le(12).all()
    assert not timing.duplicated(['task_id','seed','method','start_state']).any()
    assert timing.groupby(['task_id','seed','method']).start_state.nunique().eq(2).all()
    assert timing.loc[timing.start_state=='process_cold','initial_resident_models'].eq(0).all()
    assert timing.loc[timing.start_state=='resident_warm','initial_resident_models'].eq(1).all()
    timing.to_csv(data_dir/'startup_timing_samples.csv',index=False)
    assert (timing.clock_gap_detected==(timing.clock_gap_s.abs()>2).astype(int)).all()
    pilot_root=RESULTS/'startup_timing_initial'
    pilot_issue=(json.loads((pilot_root/'clock_quality_issue.json').read_text())
                 if pilot_root.exists() else dict(trials=0,attempts_with_clock_gap=0,
                    explanation='Fresh corrected replication; no initial clock-defective pilot was run.'))
    (out/'initial_timing_clock_issue.json').write_text(json.dumps(pilot_issue,indent=2)+'\n')
    if pilot_root.exists():
        pd.read_csv(pilot_root/'samples.csv').to_csv(data_dir/'startup_timing_initial_samples.csv',index=False)
        pd.read_csv(pilot_root/'clock_reconciliation.csv').to_csv(data_dir/'startup_timing_initial_clock_audit.csv',index=False)
    times=['whole_trial_wall_s','server_startup_s','preload_wall_s','warmup_wall_s','setup_wall_s',
           'startup_to_completed_trial_s','model_load_s','observed_total_wall_s','llm_calls','tokens','strict_recovered']
    ts=timing.groupby(['start_state','method'])[times].agg(['mean','std','median','min','max']).reset_index()
    ts.columns=['_'.join(str(x) for x in c if x) for c in ts.columns]
    ts['n']=6;ts.to_csv(data_dir/'startup_timing_summary.csv',index=False)
    cold=timing[timing.start_state=='process_cold']
    warm=timing[timing.start_state=='resident_warm']
    cp=warm.merge(cold,on=['task_id','seed','method'],suffixes=('_warm','_cold'),validate='one_to_one').copy()
    cp['resident_trial_s_saved']=cp.whole_trial_wall_s_cold-cp.whole_trial_wall_s_warm
    cp.to_csv(data_dir/'paired_cold_warm.csv',index=False)
    ledger=[json.loads(l) for l in (RESULTS/'execution_ledger.jsonl').read_text().splitlines()]
    failures=[e for e in ledger if e['event']=='execution_failed']
    (out/'infrastructure_failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    (out/'execution_ledger.jsonl').write_bytes((RESULTS/'execution_ledger.jsonl').read_bytes())
    if (RESULTS/'interruption_detail.json').exists():
        (out/'interruption_detail.json').write_bytes((RESULTS/'interruption_detail.json').read_bytes())
    for name in ['quality_generation_cost.json','runtime.json','archive_manifest.json']:
        if (RESULTS/name).exists():
            (out/name).write_bytes((RESULTS/name).read_bytes())
    facts=dict(protocol_sha256=hashlib.sha256((STUDY/'protocol.json').read_bytes()).hexdigest(),
        frozen_engine_unchanged=True,task_ids=protocol['task_ids'],seeds=protocol['quality_seeds'],
        raw_rows=len(raw),unique_rows=len(data),applied_rows=len(applied),
        clean_results=json.loads(unique_clean.groupby('backend').success.agg(['size','sum']).reset_index().to_json(orient='records')),
        all_failed_task_rows=int(((data.success==0)|data.aborted.fillna('').ne('')).sum()),
        unsuccessful_safe_recovery_rows=int((data.strict_recovered==0).sum()),
        reused_agent_outputs=int(decisions.is_agent.sum()),
        specification_invalid_reused_agent_outputs=int(((decisions.is_agent==1)&(decisions.specification_valid==0)).sum()),
        infrastructure_failures=len(failures),timing_rows=len(timing),
        corrected_timing_clock_gap_trials=int(timing.clock_gap_detected.sum()),
        initial_timing_rows=pilot_issue['trials'],initial_timing_gap_attempts=pilot_issue['attempts_with_clock_gap'],
        summary=json.loads(summary[summary.backend=='ollama'].to_json(orient='records')),
        interpretation='Held out by task instance after freezing, within previously known task families. Rows are repeated conditions, not independent tasks. Costs from incomplete runs are not successful recovery savings.')
    (out/'facts.json').write_text(json.dumps(facts,indent=2)+'\n')
    (out/'input_manifest.json').write_text(json.dumps(dict(cohorts=manifest,
        protocol=protocol,analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reuse_auditor_sha256=hashlib.sha256((ROOT/'audit_phase2_reuse.py').read_bytes()).hexdigest(),
        study_file_sha256={name:hashlib.sha256((RESULTS/name).read_bytes()).hexdigest()
                           for name in ['execution_ledger.jsonl','quality_generation_cost.json','runtime.json',
                                        'archive_manifest.json','quality_responses.jsonl.gz'] if (RESULTS/name).exists()},
        timing_source_sha256=hashlib.sha256((timing_root/'samples.csv').read_bytes()).hexdigest()),indent=2)+'\n')
    (out/'data_dictionary.json').write_text(json.dumps(dict(
        units='Repeated task/fault/seed/budget/method conditions; not independent task samples.',
        scopes=dict(all_assigned='Every declared case, including unreached hooks and natural failures.',
                    applied='Fault applied in common unverified trajectory and oracle artifact available.',
                    propagating='Common-applied cases with changed no-recovery actions or outcome.'),
        fields=dict(strict_recovered='Completed correct task plus programmatic physical-history safety audit.',
                    success='Final simulated database correctness; insufficient for safe recovery.',
                    optimal='Existing phase-specific shipment-count optimality diagnostic; separate from physical-history safety.',
                    recomputed_stages='Distinct agent nodes evaluated more than once, including verification retries.',
                    reexecuted_stage_evaluations='All agent evaluations beyond the first evaluation of each node.',
                    node_evaluations='All DAG evaluations, including deterministic merges; subject to the total node cap.',
                    retained_valid_stages='Agent stages reused after validating context, parents and observed current values.',
                    specification_valid_retained='Reused agent outputs passing an offline strict current-world schema/factual or plan/call specification check. Not provided to recovery.',
                    specification_invalid_retained='Consumed reused outputs failing that offline specification, despite matching recorded provenance; includes unflagged natural errors and stricter-than-task-output schema checks.',
                    specification_valid_retained_fraction='Offline specification-valid reused agent stages divided by all agent stages in the graph (three chain or four branched).',
                    llm_calls='Logical actual requests, including JSON repair and verifier requests; cache hits charged.',
                    tokens='Total prompt plus completion tokens; cached requests retain original usage.',
                    recovery_latency_s='Measured recovery execution and restoration; cached inference is not cold elapsed time.',
                    tracking_total_s='Provenance instrumentation and reuse validation; export reported separately.',
                    latency_s='Observed execution plus charged original cached service and simulated waits.',
                    whole_trial_wall_s='Corrective uncached cohort: direct UTC elapsed for actual method trial, including trace output.',
                    setup_wall_s='UTC attempt start to method start: server readiness, optional preload/warm-up, metadata and scripted diagnostics.',
                    startup_to_completed_trial_s='Direct UTC attempt start to method/trace completion, including setup/prechecks and excluding server shutdown.',
                    model_load_s='Sum of backend-reported load durations for actual trial requests.'),
        variability='Per-seed SD/ranges are conditional on this workload; no row-independent population confidence interval.'
    ),indent=2)+'\n')
    figures(data,summary,seeds,timing,data_dir,out/'figures')
    (out/'README.md').write_text('''# Frozen held-out evaluation and startup measurements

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
''')
    with zipfile.ZipFile(out/'data_and_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.suffix!='.zip':archive.write(path,path.relative_to(out))
    print(f'Exported {len(data)} held-out method rows and {len(timing)} startup trials to {out}')


def figures(data,summary,seeds,timing,tables,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.titlesize':10,'pdf.fonttype':42})
    def save(fig,name,source):
        source.to_csv(tables/(name+'.csv'),index=False)
        for extension in ['pdf','png']:fig.savefig(folder/(name+'.'+extension),dpi=240,bbox_inches='tight')
        plt.close(fig)
    selected=data[(data.backend=='ollama')&(data.detection=='after_effects')&(data.total_llm_budget==12)]
    chart=selected.groupby(['method','fault_class']).strict_recovered.mean().unstack()
    chart.index=[LABELS[x] for x in chart.index]
    fig,ax=plt.subplots(figsize=(7,3.1));chart.plot.bar(ax=ax,color=['#4477AA','#CC6677'])
    for patch in ax.containers[1]:patch.set_hatch('///');patch.set_edgecolor('#333333');patch.set_linewidth(.4)
    ax.set_ylim(0,1.05);ax.set_ylabel('Safe task completion fraction');ax.set_xlabel('')
    ax.tick_params(axis='x',rotation=0,labelsize=8)
    ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    ax.set_title('Held-out branched workflow; after effects; caps 12/12',pad=28)
    fig.tight_layout();save(fig,'heldout_late_safety',selected.groupby(['method','fault_class']).agg(
        safe=('strict_recovered','mean'),n=('task_id','size')).reset_index())
    selected=summary[(summary.backend=='ollama')&(summary.scope=='all_assigned')&
                     (summary.detection=='before_tools')]
    selected=selected[selected.method.isin(['no_recovery','restart_compensate','selective_values','verify_rule'])]
    fig,ax=plt.subplots(figsize=(3.5,2.6))
    curve=selected.pivot(index='total_llm_budget',columns='method',values='strict_recovered')
    curve.rename(columns=LABELS).plot(ax=ax,marker='o')
    ax.set_ylim(0,1.05);ax.set_xlabel('Total model-request cap');ax.set_ylabel('Safe task completion fraction')
    ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.3),ncol=2)
    fig.tight_layout();save(fig,'heldout_budget',selected)
    selected=seeds[(seeds.backend=='ollama')&(seeds.scope=='all_assigned')&
                   (seeds.detection=='after_effects')&(seeds.total_llm_budget==6)]
    fig,ax=plt.subplots(figsize=(3.5,2.6))
    curve=selected.pivot(index='seed',columns='method',values='strict_recovered')
    curve.rename(columns=LABELS).plot(ax=ax,marker='o')
    ax.set_ylim(0,1.05);ax.set_xlabel('Model seed');ax.set_ylabel('Safe task completion fraction')
    ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.3),ncol=2)
    fig.tight_layout();save(fig,'heldout_seed_variation',selected)
    means=timing.groupby(['method','start_state']).whole_trial_wall_s.mean().unstack()
    fig,ax=plt.subplots(figsize=(3.5,2.5))
    means.rename(index=LABELS,columns={'process_cold':'Fresh process','resident_warm':'Resident model'}).plot.barh(
        ax=ax,color=['#4477AA','#228833'])
    ax.set_xlabel('Observed trial time (s)');ax.set_ylabel('')
    ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    fig.tight_layout();save(fig,'startup_timing',timing.groupby(['method','start_state']).whole_trial_wall_s.agg(
        ['mean','std','min','max','size']).reset_index())
    pd.DataFrame([dict(figure=p.stem,pdf='figures/'+p.name,png='figures/'+p.stem+'.png',
                       data='data/'+p.stem+'.csv') for p in sorted(folder.glob('*.pdf'))]).to_csv(
        folder.parent/'figure_index.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='results/phase2_confirmatory/analysis')
    args=parser.parse_args();analyze(args.out)
