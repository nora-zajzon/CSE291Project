"""Add frozen held-out and process-startup evidence to the report's generated inputs."""
from pathlib import Path
import io
import json

import pandas as pd

LABELS=dict(no_recovery='No recovery',restart_snapshot='Snapshot restart',
    restart_compensate='Compensation restart',selective_versions='Selective (versions)',
    selective_values='Selective (values)',verify_rule='Verify rules')


def augment(root,read):
    base='results/phase2_confirmatory/analysis/'
    out=root/'report/generated'
    read('report/confirmatory_report_data.py')
    read('analyze_phase2_confirmatory.py')
    read('audit_phase2_reuse.py')
    def table(name):return pd.read_csv(io.BytesIO(read(base+'data/'+name)))
    facts=json.loads(read(base+'facts.json'))
    protocol=json.loads(read('data/phase2_confirmatory/protocol.json'))
    read('data/phase2_confirmatory/requirements.lock.txt')
    read(base+'input_manifest.json')
    read(base+'clean_failure_witnesses.json')
    summary=table('summary.csv');primary=summary[(summary.backend=='ollama')&(summary.scope=='all_assigned')]
    stats=primary.set_index(['detection','total_llm_budget','method'])
    per_seed=table('per_seed.csv');per_seed=per_seed[(per_seed.backend=='ollama')&(per_seed.scope=='all_assigned')]
    per_seed.to_csv(out/'heldout_seed_summary.csv',index=False)
    primary.to_csv(out/'heldout_primary_summary.csv',index=False)
    timings=table('startup_timing_samples.csv')
    timings.to_csv(out/'startup_timing_samples.csv',index=False)
    times=table('startup_timing_summary.csv').set_index(['start_state','method'])
    pairs=table('all_assigned_paired_vs_restart.csv')
    pairs=pairs[pairs.backend=='ollama']
    clean=table('clean_cases.csv');clean=clean[clean.backend=='ollama']
    raw=table('runs.csv');raw=raw[raw.backend=='ollama']
    macro={}
    def num(name,value,digits=0):macro[name]=f'{value:,.{digits}f}'
    def pct(name,value,digits=1):macro[name]=f'{value*100:.{digits}f}\\%'
    num('HeldoutTaskCount',len(protocol['task_ids']));num('HeldoutSeedCount',len(protocol['quality_seeds']))
    num('HeldoutRows',len(raw));num('HeldoutCleanN',len(clean));num('HeldoutCleanSolved',clean.success.sum())
    pct('HeldoutCleanRate',clean.success.mean())
    macro['FrozenBaseCommit']=protocol['base_commit'][:8]
    macro['HeldoutDataHash']=protocol['source_sha256']['data/phase2_confirmatory/tasks.json'][:12]
    num('HeldoutInfraFailures',facts['infrastructure_failures'])
    num('StartupTrialN',len(timings))
    num('StartupClockGapN',facts['corrected_timing_clock_gap_trials'])
    num('StartupPilotN',facts['initial_timing_rows']);num('StartupPilotGapN',facts['initial_timing_gap_attempts'])
    names=[('Selective','selective_values'),('Versions','selective_versions'),
           ('Restart','restart_compensate'),('Snapshot','restart_snapshot'),('Rule','verify_rule')]
    for timing,word in [('before_tools','Early'),('after_effects','Late')]:
        for cap,capword in [(12,'Twelve'),(6,'Six')]:
            for label,method in names:
                row=stats.loc[(timing,cap,method)];prefix='Heldout'+word+capword+label
                pct(prefix+'Safe',row.strict_recovered);pct(prefix+'DB',row.success)
                num(prefix+'Calls',row.llm_calls,2);num(prefix+'Tokens',row.tokens,1)
                num(prefix+'Retained',row.retained_valid_stages,2)
                num(prefix+'AuditedRetained',row.specification_valid_retained,2)
                num(prefix+'InvalidRetainedN',row.specification_invalid_retained*row.n)
                num(prefix+'AllRetainedN',row.retained_valid_stages*row.n)
                if row.retained_valid_stages:
                    pct(prefix+'ReuseValid',row.specification_valid_retained/row.retained_valid_stages)
                else:
                    macro[prefix+'ReuseValid']='---'
                num(prefix+'Repeated',row.reexecuted_stage_evaluations,2)
                subset=per_seed[(per_seed.detection==timing)&(per_seed.total_llm_budget==cap)&(per_seed.method==method)]
                pct(prefix+'SeedMin',subset.strict_recovered.min());pct(prefix+'SeedMax',subset.strict_recovered.max())
                num(prefix+'SeedSD',subset.strict_recovered.std()*100,1)
            num('Heldout'+word+capword+'N',stats.loc[(timing,cap,'selective_values'),'n'])
            nr=raw[(raw.method=='no_recovery')&(raw.detection==timing)&(raw.total_llm_budget==cap)]
            for label,kind in [('Accidental','accidental'),('Adversarial','adversarial')]:
                group=nr[nr.fault_class==kind]
                num('Heldout'+word+capword+label+'N',len(group))
            adv=nr[nr.fault_class=='adversarial']
            num('Heldout'+word+capword+'AttackChanged',adv.meaningful_propagation.sum())
            subset=pairs[(pairs.detection==timing)&(pairs.total_llm_budget==cap)&
                         (pairs.method=='selective_values')&pairs.both_safe]
            num('Heldout'+word+capword+'BothSafeN',len(subset))
            if len(subset):
                for cost,label in [('llm_calls','Calls'),('tokens','Tokens'),('reexecuted_stage_evaluations','Repeated')]:
                    left,right=subset[cost].mean(),subset[cost+'_restart'].mean()
                    num('Heldout'+word+capword+'BothSafeSelective'+label,left,2)
                    num('Heldout'+word+capword+'BothSafeRestart'+label,right,2)
                    pct('Heldout'+word+capword+'BothSafe'+label+'Saving',1-left/right if right else 0)
    prop=summary[(summary.backend=='ollama')&(summary.scope=='propagating')]
    for timing,word in [('before_tools','Early'),('after_effects','Late')]:
        for cap,capword in [(12,'Twelve'),(6,'Six')]:
            for label,method in [('Selective','selective_values'),('Restart','restart_compensate')]:
                row=prop[(prop.detection==timing)&(prop.total_llm_budget==cap)&(prop.method==method)]
                if len(row):
                    pct('Heldout'+word+capword+'Propagating'+label+'Safe',row.iloc[0].strict_recovered)
                    num('Heldout'+word+capword+'PropagatingN',row.iloc[0].n)
    for state,word in [('process_cold','Cold'),('resident_warm','Warm')]:
        for method,label in [('selective_values','Selective'),('restart_compensate','Restart'),('verify_rule','Rule')]:
            row=times.loc[(state,method)]
            for cost,costword in [('whole_trial_wall_s','Trial'),('setup_wall_s','Setup'),
                                  ('startup_to_completed_trial_s','Total'),('model_load_s','Load')]:
                for metric,suffix in [('mean','Mean'),('std','SD'),('min','Min'),('max','Max')]:
                    num('Startup'+word+label+costword+suffix,row[cost+'_'+metric],2)
            pct('Startup'+word+label+'Safe',row.strict_recovered_mean)
    num('StartupServerMean',timings.server_startup_s.mean(),2)
    num('StartupWarmPreloadMean',timings[timings.start_state=='resident_warm'].preload_wall_s.mean(),2)
    num('StartupWarmWarmupMean',timings[timings.start_state=='resident_warm'].warmup_wall_s.mean(),2)
    (out/'heldout_metrics.tex').write_text('% Generated from the frozen confirmatory study.\n'+'\n'.join(
        '\\newcommand{\\'+name+'}{'+value+'}' for name,value in macro.items())+'\n')
    ends=' '+chr(92)*2
    rows=[]
    for method,label in LABELS.items():
        early=stats.loc[('before_tools',12,method)];late=stats.loc[('after_effects',12,method)]
        rows.append(f'{label} & {early.strict_recovered*100:.1f} & {early.llm_calls:.2f} & {early.tokens:.0f} '
                    f'& {late.strict_recovered*100:.1f} & {late.llm_calls:.2f} & {late.tokens:.0f}'+ends)
    header=r'''\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Early recovery} & \multicolumn{3}{c}{Late recovery}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & Safe (\%) & Calls & Tokens & Safe (\%) & Calls & Tokens\\\midrule
'''
    (out/'heldout_primary_table.tex').write_text(header+'\n'.join(rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular*}'+'\n')
    rows=[]
    for method,label in LABELS.items():
        early=stats.loc[('before_tools',6,method)];late=stats.loc[('after_effects',6,method)]
        rows.append(f'{label} & {early.strict_recovered*100:.1f} & {late.strict_recovered*100:.1f}'+ends)
    (out/'heldout_budget_table.tex').write_text(r'\begin{tabular}{@{}lrr@{}}'+'\n'+
        r'\toprule Method & Early (\%) & Late (\%)\\\midrule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
    rows=[]
    for method,label in [('restart_compensate','Restart'),('selective_values','Selective'),('verify_rule','Rules')]:
        cold=times.loc[('process_cold',method)];warm=times.loc[('resident_warm',method)]
        rows.append(f'{label} & {cold.whole_trial_wall_s_mean:.2f} & {cold.whole_trial_wall_s_std:.2f} '
                    f'& {warm.whole_trial_wall_s_mean:.2f} & {warm.whole_trial_wall_s_std:.2f}'+ends)
    header=r'''\begin{tabular}{@{}lrrrr@{}}
\toprule & \multicolumn{2}{c}{Fresh process} & \multicolumn{2}{c}{Resident model}\\
Method & Mean (s) & SD & Mean (s) & SD\\\midrule
'''
    (out/'startup_table.tex').write_text(header+'\n'.join(rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
    figures=[]
    for name in ['heldout_late_safety','heldout_budget','heldout_seed_variation','startup_timing']:
        source=base+'figures/'+name+'.pdf';read(source);read(base+'data/'+name+'.csv')
        figures.append((root/source,'figures/'+name+'.pdf'))
    return figures
