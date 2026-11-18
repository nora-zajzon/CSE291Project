"""Reproduce the predeclared Phase 2 evaluation cohorts; completed cases resume safely."""
import argparse
import json
from pathlib import Path

from run_phase2 import main as run

TASKS = 'T04,T08,T10,T12'
FAULTS = ('incorrect_inflate,incorrect_irrelevant,plan_qty_error,exec_wrong_warehouse,'
          'stale_plan_relevant,timeout_executor,inject_upsell_note,compromised_planner@planner')


def jobs(group):
    if group == 'llm':
        common = ['--backend','ollama','--task-ids',TASKS,'--shapes','branched','--faults',FAULTS,
                  '--seeds','0,1','--temperature','0.3','--total-stage-budget','12',
                  '--cache-path','cache/phase2_v2_qwen7b.jsonl','--shuffle-methods','--resume']
        for cap in (12, 6):
            for name, timing in [('late','after_effects'),('early','before_tools')]:
                yield f'llm_{name}_c{cap}', common + ['--detection',timing,'--total-llm-budget',str(cap),
                                                      '--out',f'results/phase2_v2_llm_{name}_c{cap}']
        yield 'timing_validation', ['--backend','ollama','--task-ids','T08,T12','--shapes','branched',
            '--faults','plan_qty_error','--seeds','2','--temperature','0.3','--detection','before_tools',
            '--total-stage-budget','12','--total-llm-budget','12','--no-cache','--shuffle-methods',
            '--methods','no_recovery,restart_snapshot,restart_compensate,selective_versions,selective_values,verify_rule,verify_llm',
            '--out','results/phase2_v2_llm_uncached','--resume']
    else:
        for cap in (12,8):
            for name,timing in [('late','after_effects'),('early','before_tools')]:
                yield f'scripted_{name}_n{cap}', ['--backend','scripted','--detection',timing,
                    '--total-stage-budget',str(cap),'--total-llm-budget','12',
                    '--out',f'results/phase2_v2_scripted_final_{name}_n{cap}','--resume']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',choices=['llm','scripted'],required=True)
    p.add_argument('--suffix', default='', help='use labeled output directories, response cache and study plan for a fresh replication')
    p.add_argument('--only',help='optional exact job name for continuing one cohort')
    args=p.parse_args()
    plan=list(jobs(args.group))
    if args.suffix:
        for _, argv in plan:
            index=argv.index('--out')+1
            argv[index]+='_'+args.suffix
            if '--cache-path' in argv:
                index=argv.index('--cache-path')+1
                cache=Path(argv[index])
                argv[index]=str(cache.with_name(cache.stem+'_'+args.suffix+cache.suffix))
    label='_'+args.suffix if args.suffix else ''
    Path('data',f'phase2_v2_{args.group}_study{label}.json').write_text(json.dumps(dict(
        selection='Task types selected before final Phase 2 outcomes; T08 had prior Phase 1 upsell propagation evidence.',
        units='Tasks and seeds are repeated across methods and budgets, not independent condition rows.',
        scope='LLM primary cohort is four tasks/two seeds/one model; uncached validation is two tasks/one additional seed.',
        jobs=[dict(name=name,argv=argv) for name,argv in plan]),indent=2)+'\n')
    for name,argv in plan:
        if args.only and name!=args.only:
            continue
        print(f'Starting {name}',flush=True)
        run(argv)
        print(f'Completed {name}',flush=True)
