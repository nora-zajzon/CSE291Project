"""Run paired selective-recovery experiments without modifying Phase 1 results."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from masrec.agents import make_agents
from masrec.faults import build_schedule
from masrec.llm import OllamaClient, OpenAICompatClient
from masrec.phase2 import BudgetLLM
from masrec.phase2_experiment import METHODS, run_clean, run_pair
from masrec.tasks import load_tasks


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['scripted', 'ollama', 'openai'], default='scripted')
    p.add_argument('--model', default='qwen2.5:7b-instruct')
    p.add_argument('--base-url', default='http://localhost:8000/v1')
    p.add_argument('--tasks', default='data/tasks.json')
    p.add_argument('--task-ids', default='')
    p.add_argument('--tasks-limit', type=int, default=0)
    p.add_argument('--detection', choices=['before_tools', 'after_effects'], default='after_effects')
    p.add_argument('--shapes', default='chain,branched')
    p.add_argument('--faults', default='')
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--seeds', default='0')
    p.add_argument('--temperature', type=float, default=0)
    p.add_argument('--max-stages', type=int, default=24)
    p.add_argument('--max-llm-calls', type=int, default=24)
    p.add_argument('--timeout-budget', type=float, default=30)
    p.add_argument('--plain-traces', action='store_true', help='write plain JSONL instead of gzip traces')
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--out', default='results/phase2_scripted')
    a = p.parse_args(argv)
    methods, shapes = a.methods.split(','), a.shapes.split(',')
    supported = set(METHODS + ['verify_llm'])
    if not set(methods) <= supported or not set(shapes) <= {'chain', 'branched'}:
        p.error('unknown method or workflow shape')
    if a.backend == 'scripted' and 'verify_llm' in methods:
        p.error('verify_llm requires an inference backend')
    if a.max_stages < 1 or a.max_llm_calls < 1:
        p.error('budgets must be positive')
    out = Path(a.out)
    if (out / 'runs.csv').exists():
        p.error('output already contains runs.csv; choose a fresh directory to preserve experiments')
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(a.tasks)
    if a.task_ids:
        tasks = [t for t in tasks if t['task_id'] in a.task_ids.split(',')]
    if a.tasks_limit:
        tasks = tasks[:a.tasks_limit]
    if not tasks:
        p.error('no tasks selected')
    rows, schedule, clean_rows = [], [], []
    for seed in map(int, a.seeds.split(',')):
        llm = None
        if a.backend != 'scripted':
            kw = dict(model=a.model, seed=seed, temperature=a.temperature,
                      cache_path=None if a.no_cache else str(out / 'model_cache.jsonl'))
            llm = (OllamaClient(**kw) if a.backend == 'ollama' else
                   OpenAICompatClient(base_url=a.base_url, api_key=os.getenv('OPENAI_API_KEY', 'none'), **kw))
        def factory():
            client = BudgetLLM(llm, a.max_llm_calls) if llm else None
            return make_agents(a.backend, client), client
        for shape in shapes:
            for task in tasks:
                clean = run_clean(task, factory, shape, a.max_stages, a.timeout_budget, out / 'traces', seed=seed, compress_traces=not a.plain_traces)
                clean_rows.append(dict(task_id=task['task_id'], shape=shape, seed=seed, backend=a.backend,
                                       **{k: v for k, v in clean.items() if k not in ('irrev', 'actions')}))
                for spec in build_schedule(task):
                    if a.faults and not any(f in spec.fault_id for f in a.faults.split(',')):
                        continue
                    schedule.append(dict(task_id=task['task_id'], shape=shape, seed=seed, **spec.to_dict()))
                    rows.extend(run_pair(task, spec, factory, shape=shape, methods=methods,
                                         trace_dir=out / 'traces', max_stages=a.max_stages,
                                         timeout_s=a.timeout_budget, clean=clean, seed=seed,
                                         backend=a.backend, detection=a.detection, compress_traces=not a.plain_traces))
                print(f"seed={seed} shape={shape} {task['task_id']}: {len(rows)} rows", flush=True)
                if rows:
                    with (out / 'runs.csv').open('w', newline='') as f:
                        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
                        writer.writeheader()
                        writer.writerows(rows)
    if not rows:
        p.error('no fault schedules selected')
    with (out / 'clean.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(clean_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(clean_rows)
    (out / 'fault_schedule.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in schedule))
    (out / 'meta.json').write_text(json.dumps(dict(vars(a), n_runs=len(rows),
        oracle='faulty artifact identity; no clean answer supplied to recovery',
        budget_scope='same stage and model-call limits per attempt; totals charge initial + recovery',
        state_scope='simulated database + immutable artifact/prompt memory; real file adapter tested separately'), indent=2) + '\n')


if __name__ == '__main__':
    main()
