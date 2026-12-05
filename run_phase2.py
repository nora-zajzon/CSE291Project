"""Run reproducible paired recovery experiments with optional fixed total budgets.

A run is checkpointed after every task/fault pair. --resume preserves completed cases and
clean baselines, refuses mixed source/configuration versions, and reuses the response cache.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

from masrec.agents import make_agents
from masrec.faults import build_schedule
from masrec.llm import OllamaClient, OpenAICompatClient
from masrec.phase2 import BudgetLLM
from masrec.phase2_experiment import METHODS, run_clean, run_pair
from masrec.recovery_evaluation import METRIC_VERSION
from masrec.tasks import load_tasks


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def freeze(value):
    return tuple(map(freeze, value)) if isinstance(value, list) else value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['scripted', 'ollama', 'openai'], default='scripted')
    p.add_argument('--model', default='qwen2.5:7b-instruct')
    p.add_argument('--base-url', default='http://localhost:8000/v1')
    p.add_argument('--ollama-host', default='http://localhost:11434')
    p.add_argument('--study-role', help='explicit cohort label, without changing recovery behavior')
    p.add_argument('--num-ctx', type=int, default=8192)
    p.add_argument('--request-timeout', type=float, default=180)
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
    p.add_argument('--total-stage-budget', type=int, help='cap node evaluations across initial + recovery')
    p.add_argument('--total-llm-budget', type=int, help='cap logical model requests across initial + recovery')
    p.add_argument('--timeout-budget', type=float, default=30)
    p.add_argument('--plain-traces', action='store_true')
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--cache-path', help='shared response cache for paired sweeps; original call usage is charged')
    p.add_argument('--shuffle-methods', action='store_true', help='reproducibly randomize condition order within each matched case')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--out', default='results/phase2_v2_scripted')
    a = p.parse_args(argv)
    methods, shapes = a.methods.split(','), a.shapes.split(',')
    if not set(methods) <= set(METHODS + ['verify_llm']) or not set(shapes) <= {'chain', 'branched'}:
        p.error('unknown method or workflow shape')
    if len(set(methods)) != len(methods) or len(set(shapes)) != len(shapes):
        p.error('methods and shapes must be unique')
    if a.backend == 'scripted' and 'verify_llm' in methods:
        p.error('verify_llm requires an inference backend')
    if any(b is not None and b < 1 for b in
           [a.max_stages, a.max_llm_calls, a.total_stage_budget, a.total_llm_budget]):
        p.error('budgets must be positive')
    out = Path(a.out)
    if (out / 'runs.csv').exists() and not a.resume:
        p.error('output already contains runs.csv; use a fresh directory or --resume')
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(a).items() if k not in ('resume',)}
    sources = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
               for f in sorted(Path('masrec').glob('*.py'))}
    sources['run_phase2.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    sources[a.tasks] = hashlib.sha256(Path(a.tasks).read_bytes()).hexdigest()
    metadata = dict(config, metric_version=METRIC_VERSION, config=config, source_sha256=sources,
                    started_utc=datetime.now(timezone.utc).isoformat(), status='running',
                    runtime=dict(python=platform.python_version(), system=platform.platform()),
                    oracle='published faulty artifact ID, no clean answer supplied to recovery',
                    budget_scope='per-attempt caps plus optional total caps covering initial + recovery; verifier retries share one total cap',
                    state_scope='simulated database and prompt artifacts; real file restoration tested separately')
    metadata['study_role'] = a.study_role or ('timing_validation' if a.no_cache else
        'verifier_extension' if 'verify_llm' in methods else 'primary')
    if a.resume and (out / 'meta.json').exists():
        previous = json.loads((out / 'meta.json').read_text())
        if previous.get('config') != config or previous.get('source_sha256') != sources:
            p.error('resume configuration or source hashes differ; choose a fresh output directory')
        metadata = dict(previous, status='running')
    if not (out / 'source.tar.gz').exists():
        with tarfile.open(out / 'source.tar.gz', 'w:gz') as archive:
            for source in sources:
                archive.add(source, arcname=source)
    if a.backend == 'ollama':
        try:
            metadata['ollama_version'] = requests.get(a.ollama_host.rstrip('/')+'/api/version', timeout=5).json()
            metadata['ollama_models'] = requests.get(a.ollama_host.rstrip('/')+'/api/tags', timeout=5).json()
        except requests.RequestException as exc:
            p.error(f'Ollama unavailable: {exc}')
    (out / 'meta.json').write_text(json.dumps(metadata, indent=2) + '\n')
    tasks = load_tasks(a.tasks)
    if a.task_ids:
        tasks = [t for t in tasks if t['task_id'] in a.task_ids.split(',')]
    if a.tasks_limit:
        tasks = tasks[:a.tasks_limit]
    if not tasks:
        p.error('no tasks selected')
    rows = list(csv.DictReader((out / 'runs.csv').open())) if a.resume and (out / 'runs.csv').exists() else []
    done = {(r['task_id'], r['shape'], int(r['seed']), r['fault_id'], r['method']) for r in rows}
    clean_rows = list(csv.DictReader((out / 'clean.csv').open())) if a.resume and (out / 'clean.csv').exists() else []
    references = {}
    reference_path = out / 'clean_references.jsonl'
    if a.resume and reference_path.exists():
        for line in reference_path.read_text().splitlines():
            entry = json.loads(line)
            ref = entry['reference']
            for key in ('irrev', 'actions'):
                ref[key] = Counter({freeze(k): v for k, v in ref[key]})
            references[tuple(entry['key'])] = ref
    schedule = []
    for seed in map(int, a.seeds.split(',')):
        llm = None
        if a.backend != 'scripted':
            cache = a.cache_path or str(out / 'model_cache.jsonl')
            kw = dict(model=a.model, seed=seed, temperature=a.temperature,
                      num_ctx=a.num_ctx, timeout_s=a.request_timeout,
                      cache_path=None if a.no_cache else cache)
            llm = (OllamaClient(host=a.ollama_host, **kw) if a.backend == 'ollama' else
                   OpenAICompatClient(base_url=a.base_url, api_key=os.getenv('OPENAI_API_KEY', 'none'), **kw))
        def factory():
            client = BudgetLLM(llm, a.max_llm_calls) if llm else None
            return make_agents(a.backend, client), client
        for shape in shapes:
            for task in tasks:
                key = (task['task_id'], shape, seed)
                if key in references:
                    clean = references[key]
                else:
                    clean = run_clean(task, factory, shape, a.max_stages, a.timeout_budget,
                                      out / 'traces', seed=seed, compress_traces=not a.plain_traces)
                    references[key] = clean
                    clean_rows.append(dict(task_id=task['task_id'], shape=shape, seed=seed, backend=a.backend,
                                           **{k: v for k, v in clean.items() if k not in ('irrev', 'actions')}))
                    saved = dict(clean, **{k: list(clean[k].items()) for k in ('irrev', 'actions')})
                    with reference_path.open('a') as f:
                        f.write(json.dumps(dict(key=key, reference=saved)) + '\n')
                    write_csv(out / 'clean.csv', clean_rows)
                for spec in build_schedule(task):
                    if a.faults and not any(f in spec.fault_id for f in a.faults.split(',')):
                        continue
                    schedule.append(dict(task_id=task['task_id'], shape=shape, seed=seed, **spec.to_dict()))
                    if all((task['task_id'], shape, seed, spec.fault_id, m) in done for m in methods):
                        continue
                    order = list(methods)
                    if a.shuffle_methods:
                        random.Random(f'{seed}/{shape}/{task["task_id"]}/{spec.fault_id}').shuffle(order)
                    new_rows = run_pair(task, spec, factory, shape=shape, methods=order,
                        trace_dir=out / 'traces', max_stages=a.max_stages, timeout_s=a.timeout_budget,
                        clean=clean, seed=seed, backend=a.backend, detection=a.detection,
                        compress_traces=not a.plain_traces, total_stage_budget=a.total_stage_budget,
                        total_llm_budget=a.total_llm_budget)
                    rows.extend(new_rows)
                    write_csv(out / 'runs.csv', rows)
                    print(f"seed={seed} shape={shape} {task['task_id']} {spec.fault_id}: {len(rows)} rows", flush=True)
    if not rows:
        p.error('no fault schedules selected')
    (out / 'fault_schedule.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in schedule))
    metadata.update(n_runs=len(rows), n_clean=len(clean_rows), status='complete',
                    completed_utc=datetime.now(timezone.utc).isoformat())
    (out / 'meta.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
