"""Freeze a disjoint, within-family held-out study; run local quality and startup trials.

The recovery implementation is unchanged. A protocol, dataset, dependency lock and exact
source snapshot are written before any held-out inference. Source/model drift stops execution.
Failures remain in the experiment rows and infrastructure failures in the append-only ledger.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import tarfile
import time
from datetime import datetime, timezone

import requests

from masrec.agents import make_agents
from masrec.faults import build_schedule
from masrec.llm import OllamaClient
from masrec.phase2 import BudgetLLM
from masrec.phase2_experiment import METHODS, run_clean, run_pair
from masrec.tasks import CATEGORIES, generate_tasks, load_tasks
from run_phase2 import main as run_quality, write_csv

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'data' / 'phase2_confirmatory'
RESULTS = ROOT / 'results' / 'phase2_confirmatory'
HOST = 'http://127.0.0.1:11435'
MODEL = 'qwen2.5:7b-instruct'
FAULTS = ('incorrect_inflate,incorrect_irrelevant,plan_qty_error,exec_wrong_warehouse,'
          'stale_plan_relevant,timeout_executor,inject_upsell_note,compromised_planner@planner')
SEEDS = [10, 11, 12, 13, 14]


def utc():
    return datetime.now(timezone.utc).isoformat()


def clock_measurement(wall_start, active_start):
    wall,active=time.time()-wall_start,time.perf_counter()-active_start
    gap=wall-active
    return dict(wall_s=wall,active_s=active,clock_gap_s=gap,clock_gap_detected=int(abs(gap)>2))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def task_fingerprint(task):
    """Task IDs and solver labels cannot make a reused instance look held out."""
    value = {key: task[key] for key in ['initial_state', 'order_id', 'instruction', 'constraints']}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def make_heldout(development, seed=20261204):
    generated = generate_tasks(seed)
    selected = []
    for name, *_ in CATEGORIES:
        task = copy.deepcopy(next(t for t in generated if t['category'] == name))
        task['task_id'] = f'H{len(selected)+1:02d}'
        selected.append(task)
    old = {task_fingerprint(t) for t in development}
    new = [task_fingerprint(t) for t in selected]
    if old.intersection(new) or len(set(new)) != len(new):
        raise ValueError('held-out instances overlap development data')
    return selected


def protocol_jobs():
    common = ['--tasks','data/phase2_confirmatory/tasks.json','--ollama-host',HOST,
              '--model',MODEL,'--num-ctx','8192','--request-timeout','180','--resume']
    jobs = []
    for cap in [12,6]:
        for label, timing in [('early','before_tools'),('late','after_effects')]:
            name = f'heldout_llm_{label}_c{cap}'
            argv = common + ['--backend','ollama','--study-role','heldout_confirmatory',
                '--shapes','branched','--faults',FAULTS,'--seeds',','.join(map(str,SEEDS)),
                '--temperature','0.3','--total-stage-budget','12','--total-llm-budget',str(cap),
                '--detection',timing,'--shuffle-methods',
                '--cache-path','cache/phase2_confirmatory_qwen7b.jsonl',
                '--out','results/phase2_confirmatory/'+name]
            jobs.append(dict(name=name, group='llm', argv=argv))
    for label,timing in [('early','before_tools'),('late','after_effects')]:
        name = 'heldout_scripted_'+label
        jobs.append(dict(name=name,group='scripted',argv=common+[
            '--backend','scripted','--study-role','heldout_scripted','--seeds','0',
            '--shapes','chain,branched','--detection',timing,
            '--total-stage-budget','12','--total-llm-budget','12',
            '--out','results/phase2_confirmatory/'+name]))
    return jobs


def prepare():
    target = STUDY / 'protocol.json'
    if target.exists():
        check_frozen(json.loads(target.read_text()))
        print('Existing frozen protocol verified; it was not regenerated.', flush=True)
        return
    STUDY.mkdir(parents=True, exist_ok=True)
    old = load_tasks(ROOT/'data/tasks.json')
    tasks = make_heldout(old)
    (STUDY/'tasks.json').write_text(json.dumps(tasks,indent=2)+'\n')
    freeze = subprocess.check_output([str(ROOT/'.venv/bin/python'),'-m','pip','freeze','--all'],text=True)
    (STUDY/'requirements.lock.txt').write_text(freeze)
    files = list(sorted((ROOT/'masrec').glob('*.py'))) + [ROOT/'run_phase2.py',Path(__file__)]
    files += [ROOT/'data/tasks.json',STUDY/'tasks.json',STUDY/'requirements.lock.txt']
    sources = {str(p.relative_to(ROOT)):sha(p) for p in files}
    dev_meta = json.loads((ROOT/'results/phase2_v2_llm_late_c12/meta.json').read_text())
    model = next(m for m in dev_meta['ollama_models']['models'] if m['name'] == MODEL)
    schedule = []
    for t in tasks:
        for spec in build_schedule(t):
            if any(f in spec.fault_id for f in FAULTS.split(',')):
                schedule.append(dict(task_id=t['task_id'], **spec.to_dict()))
    protocol = dict(schema_version=1,frozen_utc=utc(),
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        method='Unmodified masrec recovery/agent/fault/evaluator implementation; no tuning after held-out inference.',
        development='All original data/tasks.json tasks and previous studies informed development.',
        evaluation='Nine new instances, first generated instance per existing category at fixed seed; within-family holdout, not unseen task families.',
        generation_seed=20261204,task_ids=[t['task_id'] for t in tasks],
        development_fingerprints=[task_fingerprint(t) for t in old],
        heldout_fingerprints=[task_fingerprint(t) for t in tasks],
        source_sha256=sources,model=MODEL,model_digest=model['digest'],
        ollama_version=dev_meta['ollama_version']['version'],
        client_options=dict(num_ctx=8192,num_predict=1500,temperature=.3,request_timeout_s=180),
        quality_seeds=SEEDS,quality_faults=FAULTS,quality_schedule=schedule,jobs=protocol_jobs(),
        timing=dict(tasks=['H02','H05'],seeds=[20,21,22],fault='plan_qty_error',
                    methods=['restart_compensate','selective_values','verify_rule'],
                    states=['process_cold','resident_warm'],node_budget=12,call_budget=12,
                    detection='before_tools',response_cache=False,
                    cold_definition='Fresh isolated Ollama server process and no resident model before task inference. OS file and persistent kernel caches are not cleared.',
                    warm_definition='Fresh server, preload with matching options, then one fixed benign warm-up request; setup reported separately.',
                    compilation='Backend load/initialization and first-request costs included; no claim to isolate kernel compilation. Model weights preinstalled; download/installation not timed.'),
        analysis=dict(primary='Report all assigned cases, clean failures, applied/propagating strata and paired costs on both-safe pairs.',
                      variability='Per-task and per-seed results, seed ranges and workload-conditional distributions; no row-as-independent population CI.',
                      failures='Keep task failures, timeouts and inapplicable hooks; record infrastructure failures and every trial attempt separately.'),
        runtime=dict(python=platform.python_version(),platform=platform.platform(),
                     dependencies={n:importlib.metadata.version(n) for n in ['requests','numpy','pandas','pytest']}))
    target.write_text(json.dumps(protocol,indent=2)+'\n')
    with tarfile.open(STUDY/'source.tar.gz','w:gz') as archive:
        for p in files:archive.add(p,arcname=str(p.relative_to(ROOT)))
        archive.add(target,arcname='data/phase2_confirmatory/protocol.json')
    print(f'Frozen {len(tasks)} disjoint task instances, five seeds, {len(schedule)} selected fault cases per seed.',flush=True)


def check_frozen(protocol):
    for name, expected in protocol['source_sha256'].items():
        if sha(ROOT/name) != expected:
            raise ValueError(f'frozen source or dataset changed: {name}; do not tune on held-out outcomes')
    tasks = load_tasks(STUDY/'tasks.json')
    if set(map(task_fingerprint,tasks)) & set(protocol['development_fingerprints']):
        raise ValueError('development/evaluation overlap')


def ledger(event, **values):
    RESULTS.mkdir(parents=True,exist_ok=True)
    with (RESULTS/'execution_ledger.jsonl').open('a') as f:
        f.write(json.dumps(dict(utc=utc(),event=event,**values))+'\n')
        f.flush()


class LocalServer:
    """Own one isolated port and process; never stop another local Ollama service."""
    def __init__(self,label):
        self.label,self.process,self.log = label,None,None

    def __enter__(self):
        try:
            requests.get(HOST+'/api/version',timeout=1)
        except requests.RequestException:
            pass
        else:
            raise RuntimeError('isolated port 11435 already in use; refusing to take over')
        logs=RESULTS/'server_logs';logs.mkdir(parents=True,exist_ok=True)
        self.log=(logs/(self.label+'.log')).open('ab')
        env=dict(os.environ,OLLAMA_HOST='127.0.0.1:11435',OLLAMA_NO_CLOUD='1',
                 OLLAMA_CONTEXT_LENGTH='8192',OLLAMA_NUM_PARALLEL='1',OLLAMA_MAX_LOADED_MODELS='1',
                 OLLAMA_KEEP_ALIVE='30m')
        tick=time.perf_counter()
        self.process=subprocess.Popen([shutil.which('ollama'),'serve'],env=env,stdout=self.log,stderr=subprocess.STDOUT)
        try:
            while time.perf_counter()-tick<30:
                if self.process.poll() is not None:
                    raise RuntimeError('isolated Ollama server exited during startup')
                try:
                    response=requests.get(HOST+'/api/version',timeout=1)
                    response.raise_for_status()
                    self.startup_s=time.perf_counter()-tick
                    self.version=response.json()
                    return self
                except requests.RequestException:
                    time.sleep(.05)
            raise TimeoutError('isolated Ollama server startup exceeded 30 s')
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,*_):
        if self.process is not None and self.process.poll() is None:
            try:requests.post(HOST+'/api/generate',json=dict(model=MODEL,keep_alive=0),timeout=15)
            except requests.RequestException:pass
            self.process.terminate()
            try:self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        if self.log is not None:self.log.close()


def runtime_metadata(protocol):
    version=requests.get(HOST+'/api/version',timeout=5).json()
    tags=requests.get(HOST+'/api/tags',timeout=5).json()
    model=next((m for m in tags['models'] if m['name']==MODEL),None)
    if version.get('version') != protocol['ollama_version'] or model is None or model['digest']!=protocol['model_digest']:
        raise ValueError('model or Ollama version differs from frozen protocol')
    return dict(version=version,model=model,
        binary_sha256=sha(shutil.which('ollama')),python=platform.python_version(),platform=platform.platform())


class ProfiledOllama(OllamaClient):
    """Identical request options to the frozen client, with server-duration observations."""
    def __init__(self,seed,events):
        super().__init__(MODEL,host=HOST,temperature=.3,seed=seed,cache_path=None,
                         num_ctx=8192,timeout_s=180)
        self.events=events

    def _call(self,messages):
        tick=time.perf_counter()
        wall_tick=time.time()
        event=dict(request=len(self.events)+1,start_utc=utc())
        try:
            response=requests.post(self.host+'/api/chat',timeout=self.timeout_s,json=dict(
                model=self.model,messages=messages,stream=False,format='json',
                options=dict(temperature=self.temperature,seed=self.seed,num_ctx=self.num_ctx,num_predict=1500)))
            response.raise_for_status();data=response.json()
            for key in ['total_duration','load_duration','prompt_eval_duration','eval_duration']:
                event[key+'_s']=data.get(key,0)/1e9
            event.update(ok=True,prompt_tokens=data.get('prompt_eval_count',0),
                         completion_tokens=data.get('eval_count',0))
            return data['message']['content'],data.get('prompt_eval_count',0),data.get('eval_count',0)
        except BaseException as exc:
            event.update(ok=False,error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            measured=clock_measurement(wall_tick,tick)
            event.update(end_utc=utc(),observed_wall_s=measured['wall_s'],
                         observed_active_s=measured['active_s'],clock_gap_s=measured['clock_gap_s'])
            self.events.append(event)


def timing_plan(protocol):
    plan=[]
    t=protocol['timing']
    for task in t['tasks']:
        for seed in t['seeds']:
            for method in t['methods']:
                pair=list(t['states'])
                random.Random(f'{task}/{seed}/{method}/20261204').shuffle(pair)
                for state in pair:
                    plan.append(dict(task_id=task,seed=seed,method=method,start_state=state))
    random.Random(20261204).shuffle(plan)
    return plan


def timing_factory(method, client):
    """Do not warm a cold verifier with the comparison-only unverified trajectory.

    run_pair constructs that trajectory before running a fresh verified workflow.
    Its diagnostics are scripted here; only the actual method invokes the model.
    Recovery methods still require their actual failed LLM prefix and rerun.
    """
    invocations = 0
    def factory():
        nonlocal invocations
        invocations += 1
        if method.startswith('verify_') and invocations == 1:
            return make_agents('scripted'), None
        billed = BudgetLLM(client, 24)
        return make_agents('ollama', billed), billed
    return factory


def run_timings(protocol):
    root=RESULTS/'startup_timing';root.mkdir(parents=True,exist_ok=True)
    path=root/'samples.csv'
    rows=json.loads((root/'samples.json').read_text()) if (root/'samples.json').exists() else []
    done={(r['task_id'],r['seed'],r['method'],r['start_state']) for r in rows}
    tasks={t['task_id']:t for t in load_tasks(STUDY/'tasks.json')}
    plan=timing_plan(protocol)
    (root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    for sequence,trial in enumerate(plan):
        key=tuple(trial[k] for k in ['task_id','seed','method','start_state'])
        if key in done:continue
        check_frozen(protocol)
        label=f"{sequence:03d}_{trial['task_id']}_s{trial['seed']}_{trial['method']}_{trial['start_state']}"
        attempt_wall,attempt_active=time.time(),time.perf_counter()
        attempt_utc=utc()
        ledger('timing_started',trial=trial,cohort='corrected_wall_clock')
        with LocalServer(label) as server:
            runtime=runtime_metadata(protocol)
            initial=requests.get(HOST+'/api/ps',timeout=5).json()
            assert not initial['models'],'fresh process unexpectedly has a resident model'
            preload_s=warmup_s=0.0
            if trial['start_state']=='resident_warm':
                tick=time.perf_counter()
                response=requests.post(HOST+'/api/chat',timeout=180,json=dict(model=MODEL,stream=False,
                    keep_alive='30m',options=dict(num_ctx=8192,num_predict=1500)))
                response.raise_for_status();preload_s=time.perf_counter()-tick
                tick=time.perf_counter()
                response=requests.post(HOST+'/api/chat',timeout=180,json=dict(model=MODEL,stream=False,
                    format='json',messages=[dict(role='user',content='Return the JSON object {"ready": true}.')],
                    options=dict(num_ctx=8192,num_predict=1500,temperature=.3,seed=trial['seed'])))
                response.raise_for_status();warmup_s=time.perf_counter()-tick
            resident=requests.get(HOST+'/api/ps',timeout=5).json()
            assert bool(resident['models'])==(trial['start_state']=='resident_warm')
            events=[]
            client=ProfiledOllama(trial['seed'],events)
            factory=timing_factory(trial['method'],client)
            # The reference is independently scripted and used only for retrospective propagation.
            task=tasks[trial['task_id']]
            clean=run_clean(task,lambda:(make_agents('scripted'),None),'branched')
            spec=next(s for s in build_schedule(task) if s.fault_id.startswith('plan_qty_error'))
            tick=time.perf_counter();wall_tick=time.time();trial_utc=utc()
            row=run_pair(task,spec,factory,methods=[trial['method']],shape='branched',
                clean=clean,seed=trial['seed'],backend='ollama',detection='before_tools',
                total_stage_budget=12,total_llm_budget=12,trace_dir=root/'traces'/label,compress_traces=True)[0]
            measured=clock_measurement(wall_tick,tick)
            total=clock_measurement(attempt_wall,attempt_active)
            trial_wall=measured['wall_s']
            row.update(start_state=trial['start_state'],sequence=sequence,whole_trial_wall_s=trial_wall,
                server_startup_s=server.startup_s,preload_wall_s=preload_s,warmup_wall_s=warmup_s,
                whole_trial_active_s=measured['active_s'],
                component_setup_s=server.startup_s+preload_s+warmup_s,
                setup_wall_s=wall_tick-attempt_wall,
                startup_to_completed_trial_s=total['wall_s'],
                startup_to_completed_trial_active_s=total['active_s'],
                clock_gap_s=total['clock_gap_s'],clock_gap_detected=total['clock_gap_detected'],
                attempt_started_utc=attempt_utc,trial_started_utc=trial_utc,trial_ended_utc=utc(),
                model_load_s=sum(e.get('load_duration_s',0) for e in events),
                server_eval_s=sum(e.get('eval_duration_s',0) for e in events),
                request_errors=sum(not e['ok'] for e in events),
                initial_resident_models=len(resident['models']),study_role='process_startup_validation')
            assert row['cache_hits']==0 and row['llm_calls']<=12 and row['node_evaluations']<=12
            assert len(events)==row['llm_calls'], 'timed model requests differ from method accounting'
            (root/(label+'_requests.json')).write_text(json.dumps(dict(trial=trial,runtime=runtime,
                initial=initial,resident_before_trial=resident,requests=events),indent=2)+'\n')
        rows.append(row)
        (root/'samples.json').write_text(json.dumps(rows,indent=2)+'\n')
        write_csv(path,rows)
        ledger('timing_completed',trial=trial,cohort='corrected_wall_clock',
               safe=row['strict_recovered'],aborted=row['aborted'],clock_gap_detected=row['clock_gap_detected'])
        print(f"Timing {len(rows)}/{len(plan)} {label}: safe={row['strict_recovered']} wall={trial_wall:.2f}s",flush=True)
    (root/'meta.json').write_text(json.dumps(dict(status='complete',n_runs=len(rows),
        protocol_sha256=sha(STUDY/'protocol.json'),timing_scope=protocol['timing'],
        response_cache=False,diagnostic_reference_backend='scripted; never primes the model',
        clock='UTC wall elapsed plus monotonic active elapsed; gaps retained and flagged, never dropped.',
        completed_utc=utc()),indent=2)+'\n')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--group',choices=['all','llm','scripted','timing'],default='all')
    p.add_argument('--only',help='one exact quality-job name')
    a=p.parse_args(argv)
    os.chdir(ROOT)
    if a.prepare:
        prepare();return
    protocol=json.loads((STUDY/'protocol.json').read_text())
    check_frozen(protocol)
    jobs=[j for j in protocol['jobs'] if (a.group=='all' or a.group==j['group']) and (not a.only or a.only==j['name'])]
    def execute_jobs(selected):
        for job in selected:
            check_frozen(protocol);ledger('quality_started',job=job['name'])
            run_quality(job['argv'])
            ledger('quality_completed',job=job['name'])
    try:
        execute_jobs([j for j in jobs if j['group']=='scripted'])
        llm=[j for j in jobs if j['group']=='llm']
        if llm:
            with LocalServer('heldout_quality') as server:
                runtime=runtime_metadata(protocol)
                RESULTS.mkdir(parents=True,exist_ok=True)
                (RESULTS/'runtime.json').write_text(json.dumps(dict(runtime,
                    server_startup_s=server.startup_s,protocol_sha256=sha(STUDY/'protocol.json')),indent=2)+'\n')
                execute_jobs(llm)
        if a.group in ['all','timing'] and not a.only:
            guard=(subprocess.Popen(['caffeinate','-i','-s','-w',str(os.getpid())])
                   if platform.system()=='Darwin' else None)
            try:run_timings(protocol)
            finally:
                if guard is not None:
                    guard.terminate();guard.wait(timeout=5)
        check_frozen(protocol)
    except BaseException as exc:
        ledger('execution_failed',group=a.group,error=f'{type(exc).__name__}: {exc}')
        raise


if __name__=='__main__':
    main()
