import copy
import json

import pytest

from masrec.tasks import CATEGORIES, generate_tasks, remaining_need, solve
from run_phase2_confirmatory import make_heldout, task_fingerprint, timing_plan, ProfiledOllama


def test_holdout_disjoint_by_task_content_not_just_identifiers():
    development=generate_tasks()
    heldout=make_heldout(development)
    assert len(heldout)==len(CATEGORIES)==9
    assert {t['category'] for t in heldout}=={c[0] for c in CATEGORIES}
    assert not set(map(task_fingerprint,development)) & set(map(task_fingerprint,heldout))
    renamed=copy.deepcopy(development[0]);renamed['task_id']='H99'
    assert task_fingerprint(renamed)==task_fingerprint(development[0])
    for task in heldout:
        assert task['ground_truth']==solve(task['initial_state']['warehouses'],
            remaining_need(task['initial_state']['orders'][task['order_id']]),
            task['constraints']['excluded_warehouses'])


def test_timing_plan_pairs_each_method_task_seed_and_retains_both_start_states():
    protocol=dict(timing=dict(tasks=['H02','H05'],seeds=[20,21,22],
        methods=['restart_compensate','selective_values','verify_rule'],states=['process_cold','resident_warm']))
    plan=timing_plan(protocol)
    assert len(plan)==36 and plan==timing_plan(protocol)
    pairs={}
    for row in plan:
        pairs.setdefault((row['task_id'],row['seed'],row['method']),set()).add(row['start_state'])
    assert len(pairs)==18 and all(v=={'process_cold','resident_warm'} for v in pairs.values())


def test_profiled_client_keeps_frozen_request_options_and_records_failures(monkeypatch):
    import requests
    events=[];client=ProfiledOllama(20,events)
    payloads=[]
    class Response:
        def raise_for_status(self):pass
        def json(self):
            return dict(message=dict(content='{}'),load_duration=2_000_000_000,
                        eval_duration=3_000_000_000,prompt_eval_count=10,eval_count=4)
    def post(url,**kw):payloads.append(kw['json']);return Response()
    monkeypatch.setattr(requests,'post',post)
    for _ in range(2):assert not client.chat([dict(role='user',content='x')]).cache_hit
    assert len(events)==2 and events[0]['load_duration_s']==2
    assert payloads[0]['options']==dict(temperature=.3,seed=20,num_ctx=8192,num_predict=1500)
    def fail(*a,**kw):raise requests.Timeout('fixture timeout')
    monkeypatch.setattr(requests,'post',fail)
    with pytest.raises(requests.Timeout):client.chat([])
    assert len(events)==3 and not events[-1]['ok'] and 'Timeout' in events[-1]['error']


def test_timed_verifier_never_uses_model_for_comparison_only_prefix(monkeypatch):
    import run_phase2_confirmatory as study
    from masrec.llm import LLMResponse
    from masrec.faults import build_schedule
    actual_make_agents=study.make_agents
    class Client:
        calls=0
        def chat(self,messages):
            self.calls+=1
            return LLMResponse('{}',10,5,.01,False,'fixture')
    class BilledStage:
        def __init__(self,stage,billed):self.stage,self.billed,self.name=stage,billed,stage.name
        def run(self,*args,**kwargs):
            self.billed.chat([dict(role='user',content='count actual request')])
            return self.stage.run(*args,**kwargs)
    def agents(backend,billed=None):
        stages=actual_make_agents('scripted')
        return tuple(BilledStage(s,billed) for s in stages) if backend=='ollama' else stages
    monkeypatch.setattr(study,'make_agents',agents)
    client=Client();task=make_heldout(generate_tasks())[1]
    spec=next(s for s in build_schedule(task) if s.fault_id.startswith('plan_qty_error'))
    clean=study.run_clean(task,lambda:(actual_make_agents('scripted'),None),'chain')
    row=study.run_pair(task,spec,study.timing_factory('verify_rule',client),
        methods=['verify_rule'],shape='chain',clean=clean,detection='before_tools',
        total_stage_budget=12,total_llm_budget=12)[0]
    assert row['strict_recovered']==1
    assert 0<client.calls==row['llm_calls']


def test_failed_low_cost_trial_is_not_a_successful_recovery_saving():
    import pandas as pd
    from analyze_phase2_confirmatory import paired
    case=dict(backend='ollama',study_role='heldout_confirmatory',task_id='H02',shape='branched',
              seed=10,fault_id='plan_qty_error@planner',detection='before_tools',
              total_stage_budget=12,total_llm_budget=6)
    data=pd.DataFrame([
        dict(case,method='restart_compensate',strict_recovered=1,llm_calls=6,tokens=100,
             reexecuted_stage_evaluations=4),
        dict(case,method='selective_values',strict_recovered=0,llm_calls=1,tokens=10,
             reexecuted_stage_evaluations=0)])
    result=paired(data)
    assert result.iloc[0].llm_calls_saved==5
    assert result[result.both_safe].empty


def test_reuse_fact_audit_rejects_wrong_output_despite_unchanged_world_inputs():
    from audit_phase2_reuse import factual_check
    from masrec.agents import make_agents
    from masrec.phase2 import RecoveryWorkflow
    from masrec.world import World,digest
    from masrec.verifier import RuleVerifier
    task=make_heldout(generate_tasks())[1];world=World(task['initial_state'])
    checker=RecoveryWorkflow(make_agents('scripted'),shape='branched',verifier=RuleVerifier())
    correct=checker._part('inventory_research',task,world).content
    before=digest(world.state)
    wrong=copy.deepcopy(correct)
    warehouse=next(iter(wrong['warehouses']));item=next(iter(wrong['warehouses'][warehouse]['inventory']))
    wrong['warehouses'][warehouse]['inventory'][item]+=1
    assert factual_check(checker,'inventory_research',correct,{},task,world)[0]
    assert not factual_check(checker,'inventory_research',wrong,{},task,world)[0]
    assert digest(world.state)==before


def test_wall_clock_gap_is_retained_instead_of_reported_as_active_elapsed(monkeypatch):
    import run_phase2_confirmatory as study
    monkeypatch.setattr(study.time,'time',lambda:1000.)
    monkeypatch.setattr(study.time,'perf_counter',lambda:20.)
    measured=study.clock_measurement(900.,10.)
    assert measured==dict(wall_s=100.,active_s=10.,clock_gap_s=90.,clock_gap_detected=1)
