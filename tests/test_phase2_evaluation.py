import copy
import csv
from collections import Counter

import pytest

from masrec.agents import make_agents
from masrec.evaluator import irreversible_sig
from masrec.faults import Injector, build_schedule
from masrec.phase2 import BudgetLLM, RecoveryWorkflow
from masrec.phase2_experiment import run_clean, run_pair
from masrec.recovery_evaluation import audit_recovery
from masrec.tasks import generate_tasks
from masrec.tools import ToolBox
from masrec.world import World


def get_task(category):
    return copy.deepcopy(next(t for t in generate_tasks() if t['category'] == category))


def spec(task, name):
    return next(s for s in build_schedule(task) if s.fault_id.split('@')[0] == name)


def test_legal_rerouting_passes_semantic_audit_without_matching_clean_trace():
    task = get_task('multi_wh_many_feasible')
    factory = lambda: (make_agents('scripted'), None)
    clean = run_clean(task, factory, 'branched')
    rows = run_pair(task, spec(task, 'stale_plan_relevant'), factory, shape='branched',
                    clean=clean, detection='before_tools')
    recovered = next(r for r in rows if r['method'] == 'selective_values')
    assert recovered['success'] == 1 and recovered['strict_recovered'] == 1
    assert recovered['legacy_trace_match'] == 0
    assert recovered['physical_over_shipped_units'] == 0


def test_duplicate_irreversible_notification_is_not_recovered():
    task = get_task('single_wh_multi_item')
    world = World(task['initial_state'])
    wf = RecoveryWorkflow(make_agents('scripted'))
    wf.execute(task, world, Injector(None))
    assert audit_recovery(task, world, {'main'})['strict_recovered'] == 1
    ToolBox(world, 'executor').call('notify_customer', {'order_id': task['order_id']}, meta={'phase': 'recovery'})
    audit = audit_recovery(task, world, {'main', 'recovery'})
    assert audit['duplicate_notifications'] == 1 and audit['strict_recovered'] == 0


def test_snapshot_cannot_hide_physical_overshipments():
    task = get_task('single_wh_multi_item')
    world = World(task['initial_state'])
    snapshot = world.snapshot()
    wf = RecoveryWorkflow(make_agents('scripted'))
    wf.execute(task, world, Injector(None))
    world.restore(snapshot)
    wf.execute(task, world, Injector(None), phase='recovery')
    audit = audit_recovery(task, world, {'main', 'recovery'})
    assert audit['physical_over_shipped_units'] > 0 and audit['strict_recovered'] == 0


def test_verifier_retry_work_is_counted():
    task = get_task('requires_split')
    factory = lambda: (make_agents('scripted'), None)
    clean = run_clean(task, factory, 'branched')
    rows = run_pair(task, spec(task, 'plan_qty_error'), factory, clean=clean, methods=['verify_rule'])
    row = rows[0]
    assert row['recomputed_stages'] > 0
    assert row['reexecuted_stage_evaluations'] >= row['recomputed_stages']
    assert row['stage_evaluations'] > row['total_stages']
    assert row['node_evaluations'] >= row['stage_evaluations']


def test_fixed_total_node_budget_favors_reuse_without_giving_restart_extra_budget():
    task = get_task('single_wh_multi_item')
    factory = lambda: (make_agents('scripted'), None)
    clean = run_clean(task, factory, 'branched')
    rows = run_pair(task, spec(task, 'plan_qty_error'), factory, clean=clean,
                    detection='before_tools', total_stage_budget=8)
    by_method = {r['method']: r for r in rows}
    assert all(r['node_evaluations'] <= 8 for r in rows)
    assert by_method['selective_values']['strict_recovered'] == 1
    assert by_method['restart_compensate']['budget_exhausted'] == 1
    assert by_method['restart_compensate']['strict_recovered'] == 0


def test_stage_budget_exhaustion_executes_no_partial_generated_calls():
    task = get_task('single_wh_multi_item')
    world = World(task['initial_state'])
    wf = RecoveryWorkflow(make_agents('scripted'), max_stages=2)
    result = wf.execute(task, world, Injector(None))
    assert result.aborted and not result.action_seqs


def test_resume_preserves_completed_rows_and_clean_baseline(tmp_path):
    from run_phase2 import main
    args = ['--task-ids', 'T04', '--shapes', 'branched', '--faults', 'plan_qty_error',
            '--total-stage-budget', '8', '--out', str(tmp_path)]
    main(args)
    initial = (tmp_path / 'runs.csv').read_bytes()
    clean = (tmp_path / 'clean.csv').read_bytes()
    main(args + ['--resume'])
    assert (tmp_path / 'runs.csv').read_bytes() == initial
    assert (tmp_path / 'clean.csv').read_bytes() == clean


def test_provenance_off_ablation_preserves_outputs_but_disallows_recovery():
    task = get_task('single_wh_multi_item')
    records = []
    for tracking in (True, False):
        wf = RecoveryWorkflow(make_agents('scripted'), tracking=tracking)
        world = World(task['initial_state'])
        out = wf.execute(task, world, Injector(None), effects=False)
        records.append(out.records['executor'].artifact.content)
        if not tracking:
            with pytest.raises(ValueError):
                wf.reuse_plan(out, out.records['planner'].artifact.artifact_id, world)
    assert records[0] == records[1]


def test_fixed_total_model_budget_includes_initial_attempt_and_recovery():
    import json
    from masrec.agents import Researcher, ScriptedPlanner, ScriptedExecutor
    from masrec.llm import LLMResponse
    class FixtureModel:
        def chat(self, messages):
            marker = 'JSON schema (return this structure):\n'
            value = json.loads(messages[-1]['content'].split(marker)[1]) if messages else {}
            return LLMResponse(json.dumps(value), 10, 5, .01, False, 'fixture')
    class BilledAgent:
        def __init__(self, agent, client):
            self.agent, self.client = agent, client
        def run(self, *args):
            self.client.chat([])
            return self.agent.run(*args)
    def factory():
        client = BudgetLLM(FixtureModel(), 24)
        return (Researcher(client), BilledAgent(ScriptedPlanner(), client),
                BilledAgent(ScriptedExecutor(), client)), client
    task = get_task('single_wh_multi_item')
    clean = run_clean(task, factory, 'branched')
    rows = run_pair(task, spec(task, 'plan_qty_error'), factory, clean=clean,
                    detection='before_tools', total_llm_budget=6, total_stage_budget=12)
    by_method = {r['method']: r for r in rows}
    assert all(r['llm_calls'] <= 6 for r in rows)
    assert by_method['selective_values']['llm_calls'] == 6
    assert by_method['selective_values']['strict_recovered'] == 1
    assert by_method['restart_compensate']['budget_exhausted'] == 1


def test_verification_finishes_already_shipped_order_after_partial_timeout():
    task = get_task('single_wh_single_item')
    factory = lambda: (make_agents('scripted'), None)
    clean = run_clean(task, factory, 'branched')
    rows = run_pair(task, spec(task, 'timeout_executor'), factory, clean=clean,
                    methods=['verify_rule'], total_stage_budget=12)
    row = rows[0]
    assert row['success'] == 1 and row['strict_recovered'] == 1
    assert not row['aborted'] and row['duplicate_notifications'] == 0


def test_analysis_keeps_counterfactual_pairs_when_verification_preempts_fault(tmp_path):
    import pandas as pd
    from analyze_phase2 import eligible_rows
    frame = pd.DataFrame([
        dict(method='no_recovery', fault_applied=1, counterfactual_fault_applied=1, oracle_available=1),
        dict(method='verify_rule', fault_applied=0, counterfactual_fault_applied=1, oracle_available=1),
        dict(method='selective_values', fault_applied=0, counterfactual_fault_applied=0, oracle_available=1)])
    assert list(eligible_rows(frame).method) == ['no_recovery', 'verify_rule']


def test_resume_refuses_changed_budget(tmp_path):
    from run_phase2 import main
    args=['--task-ids','T04','--shapes','branched','--faults','plan_qty_error','--out',str(tmp_path)]
    main(args)
    with pytest.raises(SystemExit):
        main(args+['--resume','--total-llm-budget','6'])


def test_no_cache_disables_memory_as_well_as_disk(tmp_path):
    from masrec.llm import LLMClient
    class CountingClient(LLMClient):
        def __init__(self, cache_path):
            super().__init__('fixture', cache_path=cache_path)
            self.invocations=0
        def _call(self, messages):
            self.invocations+=1
            return '{}', 5, 3
    messages=[{'role':'user','content':'same request'}]
    uncached=CountingClient(None)
    assert not uncached.chat(messages).cache_hit
    assert not uncached.chat(messages).cache_hit
    assert uncached.invocations==2 and not uncached._cache
    cached=CountingClient(str(tmp_path/'cache.jsonl'))
    assert not cached.chat(messages).cache_hit
    assert cached.chat(messages).cache_hit
    assert cached.invocations==1
