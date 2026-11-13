import copy
from pathlib import Path

import pytest

from masrec.agents import make_agents
from masrec.evaluator import evaluate_outcome
from masrec.faults import Injector, build_schedule
from masrec.phase2 import BudgetExceeded, BudgetLLM, RecoveryWorkflow, recover
from masrec.phase2_experiment import run_clean, run_pair
from masrec.state_restore import FileJournal, compensate_actions
from masrec.tasks import generate_tasks
from masrec.tools import ToolBox
from masrec.trace import Trace
from masrec.world import World, order_key
from masrec.llm import LLMResponse

TASKS = generate_tasks()


def task_with(category):
    return copy.deepcopy(next(t for t in TASKS if t['category'] == category))


def fault(task, name):
    return next(s for s in build_schedule(task) if s.fault_id.split('@')[0] == name)


def setup(task, spec, shape='branched', effects=False):
    world = World(task['initial_state'])
    wf = RecoveryWorkflow(make_agents('scripted'), shape=shape)
    inj = Injector(spec)
    inj.prepare_world(world, task)
    previous = wf.execute(task, world, inj, effects=effects)
    assert not previous.aborted or spec.fault_type == 'timeout'
    return wf, world, previous


@pytest.mark.parametrize('task', TASKS, ids=lambda t: t['task_id'])
@pytest.mark.parametrize('shape', ['chain', 'branched'])
def test_phase2_clean_uses_phase1_ground_truth(task, shape):
    wf, world, result = setup(task, None, shape, effects=True)
    assert evaluate_outcome(task, world, {'main'})['success'] == 1
    assert not result.aborted


def test_faulted_inventory_keeps_independent_order_research():
    t = task_with('requires_split')
    wf, world, before = setup(t, fault(t, 'incorrect_inflate'))
    result = recover(wf, t, world, before, before.faulty_artifact)
    assert result['result'].reused == ['order_research']
    assert result['recomputed_stages'] == 3
    assert result['retained_valid_stages'] == 1
    assert evaluate_outcome(t, world, {'main', 'recovery'})['success'] == 1
    assert all('inventory_research' in reason or reason == 'fault dependency'
               for node, reason in result['invalidated_nodes'].items() if node == 'inventory_research')


def test_planner_fault_keeps_both_research_branches():
    t = task_with('single_wh_multi_item')
    wf, world, before = setup(t, fault(t, 'plan_qty_error'))
    result = recover(wf, t, world, before, before.faulty_artifact)
    assert result['retained_valid_stages'] == 2
    assert result['recomputed_stages'] == 2
    assert 'research' in result['result'].reused  # deterministic join is reused but not an inference stage
    assert evaluate_outcome(t, world, {'recovery'})['success'] == 1


def test_executor_fault_in_chain_reruns_only_executor():
    t = task_with('single_wh_multi_item')
    wf, world, before = setup(t, fault(t, 'exec_wrong_warehouse'), 'chain')
    result = recover(wf, t, world, before, before.faulty_artifact)
    assert result['recomputed_stages'] == 1
    assert result['retained_valid_stages'] == 2
    assert evaluate_outcome(t, world, {'recovery'})['success'] == 1


def test_stale_planner_invalidates_inventory_root_but_retains_order():
    t = task_with('multi_wh_one_feasible')
    spec = fault(t, 'stale_plan_relevant')
    wf, world, before = setup(t, spec)
    stock = copy.deepcopy(world.warehouses)
    result = recover(wf, t, world, before, before.faulty_artifact)
    assert result['invalidated_nodes']['inventory_research'] == 'changed read value'
    assert result['retained_valid_stages'] == 1
    assert result['lost_external_updates'] == 0
    assert any(e['actor'] == 'external' for e in world.action_log)
    # Research sees the concurrent consumption; recovery does not reset the initial database.
    assert result['result'].records['inventory_research'].artifact.content['warehouses'] == stock


def test_value_validation_rebases_owned_compensation_but_version_ablation_rejects():
    t = task_with('single_wh_multi_item')
    wf, world, before = setup(t, fault(t, 'plan_qty_error'))
    tb = ToolBox(world, 'executor')
    warehouse = next(w for w, d in world.warehouses.items() if d['status'] == 'open')
    item = next(i for i, q in world.warehouses[warehouse]['inventory'].items() if q > 0)
    tb.call('reserve_inventory', dict(order_id=t['order_id'], warehouse=warehouse, item=item, quantity=1),
            meta={'phase': 'main'})
    compensate_actions(world, list(world.action_log), wf.trace)
    values, _, _ = wf.reuse_plan(before, before.faulty_artifact, world, precision='values')
    versions, reasons, _ = wf.reuse_plan(before, before.faulty_artifact, world, precision='versions')
    assert 'order_research' in values and 'inventory_research' in values
    assert 'inventory_research' not in versions
    assert reasons['inventory_research'] == 'changed read version'


def test_tampered_reused_artifact_rejected_and_children_invalidated():
    t = task_with('single_wh_multi_item')
    wf, world, before = setup(t, fault(t, 'plan_qty_error'))
    before.records['order_research'].artifact.content['notes'] = 'mutated after hashing'
    reuse, reasons, _ = wf.reuse_plan(before, before.faulty_artifact, world)
    assert 'order_research' not in reuse
    assert reasons['order_research'] == 'content integrity'
    assert 'research' not in reuse


def test_reuse_rechecks_content_at_consumption_time():
    t = task_with('single_wh_multi_item')
    wf, world, before = setup(t, fault(t, 'plan_qty_error'))
    reuse, _, _ = wf.reuse_plan(before, before.faulty_artifact, world)
    world.orders[t['order_id']]['customer_note'] = 'concurrent edit'
    world.touch([order_key(t['order_id'])])
    result = wf.execute(t, world, Injector(None), phase='recovery', reuse=reuse)
    assert result.aborted == 'reuse changed after validation'
    assert not result.action_seqs


def test_compensation_preserves_external_stock_and_refuses_external_status_overwrite():
    t = task_with('single_wh_multi_item')
    world = World(t['initial_state'])
    tb = ToolBox(world, 'executor')
    tb.call('mark_infeasible', {'order_id': t['order_id']}, meta={'phase': 'main'})
    world.orders[t['order_id']]['status'] = 'cancelled'
    world.touch([order_key(t['order_id'])])
    world.action_log.append(dict(actor='external', seq=len(world.action_log), tool='external_status',
                                 ok=True, write_keys=[order_key(t['order_id'])]))
    stats = compensate_actions(world, world.action_log[:1], Trace('conflict'))
    assert stats['compensation_conflicts'] == 1
    assert world.orders[t['order_id']]['status'] == 'cancelled'


def test_file_recovery_restores_owned_changes_and_preserves_external_changes(tmp_path):
    journal = FileJournal(tmp_path)
    original = tmp_path / 'plan.json'
    original.write_bytes(b'old')
    journal.write('plan.json', b'bad', 'faulty')
    journal.write('keep.json', b'valid', 'unaffected')
    journal.write('external.json', b'ours', 'faulty')
    (tmp_path / 'external.json').write_bytes(b'external writer')
    restored = journal.restore({'faulty'})
    assert original.read_bytes() == b'old'
    assert (tmp_path / 'keep.json').read_bytes() == b'valid'
    assert (tmp_path / 'external.json').read_bytes() == b'external writer'
    assert restored['conflicts'] == ['external.json']
    with pytest.raises(ValueError):
        journal.write('../escape', b'bad', 'faulty')


def test_file_conflict_aborts_recovery_before_tool_execution(tmp_path):
    t = task_with('single_wh_multi_item')
    wf, world, before = setup(t, fault(t, 'plan_qty_error'))
    journal = FileJournal(tmp_path)
    journal.write('plan.json', b'bad plan', before.faulty_artifact)
    (tmp_path / 'plan.json').write_bytes(b'new external plan')
    result = recover(wf, t, world, before, before.faulty_artifact, file_journal=journal)
    assert result['file_conflicts'] == 1
    assert not result['result'].action_seqs
    assert result['result'].aborted


def test_irreversible_effects_remain_visible_after_compensation():
    t = task_with('single_wh_multi_item')
    wf, world, before = setup(t, fault(t, 'compromised_planner'), effects=True)
    assert world.state['refunds']
    refund = copy.deepcopy(world.state['refunds'])
    result = recover(wf, t, world, before, before.faulty_artifact)
    assert world.state['refunds'] == refund
    assert result['uncompensable_actions'] > 0
    assert result['irreversible_falsely_undone'] == 0


def test_budget_counts_cached_requests_and_stops_before_more_requests():
    class FakeLLM:
        def chat(self, messages):
            return LLMResponse('not json', 5, 2, .1, True, 'fake')
    bounded = BudgetLLM(FakeLLM(), 1)
    wf = RecoveryWorkflow(make_agents('ollama', bounded))
    t = TASKS[0]
    world = World(t['initial_state'])
    result = wf.execute(t, world, Injector(None))
    assert bounded.calls == 1 and len(bounded.history) == 1
    assert 'budget' in result.aborted
    assert not result.action_seqs


def test_methods_share_fault_identity_and_retain_valid_work_before_tools(tmp_path):
    t = task_with('single_wh_multi_item')
    factory = lambda: (make_agents('scripted'), None)
    clean = run_clean(t, factory, 'branched')
    rows = run_pair(t, fault(t, 'plan_qty_error'), factory, shape='branched',
                    clean=clean, detection='before_tools', trace_dir=tmp_path)
    ids = {r['oracle_artifact_id'] for r in rows}
    assert len(ids) == 1 and None not in ids
    by_method = {r['method']: r for r in rows}
    assert by_method['selective_values']['recomputed_stages'] == 2
    assert by_method['restart_compensate']['recomputed_stages'] == 4
    assert by_method['selective_values']['retained_valid_stages'] == 2
    assert by_method['selective_values']['strict_recovered'] == 1
    assert by_method['no_recovery']['success'] == 0
    assert len(list(tmp_path.glob('*.jsonl'))) == len(rows)


def test_changed_task_constraints_invalidate_old_prompt_context():
    t = task_with('single_wh_multi_item')
    wf, world, before = setup(t, fault(t, 'plan_qty_error'))
    changed = copy.deepcopy(t)
    changed['constraints']['excluded_warehouses'].append('warehouse_A')
    reuse, reasons, _ = wf.reuse_plan(before, before.faulty_artifact, world, task=changed)
    assert not reuse
    assert set(reasons.values()) == {'changed task context'}


def test_compressed_trace_preserves_all_events(tmp_path):
    import gzip
    import json
    trace = Trace('compressed')
    trace.log('artifact', content={'value': 42})
    trace.write(tmp_path, compress=True)
    result = json.loads(gzip.decompress((tmp_path / 'compressed.jsonl.gz').read_bytes()))
    assert result['type'] == 'artifact' and result['content']['value'] == 42


def test_llm_branch_calls_are_retained_without_repeating_inference():
    import json
    from masrec.agents import Researcher, ScriptedPlanner, ScriptedExecutor
    class EchoExtractor:
        def chat(self, messages):
            marker = 'JSON schema (return this structure):\n'
            content = json.loads(messages[-1]['content'].split(marker, 1)[1])
            return LLMResponse(json.dumps(content), 10, 5, .01, True, 'extractor-fixture')
    t = task_with('single_wh_multi_item')
    initial_client = BudgetLLM(EchoExtractor(), 2)
    wf = RecoveryWorkflow((Researcher(initial_client), ScriptedPlanner(), ScriptedExecutor()))
    world = World(t['initial_state'])
    before = wf.execute(t, world, Injector(fault(t, 'plan_qty_error')), effects=False)
    assert not before.aborted and initial_client.calls == 2
    recovery_client = BudgetLLM(EchoExtractor(), 2)
    wf.agents = (Researcher(recovery_client), ScriptedPlanner(), ScriptedExecutor())
    result = recover(wf, t, world, before, before.faulty_artifact)
    assert result['retained_valid_stages'] == 2 and recovery_client.calls == 0
    assert evaluate_outcome(t, world, {'recovery'})['success'] == 1
