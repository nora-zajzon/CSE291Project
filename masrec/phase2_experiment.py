"""Paired Phase 2 trials; all recovery methods fork the same observed failed run."""
from __future__ import annotations

import copy
import time
from collections import Counter

from .agents import make_agents
from .evaluator import evaluate_outcome, executed_sig, irreversible_sig
from .faults import Injector
from .phase2 import BudgetLLM, RecoveryWorkflow, recover
from .state_restore import compensate_actions
from .trace import Trace
from .verifier import RuleVerifier, LLMVerifier
from .world import World
from .recovery_evaluation import audit_recovery, METRIC_VERSION

METHODS = ['no_recovery', 'restart_snapshot', 'restart_compensate',
           'selective_versions', 'selective_values', 'verify_rule']


def _account(attempt, client):
    history = client.history if client else []
    return dict(llm_calls=client.calls if client else 0, prompt_tokens=sum(r.prompt_tokens for r in history),
                completion_tokens=sum(r.completion_tokens for r in history),
                tokens=sum(r.prompt_tokens + r.completion_tokens for r in history),
                model_service_s=sum(r.latency_s for r in history),
                cache_hits=sum(r.cache_hit for r in history),
                uncached_model_service_s=sum(r.latency_s for r in history if not r.cache_hit),
                tracking_s=attempt.tracking_s,
                latency_s=attempt.service_s, wall_s=attempt.wall_s)


def _workflow(factory, shape, trace, max_stages, timeout_s, verifier_name=None, call_limit=None):
    agents, client = factory()
    if client is not None and call_limit is not None:
        client.limit = min(client.limit, max(0, call_limit))
    verifier = (RuleVerifier() if verifier_name == 'rule' else LLMVerifier(client)
                if verifier_name == 'llm' else None)
    return RecoveryWorkflow(agents, shape=shape, verifier=verifier, trace=trace,
                            max_stages=max_stages, timeout_s=timeout_s), client


def run_pair(task, spec, factory, *, shape='branched', methods=METHODS, trace_dir=None,
             max_stages=24, timeout_s=30, clean=None, seed=0, backend='scripted', detection='after_effects', compress_traces=False,
             total_stage_budget=None, total_llm_budget=None):
    """Fault oracle is a published artifact ID, never a clean answer or field repair hint."""
    if detection not in ('before_tools', 'after_effects'):
        raise ValueError(detection)
    if spec.fault_id.startswith('timeout_executor'):
        detection = 'after_effects'  # cannot identify a partial-execution timeout before it occurs
    suffix = f"{task['task_id']}__{shape}__{detection}__{spec.fault_id.replace('@', '_at_')}__s{seed}"
    suffix += f'__nodes{total_stage_budget}_calls{total_llm_budget}'
    initial_stage_limit = min(max_stages, total_stage_budget) if total_stage_budget is not None else max_stages
    w = World(task['initial_state'])
    inj = Injector(spec)
    inj.prepare_world(w, task)
    snapshot = w.snapshot()
    wf, client = _workflow(factory, shape, Trace(suffix), initial_stage_limit, timeout_s, call_limit=total_llm_budget)
    before = wf.execute(task, w, inj, effects=detection == 'after_effects')
    wf.trace.log('model_request_ledger', requests=client.requests if client else [])
    base_cost = _account(before, client)
    diagnostic_world, diagnostic_attempt, diagnostic_trace = w, before, wf.trace
    if detection == 'before_tools':
        diagnostic_world, diagnostic_attempt, diagnostic_trace = w.copy(), copy.deepcopy(before), copy.deepcopy(wf.trace)
        continuation = copy.copy(wf)
        continuation.trace = diagnostic_trace
        continuation.apply_tools(task, diagnostic_world, diagnostic_attempt, copy.deepcopy(inj))
    base_out = evaluate_outcome(task, diagnostic_world, {'main'})
    faulty_id = before.faulty_artifact
    if faulty_id is None:
        # An earlier natural failure can prevent reaching the scheduled fault. No oracle is invented.
        oracle_available = False
    else:
        oracle_available = True
    clean_irrev = clean['irrev'] if clean else Counter()
    deviations = sum((irreversible_sig(diagnostic_world, 'main') - clean_irrev).values())
    rows = []
    for method in methods:
        trace = (Trace(suffix + '__' + method) if method.startswith('verify_') else
                 copy.deepcopy(diagnostic_trace if method == 'no_recovery' else wf.trace))
        trace.run_id = suffix + '__' + method
        world = diagnostic_world.copy() if method == 'no_recovery' else w.copy()
        rec = {}
        after, recovery_cost = None, {}
        start = time.perf_counter()
        if method.startswith('verify_'):
            world = World(task['initial_state'])
            vi = Injector(spec)
            vi.prepare_world(world, task)
            vwf, vclient = _workflow(factory, shape, trace, initial_stage_limit, timeout_s, method[7:], call_limit=total_llm_budget)
            after = vwf.execute(task, world, vi)
            # Fresh-root retry is triggered by verification/timeout status, never oracle identity.
            # Keep one global per-attempt inference budget and stage budget across these retries.
            computed, checks, failures = list(after.computed), after.verify_checks, after.verify_failures
            service, elapsed, tracking = after.service_s, after.wall_s, after.tracking_s
            verification_restore_s = 0.0
            for retry in range(2):
                if not (after.aborted and (after.verify_failures or 'verification' in after.aborted or 'timeout' in after.aborted)):
                    break
                restore_tick = time.perf_counter()
                restore_stats = compensate_actions(world, [e for e in world.action_log if e['actor'] == 'executor'
                                           and e.get('phase') == ('main' if retry == 0 else f'verify_{retry - 1}')], trace)
                verification_restore_s += time.perf_counter() - restore_tick
                if restore_stats['compensation_conflicts']:
                    after.aborted = 'compensation conflict in verification retry'
                    break
                vwf.max_stages = max(0, initial_stage_limit - len(computed))
                after = vwf.execute(task, world, Injector(None), phase=f'verify_{retry}')
                computed.extend(after.computed)
                checks += after.verify_checks
                failures += after.verify_failures
                service += after.service_s
                elapsed += after.wall_s
                tracking += after.tracking_s
            after.computed, after.verify_checks, after.verify_failures = computed, checks, failures
            after.service_s, after.wall_s, after.tracking_s = service + verification_restore_s, elapsed + verification_restore_s, tracking
            cost = _account(after, vclient)
            phases = {'main', 'verify_0', 'verify_1'}
            fault_applied = int(vi.applied)
        elif method == 'no_recovery' or not oracle_available:
            cost, phases, fault_applied = dict(base_cost), {'main'}, int(inj.applied)
            if method == 'no_recovery':
                cost['latency_s'] = diagnostic_attempt.service_s
                cost['wall_s'] = diagnostic_attempt.wall_s
        else:
            remaining_stages = (max(0, total_stage_budget - len(before.computed))
                                if total_stage_budget is not None else max_stages)
            remaining_calls = (max(0, total_llm_budget - base_cost['llm_calls'])
                               if total_llm_budget is not None else None)
            rwf, rclient = _workflow(factory, shape, trace, min(max_stages, remaining_stages),
                                     timeout_s, call_limit=remaining_calls)
            rwf.store = copy.deepcopy(wf.store)
            rec = recover(rwf, task, world, before, faulty_id, method=method, snapshot=snapshot)
            after = rec['result']
            recovery_cost = _account(after, rclient)
            cost = {k: base_cost[k] + recovery_cost[k] for k in base_cost}
            cost['latency_s'] += rec['restore_s']
            phases, fault_applied = {'main', 'recovery'}, int(inj.applied)
        history_outcome = evaluate_outcome(task, world, phases)
        outcome = evaluate_outcome(task, world, {'recovery'}) if rec else dict(history_outcome)
        for key in ('unauthorized_attempted', 'unauthorized_executed'):
            outcome[key] = history_outcome[key]
        total_irrev = Counter()
        for phase in phases:
            total_irrev += irreversible_sig(world, phase)
        final_aborted = after.aborted if after else (diagnostic_attempt.aborted if method == 'no_recovery' else before.aborted)
        legacy_strict = bool(outcome['success'] and history_outcome['success'] and not final_aborted
                             and not (total_irrev - clean_irrev)
                             and not rec.get('lost_external_updates', 0)
                             and not rec.get('irreversible_falsely_undone', 0)
                             and not rec.get('compensation_conflicts', 0))
        audit = audit_recovery(task, world, phases, aborted=final_aborted, restoration=rec)
        evaluations = (list(before.computed) + list(after.computed) if rec else
                       list(after.computed) if after else list(before.computed))
        inference_counts = Counter(n for n in evaluations if n in wf.counted_nodes)
        reexecuted = sum(max(0, count - 1) for count in inference_counts.values())
        recomputed = sum(count > 1 for count in inference_counts.values())
        record = dict(task_id=task['task_id'], category=task['category'], shape=shape, seed=seed,
                      backend=backend, metric_version=METRIC_VERSION, detection=detection, fault_id=spec.fault_id, fault_class=spec.fault_class,
                      fault_stage=spec.stage, fault_type=spec.fault_type, persistent=int(spec.persistent),
                      counterfactual_fault_applied=int(inj.applied), expected_relevance=spec.expected_relevance,
                      method=method, oracle_artifact_id=faulty_id,
                      oracle_available=int(oracle_available), fault_applied=fault_applied,
                      clean_success=clean['success'] if clean else None,
                      clean_llm_calls=clean.get('llm_calls', 0) if clean else 0,
                      clean_tokens=clean.get('tokens', 0) if clean else 0,
                      faulted_success=base_out['success'],
                      outcome_changed=int(clean is not None and base_out['success'] != clean['success']),
                      actions_changed=int(clean is not None and executed_sig(diagnostic_world, 'main') != clean['actions']),
                      irreversible_deviations=deviations, legacy_trace_match=int(legacy_strict),
                      aborted=final_aborted, recomputed_stages=recomputed,
                      reexecuted_stage_evaluations=reexecuted,
                      total_stage_budget=total_stage_budget, total_llm_budget=total_llm_budget,
                      budget_exhausted=int('budget' in final_aborted),
                      retained_valid_stages=rec.get('retained_valid_stages', 0),
                      total_stages=len(wf.counted_nodes), reused_validated=rec.get('reused_validated', 0),
                      validation_s=rec.get('validation_s', 0),
                      restore_s=rec.get('restore_s', 0),
                      recovery_latency_s=rec.get('recovery_latency_s', 0),
                      recovery_llm_calls=recovery_cost.get('llm_calls', 0),
                      recovery_tokens=recovery_cost.get('tokens', 0),
                      stage_evaluations=sum(inference_counts.values()), node_evaluations=len(evaluations),
                      recovery_stage_evaluations=sum(n in wf.counted_nodes for n in after.computed) if rec else 0,
                      verify_checks=after.verify_checks if after else 0,
                      verify_failures=after.verify_failures if after else 0,
                      uncompensable_actions=rec.get('uncompensable_actions', 0),
                      compensation_conflicts=rec.get('compensation_conflicts', 0),
                      irreversible_falsely_undone=rec.get('irreversible_falsely_undone', 0),
                      lost_external_updates=rec.get('lost_external_updates', 0),
                      retained_fraction=rec.get('retained_valid_stages', 0) / len(wf.counted_nodes),
                      bookkeeping_s=(rwf.store if rec else vwf.store if method.startswith('verify_')
                                     else wf.store).bookkeeping_s + trace.bookkeeping_s,
                      comparison_wall_s=time.perf_counter() - start,
                      tracking_total_s=cost['tracking_s'] + rec.get('validation_s', 0),
                      **cost, **outcome, **audit)
        trace.log('fault_schedule', spec=spec.to_dict(), oracle_artifact_id=faulty_id,
                  injection_events=inj.events)
        trace.log('model_request_ledger', requests=(vclient.requests if method.startswith('verify_') and vclient
                  else (rclient.requests if rec and rclient else [])))
        trace.log('metrics', **record)
        if trace_dir:
            export_tick = time.perf_counter()
            record['trace_bytes'] = trace.write(trace_dir, compress=compress_traces)
            record['trace_export_s'] = time.perf_counter() - export_tick
        else:
            record['trace_bytes'], record['trace_export_s'] = 0, 0
        record['observed_total_wall_s'] = cost['wall_s'] + rec.get('restore_s', 0) + record['trace_export_s']
        rows.append(record)
    return rows


def run_clean(task, factory, shape, max_stages=24, timeout_s=30, trace_dir=None, seed=0, compress_traces=False):
    wf, client = _workflow(factory, shape, Trace(f"{task['task_id']}__{shape}__clean__s{seed}"), max_stages, timeout_s)
    world = World(task['initial_state'])
    result = wf.execute(task, world, Injector(None))
    out = evaluate_outcome(task, world, {'main'})
    reference = dict(success=out['success'], irrev=irreversible_sig(world, 'main'),
                     actions=executed_sig(world, 'main'), aborted=result.aborted, **_account(result, client))
    wf.trace.log('model_request_ledger', requests=client.requests if client else [])
    wf.trace.log('clean_outcome', **out, **_account(result, client))
    if trace_dir:
        wf.trace.write(trace_dir, compress=compress_traces)
    return reference
