"""Real filesystem / external-status recovery validation, separate from LLM benchmarks."""
import argparse
import csv
import json
import hashlib
import tempfile
import time
from pathlib import Path

from masrec.agents import make_agents
from masrec.evaluator import evaluate_outcome
from masrec.faults import Injector, build_schedule
from masrec.phase2 import RecoveryWorkflow, recover
from masrec.state_restore import FileJournal
from masrec.tasks import load_tasks
from masrec.trace import Trace
from masrec.tools import ToolBox
from masrec.world import World, order_key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repetitions', type=int, default=30)
    p.add_argument('--out', default='results/phase2_v2_state_cases')
    a = p.parse_args()
    root = Path(a.out)
    if (root / 'samples.csv').exists():
        p.error('choose a fresh output directory')
    root.mkdir(parents=True, exist_ok=True)
    task = next(t for t in load_tasks('data/tasks.json') if t['category'] == 'single_wh_multi_item')
    fault = next(s for s in build_schedule(task) if s.fault_id.startswith('plan_qty_error'))
    rows = []
    cases = ['owned_overwrite', 'owned_creation', 'external_file_edit', 'external_status_edit']
    for case in cases:
        for repeat in range(a.repetitions):
            with tempfile.TemporaryDirectory(prefix='masrec-state-') as directory:
                trace = Trace(f'{case}_{repeat:03d}')
                wf = RecoveryWorkflow(make_agents('scripted'), trace=trace)
                world = World(task['initial_state'])
                before = wf.execute(task, world, Injector(fault), effects=False)
                journal = FileJournal(Path(directory))
                plan_path = Path(directory, 'plan.json')
                if case != 'owned_creation':
                    plan_path.write_bytes(b'previous valid file')
                journal.write('plan.json', b'faulty plan output', before.faulty_artifact)
                journal.write('order.json', b'unaffected research', before.records['order_research'].artifact.artifact_id)
                if case == 'external_file_edit':
                    plan_path.write_bytes(b'concurrent writer value')
                if case == 'external_status_edit':
                    ToolBox(world, 'executor').call('mark_infeasible', {'order_id': task['order_id']}, meta={'phase': 'main'})
                    world.orders[task['order_id']]['status'] = 'cancelled'
                    world.touch([order_key(task['order_id'])])
                    world.action_log.append(dict(seq=len(world.action_log), actor='external', tool='external_status',
                        args={'order_id': task['order_id']}, ok=True, write_keys=[order_key(task['order_id'])],
                        irreversible_effect=False, reversible=False, version=world.version))
                tick = time.perf_counter()
                recovered = recover(wf, task, world, before, before.faulty_artifact, file_journal=journal)
                elapsed = time.perf_counter()-tick
                result = recovered['result']
                valid_file_kept = Path(directory, 'order.json').read_bytes() == b'unaffected research'
                expected_abort = case.startswith('external_')
                if case == 'owned_overwrite':
                    safe = plan_path.read_bytes() == b'previous valid file'
                elif case == 'owned_creation':
                    safe = not plan_path.exists()
                elif case == 'external_file_edit':
                    safe = plan_path.read_bytes() == b'concurrent writer value' and not result.action_seqs
                else:
                    safe = world.orders[task['order_id']]['status'] == 'cancelled' and not result.action_seqs
                safe = safe and valid_file_kept and bool(result.aborted) == expected_abort
                row = dict(case=case, repeat=repeat, backend='scripted', real_filesystem=1,
                           safe_handling=int(safe), expected_abort=int(expected_abort), aborted=result.aborted,
                           task_correctness=evaluate_outcome(task, world, {'main', 'recovery'})['success'],
                           retained_valid_file=int(valid_file_kept), recovery_wall_s=elapsed,
                           recomputed_stages=recovered['recomputed_stages'],
                           compensation_conflicts=recovered.get('compensation_conflicts', 0),
                           file_conflicts=recovered.get('file_conflicts', 0))
                assert safe, row
                trace.log('state_case_result', **row)
                trace.write(root / 'traces', compress=True)
                rows.append(row)
    with (root / 'samples.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (root / 'meta.json').write_text(json.dumps(dict(vars(a), n_samples=len(rows),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('masrec').glob('*.py')},
        scope='real files plus simulated shared order status; synchronous writers quiescent before restoration',
        safe_handling='restores owned state or preserves conflicting external state and aborts; distinct from completing the task'), indent=2)+'\n')
    print(f'{len(rows)} real-filesystem/shared-status cases passed and saved to {root}')


if __name__ == '__main__':
    main()
