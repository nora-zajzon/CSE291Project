"""Paired provenance on/off overhead measurements with identical outputs.

Both paths retain ordinary workflow/tool logging; the ablation removes provenance hashes,
read snapshots and artifact-store insertion only. This is a provenance overhead estimate,
not an LLM experiment or a measure of all possible logging overhead.
"""
import argparse
import copy
import csv
import json
import random
import hashlib
import time
from pathlib import Path

from masrec.agents import make_agents
from masrec.faults import Injector
from masrec.phase2 import RecoveryWorkflow
from masrec.tasks import load_tasks
from masrec.world import World, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tasks', default='T04,T08,T12')
    p.add_argument('--repetitions', type=int, default=100)
    p.add_argument('--scales', default='1,10,100')
    p.add_argument('--out', default='results/phase2_v2_overhead')
    a = p.parse_args()
    out = Path(a.out)
    if (out / 'samples.csv').exists():
        p.error('choose a fresh output directory')
    out.mkdir(parents=True, exist_ok=True)
    rng, rows = random.Random(20261113), []
    tasks = [t for t in load_tasks('data/tasks.json') if t['task_id'] in a.tasks.split(',')]
    for base in tasks:
        for scale in map(int, a.scales.split(',')):
            task = copy.deepcopy(base)
            for warehouse in task['initial_state']['warehouses'].values():
                original = list(warehouse['inventory'].items())
                for repeat in range(1, scale):
                    warehouse['inventory'].update({f'{item}_distractor_{repeat}': qty for item, qty in original})
            for shape in ('chain', 'branched'):
                for repeat in range(a.repetitions + 5):
                    order, fingerprints = [False, True], []
                    rng.shuffle(order)
                    for tracking in order:
                        wf = RecoveryWorkflow(make_agents('scripted'), shape=shape, tracking=tracking)
                        world = World(task['initial_state'])
                        tick = time.perf_counter()
                        result = wf.execute(task, world, Injector(None), effects=False)
                        elapsed = time.perf_counter() - tick
                        fingerprints.append(digest(result.records['executor'].artifact.content))
                        if repeat >= 5:
                            rows.append(dict(task_id=task['task_id'], shape=shape, scale=scale,
                                repeat=repeat-5, tracking=int(tracking), elapsed_s=elapsed,
                                tracking_s=result.tracking_s, artifacts=len(wf.store.artifacts),
                                read_keys=sum(len(r.read_hashes) for r in result.records.values())))
                    assert fingerprints[0] == fingerprints[1], 'ablation changed task behavior'
    with (out / 'samples.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    import pandas as pd
    data = pd.DataFrame(rows)
    paired = data.pivot(index=['task_id', 'shape', 'scale', 'repeat'], columns='tracking', values='elapsed_s')
    paired.columns = ['provenance_off_s', 'provenance_on_s']
    paired['overhead_s'] = paired.provenance_on_s - paired.provenance_off_s
    paired.reset_index().to_csv(out / 'paired_samples.csv', index=False)
    summary = paired.groupby(['shape', 'scale'])[['provenance_off_s', 'provenance_on_s', 'overhead_s']].agg(
        ['mean', 'median', 'std']).reset_index()
    summary.columns = ['_'.join(x for x in col if x) for col in summary.columns]
    summary.to_csv(out / 'summary.csv', index=False)
    (out / 'meta.json').write_text(json.dumps(dict(vars(a), n_samples=len(rows), warmups=5,
        seed=20261113, backend='scripted',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('masrec').glob('*.py')}, design='randomized order of on/off within matched task/shape/scale/repetition; common trace logging retained'), indent=2)+'\n')
    print(f'{len(rows)} raw samples and {len(paired)} paired overhead differences saved to {out}')


if __name__ == '__main__':
    main()
