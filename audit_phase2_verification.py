"""Adjudicate completed verifier decisions against the programmatic task specification.

This is a baseline audit, not a detector used by selective recovery. It replays simulated
state from recorded tool events, validates root read hashes, and scores individual checks.
False positives and misses refer to this explicit rule specification, not arbitrary attacks.
The rule baseline also implements this specification: its zero disagreement is a consistency
check, not an independent estimate of detector accuracy. The LLM baseline is compared to it.
"""
import argparse
import gzip
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from masrec.agents import make_agents
from masrec.faults import FaultSpec, Injector
from masrec.phase2 import RecoveryWorkflow, read_value
from masrec.tasks import load_tasks
from masrec.tools import ToolBox
from masrec.verifier import RuleVerifier
from masrec.world import World, digest


def events_for(root):
    directory = root / 'traces'
    if directory.exists():
        for path in sorted(directory.rglob('*.jsonl.gz')):
            if '__verify_' not in path.name:
                continue
            yield str(path.relative_to(directory)), gzip.decompress(path.read_bytes()).decode()
    else:
        with tarfile.open(root / 'traces.tar.gz') as archive:
            for member in archive.getmembers():
                if member.name.endswith('.jsonl.gz') and '__verify_' in member.name:
                    yield str(Path(member.name).relative_to('traces')), gzip.decompress(archive.extractfile(member).read()).decode()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory')
    p.add_argument('--tasks',help='task dataset; defaults to the completed run metadata or data/tasks.json')
    a=p.parse_args()
    root=Path(a.directory)
    meta=json.loads((root/'meta.json').read_text()) if (root/'meta.json').exists() else {}
    tasks={t['task_id']:t for t in load_tasks(a.tasks or meta.get('tasks','data/tasks.json'))}
    rows=[]
    for name,text in events_for(root):
        events=[json.loads(line) for line in text.splitlines()]
        metrics=next((e for e in reversed(events) if e['type']=='metrics'),None)
        if metrics is None or not metrics['method'].startswith('verify_'):
            continue
        task=tasks[metrics['task_id']]
        fault=next(e['spec'] for e in events if e['type']=='fault_schedule')
        world=World(task['initial_state'])
        Injector(FaultSpec(**fault)).prepare_world(world,task)
        checker=RecoveryWorkflow(make_agents('scripted'),shape=metrics['shape'],verifier=RuleVerifier())
        records,phase,number={},None,0
        for e in events:
            if e['type']=='artifact':
                if e['phase']!=phase:
                    records,phase={},e['phase']
                art=e['artifact']
                for key,h in e['read_hashes'].items():
                    assert digest(read_value(world,key))==h, (name,key,'replay state mismatch')
                records[e['node']]=SimpleNamespace(artifact=SimpleNamespace(content=art['content']))
            elif e['type']=='external_event':
                event=e['event']
                ToolBox(world,'external').external_consume(event['warehouse'],event['item'],event['quantity'],
                    reason='concurrent order from another sales channel')
            elif e['type']=='tool_call':
                entry=e['entry']
                result=ToolBox(world,'executor').call(entry['tool'],entry['args'],meta={'phase':entry.get('phase')})
                assert result.ok==entry['ok'], (name,'tool replay differs')
            elif e['type']=='compensation' and e['ok']:
                original=next(x for x in world.action_log if x['seq']==e['action_seq'])
                assert ToolBox(world,'recovery').compensate(original['compensation']).ok
            elif e['type']=='verification':
                number+=1
                node=e['node']
                gold=checker._verify(node,records[node].artifact.content,records,task,world)
                gold_positive=not gold.ok or gold.sanitized is not None
                actual_positive=not e['ok'] or any('sanitized' in issue for issue in e['issues'])
                rows.append(dict(task_id=metrics['task_id'],seed=metrics['seed'],fault_id=metrics['fault_id'],
                    method=metrics['method'],node=node,check=number,trace=name,
                    actual_positive=int(actual_positive),spec_positive=int(gold_positive),
                    true_positive=int(actual_positive and gold_positive),
                    false_positive=int(actual_positive and not gold_positive),
                    missed_fault=int(not actual_positive and gold_positive),
                    true_negative=int(not actual_positive and not gold_positive),
                    issues=json.dumps(e['issues']),spec_issues=json.dumps(gold.issues)))
        assert number==metrics['verify_checks'],(name,'check count mismatch')
    if not rows:
        raise ValueError('no completed verification decisions')
    data=pd.DataFrame(rows)
    data.to_csv(root/'verification_decisions.csv',index=False)
    summary=data.groupby('method')[['true_positive','false_positive','missed_fault','true_negative']].sum()
    summary['false_positive_rate']=summary.false_positive/(summary.false_positive+summary.true_negative)
    summary['miss_rate']=summary.missed_fault/(summary.missed_fault+summary.true_positive)
    summary.to_csv(root/'verification_audit.csv')
    (root/'verification_audit.json').write_text(json.dumps(dict(
        specification='Phase 1 rule checks plus completed-order empty-plan semantics; not a general adversarial detector',
        interpretation='Rule agreement is by construction, not independent detector validation; LLM decisions are compared to this finite handwritten specification.',
        unit='completed intermediate-result checks; budget-aborted/unreached checks are not silently classified as negatives',
        decisions=len(data),results=json.loads(summary.reset_index().to_json(orient='records'))),indent=2)+'\n')
    print(f'{len(data)} completed checks adjudicated; CSV decisions and FP/miss summaries saved to {root}')


if __name__=='__main__':
    main()
