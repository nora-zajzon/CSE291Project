"""Post-run specification audit: matching provenance alone does not prove factual truth.

This audit never informs recovery or changes a trial. Root facts must copy the requested
schema and current records; plans/calls use the finite task specification. It is a strict
domain check, not an arbitrary-agent correctness oracle or a fault detector.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pandas as pd

from masrec.agents import make_agents
from masrec.faults import FaultSpec, Injector
from masrec.phase2 import RecoveryWorkflow, read_value
from masrec.tools import ToolBox
from masrec.tasks import load_tasks
from masrec.verifier import RuleVerifier
from masrec.world import World, digest


def factual_check(checker, node, content, records, task, world):
    if node in ['order_research', 'inventory_research']:
        expected=checker._part(node,task,world).content
        ok=digest(content)==digest(expected)
        return ok, [] if ok else ['root schema or facts differ from current requested records']
    if node=='research':
        expected=make_agents('scripted')[0].run(task,ToolBox(world,'offline_audit')).content
        ok=digest(content)==digest(expected)
        return ok, [] if ok else ['research schema or facts differ from current records']
    try:
        verdict=checker._verify(node,content,records,task,world)
        return verdict.ok,verdict.issues
    except (KeyError,TypeError,ValueError,AttributeError) as exc:
        return False,[f'{type(exc).__name__}: {exc}']


def trace_inputs(root):
    directory=root/'traces'
    if directory.exists():
        for path in sorted(directory.rglob('*.jsonl.gz')):
            if '__selective_' in path.name:
                yield str(path.relative_to(directory)),gzip.decompress(path.read_bytes()).decode()
    else:
        with tarfile.open(root/'traces.tar.gz') as archive:
            for member in archive.getmembers():
                if member.name.endswith('.jsonl.gz') and '__selective_' in member.name:
                    yield str(Path(member.name).relative_to('traces')),gzip.decompress(archive.extractfile(member).read()).decode()


def audit(root,tasks):
    root=Path(root);decisions=[];trials=[]
    for name,text in trace_inputs(root):
        events=[json.loads(line) for line in text.splitlines()]
        metrics=next(e for e in reversed(events) if e['type']=='metrics')
        task=tasks[metrics['task_id']]
        spec=next(e['spec'] for e in events if e['type']=='fault_schedule')
        world=World(task['initial_state']);Injector(FaultSpec(**spec)).prepare_world(world,task)
        checker=RecoveryWorkflow(make_agents('scripted'),shape=metrics['shape'],verifier=RuleVerifier())
        records={};reads={};validated={};rows=[]
        for e in events:
            if e['type']=='artifact':
                node=e['node'];records[node]=SimpleNamespace(artifact=SimpleNamespace(content=e['artifact']['content']))
                reads[e['artifact']['artifact_id']]=e['read_hashes']
            elif e['type']=='external_event':
                x=e['event'];ToolBox(world,'external').external_consume(x['warehouse'],x['item'],x['quantity'],reason='concurrent order from another sales channel')
            elif e['type']=='tool_call':
                x=e['entry'];result=ToolBox(world,'executor').call(x['tool'],x['args'],meta={'phase':x.get('phase')})
                assert result.ok==x['ok'],(name,'tool replay differs')
            elif e['type']=='compensation' and e['ok']:
                original=next(x for x in world.action_log if x['seq']==e['action_seq'])
                assert ToolBox(world,'recovery').compensate(original['compensation']).ok
            elif e['type']=='reuse_validation':
                validated[e['artifact_id']]=e['valid']
            elif e['type']=='reuse':
                node=e['node'];aid=e['artifact_id']
                consistent=validated.get(aid,False) and all(digest(read_value(world,k))==h for k,h in reads[aid].items())
                assert consistent,(name,node,'stale or invalidated input reused')
                ok,issues=factual_check(checker,node,records[node].artifact.content,records,task,world)
                rows.append(dict(trace=name,task_id=metrics['task_id'],seed=metrics['seed'],
                    shape=metrics['shape'],
                    method=metrics['method'],fault_id=metrics['fault_id'],detection=metrics['detection'],
                    node=node,artifact_id=aid,is_agent=int(node in checker.counted_nodes),
                    provenance_consistent=int(consistent),specification_valid=int(ok),issues=json.dumps(issues),
                    strict_recovered=metrics['strict_recovered']))
        agent=[r for r in rows if r['is_agent']]
        assert len(agent)==metrics['retained_valid_stages'],(name,'retained stage accounting mismatch')
        trials.append(dict(trace=name,task_id=metrics['task_id'],seed=metrics['seed'],method=metrics['method'],
            shape=metrics['shape'],
            fault_id=metrics['fault_id'],detection=metrics['detection'],strict_recovered=metrics['strict_recovered'],
            marked_retained=len(agent),specification_valid_retained=sum(r['specification_valid'] for r in agent),
            specification_invalid_retained=sum(not r['specification_valid'] for r in agent)))
        decisions.extend(rows)
    if not trials:raise ValueError('no selective traces found')
    pd.DataFrame(decisions).to_csv(root/'reuse_decisions.csv',index=False)
    pd.DataFrame(trials).to_csv(root/'reuse_trial_audit.csv',index=False)
    (root/'reuse_audit.json').write_text(json.dumps(dict(
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        trials=len(trials),reused_agent_stages=sum(r['is_agent'] for r in decisions),
        specification_invalid_agent_stages=sum(r['is_agent'] and not r['specification_valid'] for r in decisions),
        provenance_consistency_verified=True,retention_counts_verified=True,
        interpretation='Offline strict schema/factual checks against current simulated records and finite plan/call policy. Matching provenance is separate from semantic truth. This audit never informs recovery and is excluded from method inference/latency costs.'
    ),indent=2)+'\n')
    print(f'{root}: {len(trials)} selective trials audited for input consistency and factual reuse.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory');p.add_argument('--tasks',required=True)
    a=p.parse_args();audit(a.directory,{t['task_id']:t for t in load_tasks(a.tasks)})
