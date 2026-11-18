"""Validate and bundle complete Phase 2 traces and exact generation sources."""
import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

import pandas as pd


def source_bundle(root, meta, fallback):
    target=root/'source.tar.gz'
    sources=meta.get('source_sha256',{})
    if target.exists():
        with tarfile.open(target) as archive:
            for name,h in sources.items():
                assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==h,(root,name,'source hash')
        return
    content={}
    for name,h in sources.items():
        path=Path(name)
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==h:
            content[name]=path.read_bytes()
        else:
            for candidate in fallback:
                with tarfile.open(candidate) as archive:
                    try:value=archive.extractfile(name).read()
                    except KeyError:continue
                    if hashlib.sha256(value).hexdigest()==h:
                        content[name]=value;break
            if name not in content:raise ValueError(f'{root}: generation source unavailable: {name}')
    import io
    with tarfile.open(target,'w:gz') as archive:
        for name,value in content.items():
            info=tarfile.TarInfo(name);info.size=len(value);info.mtime=0
            archive.addfile(info,io.BytesIO(value))


def package(directory, fallback=()):
    root=Path(directory)
    meta=json.loads((root/'meta.json').read_text())
    source_bundle(root,meta,fallback)
    if (root/'runs.csv').exists():
        if meta.get('status')!='complete':raise ValueError(f'{root}: run is incomplete')
        d=pd.read_csv(root/'runs.csv')
        clean=pd.read_csv(root/'clean.csv')
        assert len(d)==meta['n_runs'] and len(clean)==meta['n_clean']
        assert d.metric_version.astype(str).eq('2.0').all()
        for field,cap in [('llm_calls','total_llm_budget'),('node_evaluations','total_stage_budget')]:
            configured=pd.to_numeric(d[cap],errors='coerce')
            assert (d.loc[configured.notna(),field]<=configured.dropna()).all(),(root,cap)
        if meta.get('no_cache'):
            assert d.cache_hits.eq(0).all() and clean.cache_hits.eq(0).all(),'uncached data contain cache hits'
        expected=len(d)+len(clean)
    else:
        d=None
        expected=meta['n_samples']
    files=sorted((root/'traces').glob('*.jsonl.gz'))
    assert len(files)==expected,(root,len(files),expected)
    index=[]
    for path in files:
        events=[json.loads(line) for line in gzip.decompress(path.read_bytes()).decode().splitlines()]
        end=events[-1]
        assert end['type'] in ('metrics','clean_outcome','state_case_result'),(path,end['type'])
        entry={k:end.get(k) for k in ['task_id','shape','seed','fault_id','detection','method',
                                     'total_stage_budget','total_llm_budget','case','repeat']}
        entry.update(trace=path.name,kind=end['type'],events=len(events),bytes=path.stat().st_size,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if end['type']=='metrics':
            match=d
            for key in ['task_id','shape','seed','fault_id','detection','method']:
                match=match[match[key]==end[key]]
            assert len(match)==1,(path,'missing/ambiguous CSV row')
            row=match.iloc[0]
            for key in ['success','strict_recovered','llm_calls','tokens','recomputed_stages',
                        'retained_valid_stages','budget_exhausted']:
                assert row[key]==end[key],(path,key,'CSV/trace mismatch')
        index.append(entry)
    pd.DataFrame(index).to_csv(root/'trace_index.csv',index=False)
    with tarfile.open(root/'traces.tar.gz','w:gz') as archive:
        for path in files:archive.add(path,arcname='traces/'+path.name)
    with tarfile.open(root/'traces.tar.gz') as archive:
        assert len(archive.getmembers())==expected
    (root/'validation.json').write_text(json.dumps(dict(traces=expected,complete=True,
        csv_trace_consistency=True,source_hashes_verified=True,
        zero_cache_hits_verified=bool(meta.get('no_cache')),total_budgets_verified=d is not None,
        archive_sha256=hashlib.sha256((root/'traces.tar.gz').read_bytes()).hexdigest()),indent=2)+'\n')
    print(f'{root}: {expected} traces/source hashes/budgets validated and archived',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories',nargs='+')
    p.add_argument('--source-fallback',nargs='*',default=[])
    args=p.parse_args()
    for directory in args.directories:package(directory,args.source_fallback)
