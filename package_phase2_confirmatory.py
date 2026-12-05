"""Validate and archive the completed frozen evaluation, including nested startup traces."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from datetime import datetime

import pandas as pd

from package_phase2_results import package
from run_phase2_confirmatory import ROOT, STUDY, RESULTS, check_frozen, sha, timing_plan


def startup_archive(protocol,initial=False):
    root = RESULTS / ('startup_timing_initial' if initial else 'startup_timing')
    meta = json.loads((root / 'meta.json').read_text())
    assert meta['status'] == 'complete'
    rows = pd.read_csv(root / 'samples.csv')
    plan = timing_plan(protocol)
    quality_runtime=json.loads((RESULTS/'runtime.json').read_text())
    assert len(rows) == len(plan) == 36
    assert len(rows.drop_duplicates(['task_id', 'seed', 'method', 'start_state'])) == 36
    assert rows.cache_hits.eq(0).all()
    traces = []
    profiles = []
    index = []
    for sequence, trial in enumerate(plan):
        match = rows
        for field, value in trial.items():
            match = match[match[field] == value]
        assert len(match) == 1
        row = match.iloc[0]
        label = f"{sequence:03d}_{trial['task_id']}_s{trial['seed']}_{trial['method']}_{trial['start_state']}"
        profile_path = root / (label + '_requests.json')
        profile = json.loads(profile_path.read_text())
        assert profile['trial'] == trial
        assert profile['runtime']['version']['version'] == protocol['ollama_version']
        assert profile['runtime']['model']['digest'] == protocol['model_digest']
        assert profile['runtime']['binary_sha256'] == quality_runtime['binary_sha256'], 'Ollama binary drift'
        assert profile['runtime']['python'] == protocol['runtime']['python'], 'Python drift'
        assert profile['initial']['models'] == []
        assert bool(profile['resident_before_trial']['models']) == (trial['start_state'] == 'resident_warm')
        assert len(profile['requests']) == row.llm_calls <= 12
        assert row.node_evaluations <= 12
        if not initial:
            assert abs(row.startup_to_completed_trial_s-row.setup_wall_s-row.whole_trial_wall_s)<.1
            assert abs(row.clock_gap_s-(row.startup_to_completed_trial_s-row.startup_to_completed_trial_active_s))<.1
            assert row.clock_gap_detected==int(abs(row.clock_gap_s)>2)
            for request in profile['requests']:
                utc_elapsed=(datetime.fromisoformat(request['end_utc'])-
                             datetime.fromisoformat(request['start_utc'])).total_seconds()
                assert abs(utc_elapsed-request['observed_wall_s'])<.1, 'request UTC mismatch'
                assert abs(request['clock_gap_s']-(request['observed_wall_s']-request['observed_active_s']))<.1
        assert sum(not r['ok'] for r in profile['requests']) == row.request_errors
        paths = list((root / 'traces' / label).glob('*.jsonl.gz'))
        assert len(paths) == 1
        path = paths[0]
        events = [json.loads(line) for line in gzip.decompress(path.read_bytes()).decode().splitlines()]
        end = events[-1]
        assert end['type'] == 'metrics'
        for field in ['task_id', 'seed', 'method', 'strict_recovered', 'success', 'llm_calls',
                      'tokens', 'recomputed_stages', 'retained_valid_stages', 'budget_exhausted']:
            assert row[field] == end[field], (label, field, 'CSV/trace mismatch')
        index.append(dict(trial=label, trace=str(path.relative_to(root)),
                          requests=profile_path.name, trace_sha256=sha(path),
                          requests_sha256=sha(profile_path), request_count=len(profile['requests'])))
        traces.append(path)
        profiles.append(profile_path)
    pd.DataFrame(index).to_csv(root / 'trace_index.csv', index=False)
    archives = {}
    for name, paths in [('traces.tar.gz', traces), ('requests.tar.gz', profiles)]:
        with tarfile.open(root / name, 'w:gz') as archive:
            for path in paths:
                archive.add(path, arcname=str(path.relative_to(root)))
        with tarfile.open(root / name) as archive:
            assert len(archive.getmembers()) == 36
        archives[name] = sha(root / name)
    (root / 'validation.json').write_text(json.dumps(dict(
        complete=True, trials=36, paired_start_states_verified=True, zero_response_cache_hits=True,
        fresh_server_residency_verified=True, actual_request_accounting_verified=True,
        csv_trace_consistency=True, total_budgets_verified=True, archives=archives), indent=2) + '\n')
    validation=json.loads((root/'validation.json').read_text())
    validation.update(measurement_scope='initial active-clock pilot' if initial else 'corrective UTC wall-clock replication',
                      wall_clock_verified=bool(not initial and rows.clock_gap_detected.eq(0).all()))
    (root/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print('Startup trials: all 36 traces, request profiles, start states and budgets verified.', flush=True)


def main():
    protocol = json.loads((STUDY / 'protocol.json').read_text())
    check_frozen(protocol)
    # Never package a partial matrix as a completed evaluation.
    for job in protocol['jobs']:
        root = ROOT / job['argv'][job['argv'].index('--out') + 1]
        assert json.loads((root / 'meta.json').read_text())['status'] == 'complete', root
    assert json.loads((RESULTS / 'startup_timing/meta.json').read_text())['status'] == 'complete'
    for job in protocol['jobs']:
        root = ROOT / job['argv'][job['argv'].index('--out') + 1]
        package(root)
        subprocess.run([sys.executable, str(ROOT / 'audit_phase2_verification.py'), str(root),
                        '--tasks', str(STUDY / 'tasks.json')], check=True, cwd=ROOT)
        subprocess.run([sys.executable, str(ROOT / 'audit_phase2_reuse.py'), str(root),
                        '--tasks', str(STUDY / 'tasks.json')], check=True, cwd=ROOT)
    startup_archive(protocol)
    if (RESULTS/'startup_timing_initial').exists():
        startup_archive(protocol,initial=True)
    subprocess.run([sys.executable, str(ROOT / 'audit_phase2_verification.py'),
                    str(RESULTS / 'startup_timing'), '--tasks', str(STUDY / 'tasks.json')],
                   check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(ROOT / 'audit_phase2_reuse.py'),
                    str(RESULTS / 'startup_timing'), '--tasks', str(STUDY / 'tasks.json')],
                   check=True, cwd=ROOT)
    with tarfile.open(RESULTS / 'server_logs.tar.gz', 'w:gz') as archive:
        for folder in ['server_logs_initial','server_logs']:
            for path in sorted((RESULTS/folder).glob('*.log')):
                archive.add(path,arcname=folder+'/'+path.name)
    cache = ROOT / 'cache/phase2_confirmatory_qwen7b.jsonl'
    responses = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
    assert len({r['key'] for r in responses}) == len(responses)
    (RESULTS / 'quality_responses.jsonl.gz').write_bytes(gzip.compress(cache.read_bytes(), mtime=0))
    (RESULTS / 'quality_generation_cost.json').write_text(json.dumps(dict(
        successfully_recorded_unique_responses=len(responses),
        backend_reported_prompt_tokens=sum(r['pt'] for r in responses),
        backend_reported_completion_tokens=sum(r['ct'] for r in responses),
        successful_response_wall_s=sum(r['lat'] for r in responses),
        scope='Entire quality-study cache, including comparison diagnostics and clean references; not per-method logical costs.',
        exclusions='Startup trials are uncached and recorded separately. The canceled infrastructure request has unknown token/time cost; these are successful-response totals, not all-attempt totals.',
        cache_archive_sha256=sha(RESULTS / 'quality_responses.jsonl.gz')
    ), indent=2) + '\n')
    analysis_sources=['analyze_phase2.py','analyze_phase2_confirmatory.py','package_phase2_results.py',
        'package_phase2_confirmatory.py','audit_phase2_verification.py','audit_phase2_reuse.py',
        'report/generate_report_data.py','report/confirmatory_report_data.py',
        'report/final_report.tex','report/references.bib']
    with tarfile.open(RESULTS/'analysis_source.tar.gz','w:gz') as archive:
        for name in analysis_sources:archive.add(ROOT/name,arcname=name)
    (RESULTS / 'archive_manifest.json').write_text(json.dumps(dict(
        protocol_sha256=sha(STUDY / 'protocol.json'),
        archives={str(p.relative_to(RESULTS)): sha(p) for p in sorted(RESULTS.rglob('*.tar.gz'))},
        caveat='An interruption is retained in the ledger. Archive completeness does not imply every task succeeded.'
    ), indent=2) + '\n')


if __name__ == '__main__':
    main()
