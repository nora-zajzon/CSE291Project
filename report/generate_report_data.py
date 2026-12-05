"""Derive report numbers and table rows from the committed experiment artifacts.

Run from any directory with the project's Python environment. This does not run
models, change experiments, or treat repeated condition rows as independent tasks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report' / 'generated'
DATA = 'results/phase2_writeup_v2/data/'
SOURCES: dict[str, str] = {}
METHODS = ['no_recovery', 'restart_snapshot', 'restart_compensate',
           'selective_versions', 'selective_values', 'verify_rule']
LABELS = dict(no_recovery='No recovery', restart_snapshot='Snapshot restart',
              restart_compensate='Compensation restart', selective_versions='Selective (versions)',
              selective_values='Selective (values)', verify_rule='Verify rules', verify_llm='Verify LLM')


def read(name: str) -> bytes:
    value = (ROOT / name).read_bytes()
    SOURCES[name] = hashlib.sha256(value).hexdigest()
    return value


def csv(name: str) -> pd.DataFrame:
    import io
    return pd.read_csv(io.BytesIO(read(name)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = csv(DATA + 'applied_cases.csv')
    assert set(d.metric_version.astype(str)) == {'2.0'}
    assigned = csv(DATA + 'runs.csv')
    raw = csv(DATA + 'all_source_rows.csv')
    primary = d[(d.backend == 'ollama') & (d.study_role == 'primary')]
    cold = d[d.study_role == 'timing_validation']
    assert cold.cache_hits.eq(0).all()
    summary = primary.groupby(['detection', 'total_llm_budget', 'method']).agg(
        n=('task_id', 'size'), safe=('strict_recovered', 'mean'),
        db=('success', 'mean'), calls=('llm_calls', 'mean'), tokens=('tokens', 'mean'),
        retained=('retained_valid_stages', 'mean'), repeated=('reexecuted_stage_evaluations', 'mean'))
    summary.to_csv(OUT / 'primary_summary.csv')
    seeds = primary.groupby(['detection', 'total_llm_budget', 'seed', 'method'])[
        ['strict_recovered', 'llm_calls', 'tokens']].mean()
    seeds.to_csv(OUT / 'seed_summary.csv')
    p = primary[primary.meaningful_propagation]
    propagating = p.groupby(['detection', 'total_llm_budget', 'method']).agg(
        n=('task_id', 'size'), safe=('strict_recovered', 'mean'),
        calls=('llm_calls', 'mean'), tokens=('tokens', 'mean'))
    propagating.to_csv(OUT / 'propagating_summary.csv')
    stage = primary[(primary.detection == 'before_tools') & (primary.total_llm_budget == 12)]
    stage.groupby(['fault_stage', 'method'])[
        ['retained_valid_stages', 'llm_calls', 'reexecuted_stage_evaluations']].mean().to_csv(OUT / 'stage_reuse.csv')
    timing = cold.groupby('method').agg(n=('task_id', 'size'), safe=('strict_recovered', 'mean'),
        calls=('llm_calls', 'mean'), mean_s=('observed_total_wall_s', 'mean'),
        min_s=('observed_total_wall_s', 'min'), max_s=('observed_total_wall_s', 'max'))
    timing.to_csv(OUT / 'uncached_timing.csv')
    overhead = csv(DATA + 'overhead_pairs.csv')
    quantiles = overhead.groupby(['shape', 'scale']).overhead_s.quantile([.25, .5, .75]).unstack() * 1000
    quantiles.columns = ['q25_ms', 'median_ms', 'q75_ms']
    quantiles.to_csv(OUT / 'provenance_overhead.csv')
    states = csv(DATA + 'state_case_samples.csv')
    states.groupby('case')[['safe_handling', 'task_correctness', 'recovery_wall_s']].agg(
        ['mean', 'size']).to_csv(OUT / 'state_summary.csv')
    verification = csv(DATA + 'verification_audit.csv')
    verification.to_csv(OUT / 'verification_audit.csv', index=False)
    p1 = pd.concat([csv('results/qwen7b/runs.csv'), csv('results/qwen7b_adv/runs.csv')], ignore_index=True)
    clean = p1[p1.condition == 'clean']
    assert len(clean) == 25

    macros: dict[str, str] = {}
    def number(name: str, value, digits=0):
        macros[name] = f'{value:,.{digits}f}'
    def percent(name: str, value, digits=1):
        macros[name] = f'{100 * value:.{digits}f}\\%'

    number('SourceRows', len(raw)); number('UniqueRows', len(assigned))
    number('PrimaryRows', len(assigned[(assigned.backend == 'ollama') & (assigned.study_role == 'primary')]))
    number('ScriptedRows', len(assigned[assigned.backend == 'scripted']))
    number('PhaseOneRows', len(p1)); percent('PhaseOneClean', clean.success.mean(), 0)
    for timing_name, timing_id in [('Early', 'before_tools'), ('Late', 'after_effects')]:
        for cap in [12, 6]:
            for short, method in [('Selective', 'selective_values'), ('Restart', 'restart_compensate'),
                                  ('Snapshot', 'restart_snapshot'), ('Rule', 'verify_rule')]:
                row = summary.loc[(timing_id, cap, method)]
                prefix = timing_name + ('Twelve' if cap == 12 else 'Six') + short
                percent(prefix + 'Safe', row.safe); percent(prefix + 'DB', row.db)
                number(prefix + 'Calls', row.calls, 2); number(prefix + 'Tokens', row.tokens, 1)
                number(prefix + 'Retained', row.retained, 2)
                number(prefix + 'Repeated', row.repeated, 2)
            number(timing_name + ('Twelve' if cap == 12 else 'Six') + 'N', summary.loc[(timing_id, cap, 'selective_values'), 'n'])
    sel = summary.loc[('before_tools', 12, 'selective_values')]
    base = summary.loc[('before_tools', 12, 'restart_compensate')]
    percent('EarlyCallSaving', 1 - sel.calls / base.calls)
    percent('EarlyTokenSaving', 1 - sel.tokens / base.tokens)
    percent('EarlyRepeatedSaving', 1 - sel.repeated / base.repeated, 0)
    for timing_name, timing_id in [('Early', 'before_tools'), ('Late', 'after_effects')]:
        sel = propagating.loc[(timing_id, 12, 'selective_values')]
        base = propagating.loc[(timing_id, 12, 'restart_compensate')]
        number(timing_name + 'PropagatingN', sel.n)
        percent(timing_name + 'PropagatingSafe', sel.safe)
        percent(timing_name + 'PropagatingCallSaving', 1 - sel.calls / base.calls)
        percent(timing_name + 'PropagatingTokenSaving', 1 - sel.tokens / base.tokens)
    percent('EarlySixPropagatingSelectiveSafe', propagating.loc[('before_tools', 6, 'selective_values'), 'safe'])
    for method, short in [('selective_values', 'Selective'), ('restart_compensate', 'Restart'),
                          ('verify_rule', 'Rule'), ('verify_llm', 'LLM')]:
        row = timing.loc[method]
        for column, suffix in [('mean_s', 'Mean'), ('min_s', 'Min'), ('max_s', 'Max')]:
            number('Timing' + short + suffix, row[column], 2)
    percent('TimingMeanSaving', 1 - timing.loc['selective_values', 'mean_s'] / timing.loc['restart_compensate', 'mean_s'])
    for scale, word in [(1, 'One'), (100, 'Hundred')]:
        row = quantiles.loc[('branched', scale)]
        for col, suffix in [('q25_ms', 'Lower'), ('median_ms', 'Median'), ('q75_ms', 'Upper')]:
            number('Overhead' + word + suffix, row[col], 3)
    for method, word in [('selective_values', 'Selective'), ('restart_compensate', 'Restart')]:
        values = seeds.loc[('after_effects', 6)].xs(method, level='method').strict_recovered
        percent('LateSix' + word + 'SeedMin', values.min())
        percent('LateSix' + word + 'SeedMax', values.max())
    early_tokens = seeds.loc[('before_tools', 12)].xs('selective_values', level='method').tokens
    number('EarlySelectiveTokenSeedMin', early_tokens.min(), 1)
    number('EarlySelectiveTokenSeedMax', early_tokens.max(), 1)
    number('OverheadPairs', len(overhead)); number('StateCases', len(states))
    assert states.safe_handling.eq(1).all()
    (OUT / 'metrics.tex').write_text('% Generated by report/generate_report_data.py; do not edit numbers here.\n' +
        '\n'.join('\\newcommand{\\' + name + '}{' + value + '}' for name, value in macros.items()) + '\n')

    lines = []
    row_end = ' ' + chr(92) * 2  # LaTeX row terminator.
    for method in METHODS:
        early = summary.loc[('before_tools', 12, method)]
        late = summary.loc[('after_effects', 12, method)]
        lines.append(f'{LABELS[method]} & {early.safe*100:.1f} & {early.calls:.2f} & {early.tokens:.0f} '
                     f'& {late.safe*100:.1f} & {late.calls:.2f} & {late.tokens:.0f}' + row_end)
    header = r'''\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Early recovery} & \multicolumn{3}{c}{Late recovery}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & Safe (\%) & Calls & Tokens & Safe (\%) & Calls & Tokens\\
\midrule
'''
    (OUT / 'primary_table.tex').write_text(header + '\n'.join(lines) + '\n' +
                                         r'\bottomrule' + '\n' + r'\end{tabular*}' + '\n')
    lines = []
    for method in METHODS:
        early = summary.loc[('before_tools', 6, method)]
        late = summary.loc[('after_effects', 6, method)]
        lines.append(f'{LABELS[method]} & {early.safe*100:.1f} & {late.safe*100:.1f}' + row_end)
    header = r'''\begin{tabular}{@{}lrr@{}}
\toprule Method & Early & Late\\\midrule
'''
    (OUT / 'budget_table.tex').write_text(header + '\n'.join(lines) + '\n' +
                                        r'\bottomrule' + '\n' + r'\end{tabular}' + '\n')
    from confirmatory_report_data import augment
    extra_figures=augment(ROOT,read)
    for name in ['report/final_report.tex', 'report/references.bib',
                 'results/phase2_v2_llm_late_c12/meta.json',
                 'results/phase2_v2_llm_uncached/meta.json',
                 'results/phase2_writeup_v2/environment.json',
                 'results/phase2_writeup_v2/case_studies.json',
                 'results/taubench_llm_grounded/meta_faults.json',
                 'results/taubench_llm_grounded/runtime.json']:
        read(name)
    figures = ['ollama_primary_after_effects_n12_c12_strict_recovered',
               'ollama_primary_before_tools_branched_accidental_budget', 'provenance_overhead']
    for name in figures:
        read('results/phase2_writeup_v2/figures/' + name + '.pdf')
    version = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    (OUT / 'report_sources.json').write_text(json.dumps(dict(
        git_head_at_generation=version, source_sha256=SOURCES,
        version_scope='HEAD is the base at generation; exact hashes identify included source/data, including uncommitted authorized changes.',
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        units='Paired task/fault/seed/configuration cases, not independent task samples.',
        caveat='Development evidence is separate from a frozen within-family instance holdout. Process-cold timing retains OS file/kernel caches; no machine-cold or unseen-family claim.'
    ), indent=2) + '\n')
    bundle = ROOT / 'output' / 'pdf' / 'final_report_source.zip'
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ['final_report.tex', 'references.bib']:
            archive.write(ROOT / 'report' / name, name)
        for source in sorted(OUT.iterdir()):
            if source.is_file():
                archive.write(source, 'generated/' + source.name)
        for name in figures:
            archive.write(ROOT / 'results/phase2_writeup_v2/figures' / (name + '.pdf'), 'figures/' + name + '.pdf')
        for source,name in extra_figures:
            archive.write(source,name)
    print(f'Generated report tables, metrics and evidence hashes in {OUT}')


if __name__ == '__main__':
    main()
