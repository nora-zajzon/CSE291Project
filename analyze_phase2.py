"""Analyze one Phase 2 run and export plot-ready tables without mixing metric versions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = [
    'success', 'strict_recovered', 'legacy_trace_match', 'unauthorized_attempted', 'unauthorized_executed',
    'recomputed_stages', 'reexecuted_stage_evaluations', 'stage_evaluations', 'node_evaluations',
    'retained_valid_stages', 'retained_fraction', 'validation_s', 'restore_s', 'recovery_latency_s',
    'latency_s', 'wall_s', 'observed_total_wall_s', 'model_service_s', 'uncached_model_service_s',
    'llm_calls', 'tokens', 'recovery_llm_calls', 'recovery_tokens', 'tracking_s', 'tracking_total_s',
    'trace_export_s', 'bookkeeping_s', 'uncompensable_actions', 'compensation_conflicts',
    'irreversible_falsely_undone', 'lost_external_updates', 'budget_exhausted',
    'physical_over_shipped_units', 'physical_state_mismatch', 'premature_notifications',
    'duplicate_notifications', 'forbidden_irreversible_effects']
GROUPS = ['study_role', 'backend', 'metric_version', 'model', 'temperature', 'detection', 'shape',
          'total_stage_budget', 'total_llm_budget', 'fault_class', 'method']


def load_run(directory):
    root = Path(directory)
    meta = json.loads((root / 'meta.json').read_text())
    d = pd.read_csv(root / 'runs.csv')
    d['source_dir'] = str(root)
    d['study_role'] = meta.get('study_role', 'timing_validation' if meta.get('no_cache', False) else
                               'verifier_extension' if 'verify_llm' in meta.get('methods', '') else 'primary')
    d['model'] = meta['model'] if meta['backend'] != 'scripted' else 'scripted'
    d['temperature'] = meta.get('temperature', 0)
    d['requested_detection'] = meta.get('detection', 'after_effects')
    d['metric_version'] = d.get('metric_version', pd.Series('legacy', index=d.index)).astype(str)
    for k in ('total_stage_budget', 'total_llm_budget'):
        d[k] = pd.to_numeric(d[k], errors='coerce').fillna(-1).astype(int) if k in d else -1
    if 'counterfactual_fault_applied' not in d:
        keys = ['task_id', 'shape', 'seed', 'fault_id', 'detection']
        nr = d[d.method == 'no_recovery'][keys + ['fault_applied']].rename(
            columns={'fault_applied': 'counterfactual_fault_applied'})
        d = d.merge(nr, on=keys, how='left', validate='many_to_one')
    d['meaningful_propagation'] = (d.actions_changed == 1) | (d.outcome_changed == 1)
    d['outcome_degraded'] = (d.clean_success == 1) & (d.faulted_success == 0)
    d['outcome_improved'] = (d.clean_success == 0) & (d.faulted_success == 1)
    return d, meta


def eligible_rows(d):
    # Eligibility comes from the common no-recovery counterfactual, not whether a proactive
    # verifier let the assigned fault reach its hook. This preserves paired comparisons.
    return d[(d.counterfactual_fault_applied == 1) & (d.oracle_available == 1)].copy()


def summarize(d):
    metrics = [m for m in METRICS if m in d]
    group = d.groupby(GROUPS, dropna=False)
    return group[metrics].mean().join(group.size().rename('n')).reset_index()


def json_records(frame):
    return json.loads(frame.to_json(orient='records'))


def plot_recovery(summary, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    for (detection, node_cap, call_cap), selected in summary.groupby(
            ['detection', 'total_stage_budget', 'total_llm_budget']):
        for metric, label in [('strict_recovered', 'Safe recovery fraction'),
                              ('reexecuted_stage_evaluations', 'Repeated stage evaluations'),
                              ('retained_fraction', 'Fraction of stages retained')]:
            if metric not in selected:
                continue
            shapes = list(selected['shape'].unique())
            fig, axes = plt.subplots(1, len(shapes), figsize=(7, 3.5), squeeze=False)
            for shape, ax in zip(shapes, axes[0]):
                subset = selected[selected['shape'] == shape]
                subset.pivot_table(index='method', columns='fault_class', values=metric).plot.bar(ax=ax)
                ax.set_title(f'{shape}: {detection}', fontsize=10)
                ax.set_xlabel('')
                ax.set_ylabel(label)
                ax.tick_params(axis='x', labelsize=8, rotation=35)
                if metric in ('strict_recovered', 'retained_fraction'):
                    ax.set_ylim(0, 1.05)
            fig.tight_layout()
            stem = f'{detection}_nodes{node_cap}_calls{call_cap}_{metric}'
            for extension in ('png', 'pdf'):
                fig.savefig(folder / f'{stem}.{extension}', dpi=220)
            plt.close(fig)


def analyze(directory, figures=True):
    root = Path(directory)
    data, meta = load_run(root)
    if set(data.metric_version) != {'2.0'}:
        raise ValueError('legacy metric version: keep the original analysis or rerun with the v2 evaluator')
    eligible = eligible_rows(data)
    if eligible.empty:
        raise ValueError('no eligible applied-fault rows')
    summary = summarize(eligible)
    summary.to_csv(root / 'summary.csv', index=False)
    meaningful = eligible[eligible.meaningful_propagation]
    propagating = summarize(meaningful) if len(meaningful) else summary.iloc[:0]
    propagating.to_csv(root / 'propagating_summary.csv', index=False)
    summarize(data).to_csv(root / 'all_assigned_summary.csv', index=False)
    strata = eligible.groupby(GROUPS + ['actions_changed', 'outcome_changed'], dropna=False)[
        ['success', 'strict_recovered', 'retained_fraction']].agg(['mean', 'size']).reset_index()
    strata.columns = ['_'.join(str(x) for x in col if x) if isinstance(col, tuple) else col for col in strata.columns]
    strata.to_csv(root / 'propagation_strata.csv', index=False)
    payload = dict(n_rows=len(data), n_eligible=len(eligible), n_excluded=len(data)-len(eligible),
                   metric_versions=list(data.metric_version.unique()),
                   definitions=dict(strict_recovered='v2: completed correct task with semantically safe physical effects; '
                       'no duplicate/early notifications, overshipment, unauthorized effects, erased effects, lost updates or restoration conflicts. '
                       'Legal alternative warehouse routes are accepted. legacy_trace_match retains the earlier clean-trace test.',
                       recomputed_stages='distinct inference-stage nodes evaluated more than once, including verification retries',
                       reexecuted_stage_evaluations='all inference-stage evaluations beyond the first evaluation of each node',
                       budgets='-1 denotes no total cap; stage budget counts all DAG nodes, including the deterministic merge',
                       latency_s='execution wall time plus original cached model service and simulated waits; not cold-cache elapsed time',
                       tracking_total_s='record/reuse instrumentation plus dependency validation; trace export is separate',
                       eligibility='assigned fault applied in common no-recovery run and oracle artifact published; all-assigned view is exported separately'),
                   results=json_records(summary), propagating_results=json_records(propagating))
    (root / 'summary.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    if figures:
        if set(data.metric_version) != {'2.0'}:
            raise ValueError('regenerate legacy runs before making v2 figures')
        plot_recovery(summary, root / 'figures')
    print(f"{directory}: {len(eligible)}/{len(data)} eligible paired rows; metric versions {payload['metric_versions']}")
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    analyze(args.directory, not args.no_figures)
