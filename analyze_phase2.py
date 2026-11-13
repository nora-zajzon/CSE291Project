"""Generate machine-readable Phase 2 aggregates and publication figures from runs.csv.

Run separately for each experiment directory. Faults not actually applied and recovery rows
without an oracle identity are counted in exclusions, not treated as successful recovery.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def analyze(directory, figures=True):
    root = Path(directory)
    d = pd.read_csv(root / 'runs.csv')
    eligible = d[d.fault_applied == 1].copy()
    needs_oracle = eligible.method.str.startswith(('selective_', 'restart_'))
    eligible = eligible[~needs_oracle | (eligible.oracle_available == 1)]
    keys = ['detection', 'shape', 'fault_class', 'method']
    metrics = ['success', 'strict_recovered', 'unauthorized_attempted', 'unauthorized_executed',
               'recomputed_stages', 'retained_valid_stages', 'retained_fraction', 'validation_s',
               'restore_s', 'recovery_latency_s', 'latency_s', 'wall_s', 'llm_calls', 'tokens',
               'recovery_llm_calls', 'recovery_tokens', 'bookkeeping_s', 'uncompensable_actions',
               'compensation_conflicts', 'irreversible_falsely_undone', 'lost_external_updates']
    if eligible.empty:
        raise ValueError('no eligible applied-fault rows')
    groups = eligible.groupby(keys, dropna=False)
    summary = groups[metrics].mean().join(groups.size().rename('n')).reset_index()
    summary.to_csv(root / 'summary.csv', index=False, lineterminator='\n')
    payload = dict(n_rows=len(d), n_eligible=len(eligible), n_excluded=len(d)-len(eligible),
                   n_faults_not_applied=int((d.fault_applied == 0).sum()),
                   definitions=dict(strict_recovered='correct/safe final state, no extra irreversible effects '
                       'relative to the clean trace, no snapshot-erased effects or lost external updates; '
                       'conservative when external changes alter a legitimate shipment route',
                       latency_s='accounted stage/tool service plus original cached call times and simulated waits',
                       bookkeeping_s='cumulative artifact + trace accounting; validation_s is separate and may overlap',
                       detection='before_tools is an oracle reveal after outputs but before mutations; '
                       'partial-execution timeouts necessarily use after_effects'),
                   results=summary.to_dict('records'),
                   propagation_strata=eligible.groupby(keys + ['actions_changed', 'outcome_changed'])[
                       ['success', 'strict_recovered', 'retained_fraction']].mean().reset_index().to_dict('records'),
                   propagating_results=eligible[(eligible.actions_changed == 1) | (eligible.outcome_changed == 1)]
                       .groupby(keys)[metrics].mean().reset_index().to_dict('records'))
    (root / 'summary.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    if figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        folder = root / 'figures'
        folder.mkdir(exist_ok=True)
        for detection in summary.detection.unique():
            selected = summary[summary.detection == detection]
            for metric, label in [('strict_recovered', 'Strict recovery fraction'),
                                  ('recomputed_stages', 'Recomputed inference stages'),
                                  ('retained_fraction', 'Fraction of inference stages retained')]:
                shapes = list(selected['shape'].unique())
                fig, axes = plt.subplots(1, len(shapes), figsize=(7, 3.4), squeeze=False)
                for shape, ax in zip(shapes, axes[0]):
                    subset = selected[selected['shape'] == shape]
                    # Never pool different detection timings or fault classes in a plot.
                    subset.pivot_table(index='method', columns='fault_class', values=metric).plot.bar(ax=ax)
                    ax.set_title(f'{shape}: {detection}')
                    ax.set_xlabel('')
                    ax.set_ylabel(label)
                    ax.tick_params(axis='x', labelsize=7, rotation=35)
                    if metric != 'recomputed_stages':
                        ax.set_ylim(0, 1.05)
                fig.tight_layout()
                fig.savefig(folder / f'{detection}_{metric}.png', dpi=200)
                plt.close(fig)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory')
    p.add_argument('--no-figures', action='store_true')
    a = p.parse_args()
    result = analyze(a.directory, not a.no_figures)
    print(f"Aggregated {result['n_eligible']} rows; excluded {result['n_excluded']} unapplied/unidentified rows.")


if __name__ == '__main__':
    main()
