"""Aggregate multi-seed MTFA test_metrics.json outputs into Mean +/- Std tables.

Standard deviations use population std (ddof=0) over the evaluated random seeds,
matching Supplementary Tables S1-S2. Missing seeds or primary metrics raise an
error by default to prevent mixing incomplete runs into averages.
"""

import argparse
import json
import os
import sys

import numpy as np


DEFAULT_DATASETS = ['SWaT', 'SMD', 'PSM', 'HAI', 'MSL', 'SWAN']
DEFAULT_SEEDS = [2027, 2028, 2029, 2030, 2031]


def main():
    parser = argparse.ArgumentParser(description='Summarize multi-seed MTFA benchmark results')
    parser.add_argument('--save_path', type=str, default='./checkpoints')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        '--allow_incomplete',
        action='store_true',
        help='Allow summarizing when some requested seeds or metrics are missing',
    )
    args = parser.parse_args()

    rows = []
    missing = []
    for ds in args.datasets:
        vrs, vps = [], []
        for seed in args.seeds:
            path = os.path.join(args.save_path, f'seed{seed}', ds, 'test_metrics.json')
            if not os.path.isfile(path):
                missing.append(f'{ds} seed{seed} (file not found: {path})')
                continue
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
            metrics = data.get('metrics', {})
            if 'VUS_ROC' not in metrics or 'VUS_PR' not in metrics:
                missing.append(f'{ds} seed{seed} (missing VUS_ROC/VUS_PR in {path})')
                continue
            vr_val, vp_val = float(metrics['VUS_ROC']), float(metrics['VUS_PR'])
            if not (np.isfinite(vr_val) and np.isfinite(vp_val)):
                missing.append(f'{ds} seed{seed} (non-finite VUS_ROC/VUS_PR in {path})')
                continue
            vrs.append(vr_val * 100.0)
            vps.append(vp_val * 100.0)
        rows.append((ds, vrs, vps))

    if missing and not args.allow_incomplete:
        details = '\n  - '.join(missing)
        print(
            f'[Error] Incomplete multi-seed results ({len(missing)} missing entries):\n  - {details}\n'
            'Re-run missing jobs or pass --allow_incomplete to view partial summaries.',
            file=sys.stderr,
        )
        sys.exit(1)

    print(f'MTFA Multi-Seed Summary (seeds={args.seeds}, ddof=0, %)')
    print('-' * 78)
    print(f'{"Dataset":14s} | {"Seeds":7s} | {"VUS-ROC (Mean+/-Std)":22s} | {"VUS-PR (Mean+/-Std)":22s}')
    print('-' * 78)

    avg_vr, avg_vp = [], []
    n_expected = len(args.seeds)
    for ds, vrs, vps in rows:
        if not vrs:
            print(f'{ds:14s} | {f"0/{n_expected}":7s} | {"N/A":22s} | {"N/A":22s}')
            continue
        vr_m, vr_s = float(np.mean(vrs)), float(np.std(vrs, ddof=0))
        vp_m, vp_s = float(np.mean(vps)), float(np.std(vps, ddof=0))
        avg_vr.append(vr_m)
        avg_vp.append(vp_m)
        print(
            f'{ds:14s} | {f"{len(vrs)}/{n_expected}":7s} | '
            f'{vr_m:6.2f} +/- {vr_s:4.2f}        | {vp_m:6.2f} +/- {vp_s:4.2f}'
        )

    print('-' * 78)
    if avg_vr:
        label = f'Avg ({len(avg_vr)} ds)'
        print(
            f'{label:14s} | {"---":7s} | {np.mean(avg_vr):6.2f}                | {np.mean(avg_vp):6.2f}'
        )


if __name__ == '__main__':
    main()
