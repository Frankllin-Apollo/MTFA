"""Aggregate multi-seed MTFA test_metrics.json outputs into Mean +/- Std tables.

Standard deviations use population std (ddof=0) over the evaluated random seeds,
matching Supplementary Tables S1-S2. Missing seeds, non-finite metrics, mismatched
seed/dataset metadata, duplicate checkpoint weights (by state_dict SHA-256 or path),
or mixed model/training/evaluation configurations across seeds raise an error by default.
"""

import argparse
import json
import os
import sys

import numpy as np


DEFAULT_DATASETS = ['SWaT', 'SMD', 'PSM', 'HAI', 'MSL', 'SWAN']
DEFAULT_SEEDS = [2027, 2028, 2029, 2030, 2031]

PER_RUN_IGNORED_KEYS = {'seed', 'epoch', 'best_val_loss'}


def _canonical_dataset(name):
    return 'SWAN' if name in ('SWAN', 'NIPS_TS_Swan') else name


def _strip_per_run_keys(cfg):
    if not isinstance(cfg, dict):
        return None
    return {k: v for k, v in cfg.items() if k not in PER_RUN_IGNORED_KEYS}


def _config_signature(data):
    model_cfg = _strip_per_run_keys(data.get('model_config'))
    train_cfg = _strip_per_run_keys(data.get('train_config'))
    eval_cfg = _strip_per_run_keys(data.get('eval_config'))
    if model_cfg is None and train_cfg is None and eval_cfg is None:
        return None
    return (
        json.dumps(model_cfg or {}, sort_keys=True),
        json.dumps(train_cfg or {}, sort_keys=True),
        json.dumps(eval_cfg or {}, sort_keys=True),
    )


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
    parser.add_argument(
        '--allow_mixed_configs',
        action='store_true',
        help='Allow aggregating runs whose recorded model/train/eval configs differ',
    )
    args = parser.parse_args()

    rows = []
    missing = []
    provenance_errors = []

    for ds in args.datasets:
        vrs, vps = [], []
        expected_ds = _canonical_dataset(ds)
        ref_sig = None
        ref_seed = None
        seen_ckpts = {}
        seen_hashes = {}

        for seed in args.seeds:
            path = os.path.join(args.save_path, f'seed{seed}', ds, 'test_metrics.json')
            if not os.path.isfile(path):
                missing.append(f'{ds} seed{seed} (file not found: {path})')
                continue
            with open(path, encoding='utf-8') as f:
                data = json.load(f)

            # Verify dataset / seed identity recorded inside test_metrics.json
            rec_ds = data.get('canonical_dataset') or data.get('dataset')
            if rec_ds is not None and _canonical_dataset(rec_ds) != expected_ds:
                provenance_errors.append(
                    f'{path}: recorded dataset={rec_ds!r} does not match expected {ds!r}'
                )
            rec_seed = data.get('seed')
            if rec_seed is not None and int(rec_seed) != int(seed):
                provenance_errors.append(
                    f'{path}: recorded seed={rec_seed!r} does not match expected {seed}'
                )
            ckpt_seed = data.get('checkpoint_seed')
            if ckpt_seed is not None and int(ckpt_seed) != int(seed):
                provenance_errors.append(
                    f'{path}: checkpoint_seed={ckpt_seed!r} does not match expected {seed}'
                )

            # Guard against duplicate model weights across seeds (by tensor SHA-256 and by path)
            state_hash = data.get('state_dict_sha256')
            if state_hash is not None:
                if state_hash in seen_hashes:
                    provenance_errors.append(
                        f'{ds}: seed{seed} and seed{seen_hashes[state_hash]} share identical '
                        f'model weights (state_dict_sha256={state_hash[:12]}...)'
                    )
                else:
                    seen_hashes[state_hash] = seed

            ckpt_path = data.get('checkpoint_path')
            if ckpt_path is not None:
                norm_ckpt = os.path.normpath(ckpt_path)
                if norm_ckpt in seen_ckpts:
                    provenance_errors.append(
                        f'{ds}: seed{seed} and seed{seen_ckpts[norm_ckpt]} evaluated '
                        f'the same checkpoint path ({norm_ckpt})'
                    )
                else:
                    seen_ckpts[norm_ckpt] = seed

            # Verify consistent model/train/eval configuration across seeds of a dataset
            sig = _config_signature(data)
            if not args.allow_mixed_configs:
                if ref_seed is None:
                    ref_sig = sig
                    ref_seed = seed
                elif sig != ref_sig:
                    provenance_errors.append(
                        f'{ds}: configuration mismatch between seed{ref_seed} and seed{seed}'
                    )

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

    if provenance_errors:
        details = '\n  - '.join(provenance_errors)
        print(
            f'[Error] Result provenance validation failed ({len(provenance_errors)} issues):\n'
            f'  - {details}',
            file=sys.stderr,
        )
        sys.exit(1)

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
