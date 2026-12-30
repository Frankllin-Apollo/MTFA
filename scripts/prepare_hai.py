"""Prepare HAI 21.03 raw CSV files into the leak-free `prepared_v1` format used by MTFA.

Protocol (`hai21.03-disjoint-v1`):
1. Read official HAI 21.03 test recordings (`test1.csv`..`test5.csv`, or `.csv.gz`),
   extract the 79 sensor channels (excluding `time` and `attack*`) and binary `attack` labels.
2. Read official training recordings (`train1.csv`..`train3.csv`, or `.csv.gz`) and remove
   every training row whose timestamp overlaps with any test recording (43,202 rows in
   `train1.csv`, leaving 878,401 disjoint training samples).
3. Partition the retained contiguous training segments chronologically into 80% optimization
   and 20% validation at `win_size` boundaries (702,700 optimization rows across 3 segments
   and 175,701 validation rows in 1 segment for `win_size=100`).
4. Save float32 feature arrays, int8 test label arrays, and `manifest.json`.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


TRAIN_STEMS = ('train1', 'train2', 'train3')
TEST_STEMS = ('test1', 'test2', 'test3', 'test4', 'test5')


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _resolve_csv(raw_dir: Path, stem: str) -> Path:
    for suffix in ('.csv', '.csv.gz'):
        candidate = raw_dir / f'{stem}{suffix}'
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f'Missing HAI 21.03 file {stem}.csv (or {stem}.csv.gz) in {raw_dir}'
    )


def _format_iso(ts: str) -> str:
    return str(ts).strip().replace(' ', 'T')


def _contiguous_runs(mask: np.ndarray):
    """Yield (start, stop) slices for contiguous True runs in a 1D boolean mask."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return
    breaks = np.where(np.diff(idx) > 1)[0] + 1
    for run in np.split(idx, breaks):
        yield int(run[0]), int(run[-1]) + 1


def prepare_hai(raw_dir: Path, output_dir: Path, win_size: int = 100, train_fraction: float = 0.8):
    if win_size <= 0:
        raise ValueError(f'win_size must be positive, got {win_size}')
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f'train_fraction must be in (0, 1), got {train_fraction}')

    output_dir.mkdir(parents=True, exist_ok=True)
    source_sha256 = {}
    feature_cols = None
    test_timestamps = set()
    test_entries = []

    # 1. Process official test recordings and collect all test timestamps
    for stem in TEST_STEMS:
        csv_path = _resolve_csv(raw_dir, stem)
        source_sha256[csv_path.name] = _sha256(csv_path)
        df = pd.read_csv(csv_path)
        if 'time' not in df.columns or 'attack' not in df.columns:
            raise ValueError(f'{csv_path} must contain `time` and `attack` columns')

        cols = [c for c in df.columns if c != 'time' and not c.startswith('attack')]
        if feature_cols is None:
            feature_cols = cols
        elif cols != feature_cols:
            raise ValueError(f'Feature column mismatch in {csv_path}')

        times = df['time'].astype(str).str.strip().tolist()
        test_timestamps.update(times)

        data = df[feature_cols].to_numpy(dtype=np.float32, copy=True)
        labels = (df['attack'].to_numpy() > 0).astype(np.int8)

        data_name = f'test_{stem}.npy'
        label_name = f'test_{stem}_label.npy'
        np.save(output_dir / data_name, data)
        np.save(output_dir / label_name, labels)

        test_entries.append({
            'data': data_name,
            'rows': int(len(data)),
            'first_timestamp': _format_iso(times[0]),
            'last_timestamp': _format_iso(times[-1]),
            'labels': label_name,
        })

    # 2. Process official training recordings and remove timestamps overlapping with test
    kept_runs = []
    removed_train_rows = {}
    for stem in TRAIN_STEMS:
        csv_path = _resolve_csv(raw_dir, stem)
        source_sha256[csv_path.name] = _sha256(csv_path)
        df = pd.read_csv(csv_path)
        if 'time' not in df.columns:
            raise ValueError(f'{csv_path} must contain a `time` column')

        cols = [c for c in df.columns if c != 'time' and not c.startswith('attack')]
        if cols != feature_cols:
            raise ValueError(f'Feature column mismatch in {csv_path}')

        times = df['time'].astype(str).str.strip().to_numpy()
        keep_mask = np.fromiter((t not in test_timestamps for t in times), dtype=bool, count=len(times))
        removed_train_rows[csv_path.name] = int(len(times) - int(keep_mask.sum()))

        values = df[feature_cols].to_numpy(dtype=np.float32, copy=False)
        for run_idx, (start, stop) in enumerate(_contiguous_runs(keep_mask)):
            kept_runs.append((
                f'{stem}_{run_idx}',
                values[start:stop].copy(),
                times[start:stop].tolist(),
            ))

    # 3. Chronological 80/20 split rounded down to a multiple of win_size
    retained_train_rows = sum(len(arr) for _, arr, _ in kept_runs)
    opt_target = (int(retained_train_rows * train_fraction) // win_size) * win_size
    if opt_target < win_size or retained_train_rows - opt_target < win_size:
        raise ValueError(
            f'Cannot split {retained_train_rows} retained rows with win_size={win_size}'
        )

    train_entries = []
    valid_entries = []
    opt_remaining = opt_target

    for run_id, arr, times in kept_runs:
        n = len(arr)
        if opt_remaining >= n:
            name = f'train_{run_id}.npy'
            np.save(output_dir / name, arr)
            train_entries.append({
                'data': name,
                'rows': int(n),
                'first_timestamp': _format_iso(times[0]),
                'last_timestamp': _format_iso(times[-1]),
            })
            opt_remaining -= n
        elif opt_remaining > 0:
            tr_arr, tr_times = arr[:opt_remaining], times[:opt_remaining]
            va_arr, va_times = arr[opt_remaining:], times[opt_remaining:]
            tr_name = f'train_{run_id}.npy'
            va_name = f'valid_{run_id}.npy'
            np.save(output_dir / tr_name, tr_arr)
            np.save(output_dir / va_name, va_arr)
            train_entries.append({
                'data': tr_name,
                'rows': int(len(tr_arr)),
                'first_timestamp': _format_iso(tr_times[0]),
                'last_timestamp': _format_iso(tr_times[-1]),
            })
            valid_entries.append({
                'data': va_name,
                'rows': int(len(va_arr)),
                'first_timestamp': _format_iso(va_times[0]),
                'last_timestamp': _format_iso(va_times[-1]),
            })
            opt_remaining = 0
        else:
            va_name = f'valid_{run_id}.npy'
            np.save(output_dir / va_name, arr)
            valid_entries.append({
                'data': va_name,
                'rows': int(n),
                'first_timestamp': _format_iso(times[0]),
                'last_timestamp': _format_iso(times[-1]),
            })

    opt_rows = sum(e['rows'] for e in train_entries)
    val_rows = sum(e['rows'] for e in valid_entries)

    manifest = {
        'protocol': 'hai21.03-disjoint-v1',
        'win_size': int(win_size),
        'source_sha256': source_sha256,
        'train': train_entries,
        'valid': valid_entries,
        'test': test_entries,
        'removed_train_rows': removed_train_rows,
        'train_fraction': float(train_fraction),
        'features': feature_cols,
        'channels': int(len(feature_cols)),
        'retained_train_rows': int(retained_train_rows),
        'optimization_rows': int(opt_rows),
        'validation_rows': int(val_rows),
    }
    manifest_path = output_dir / 'manifest.json'
    with manifest_path.open('w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')

    total_removed = sum(removed_train_rows.values())
    print(
        f'Prepared HAI 21.03 in {output_dir}: '
        f'removed={total_removed} overlapping train rows, '
        f'retained={retained_train_rows} (opt={opt_rows} across {len(train_entries)} segs, '
        f'valid={val_rows} across {len(valid_entries)} segs), '
        f'test={sum(e["rows"] for e in test_entries)} across {len(test_entries)} segs, '
        f'channels={len(feature_cols)}.'
    )


def main():
    parser = argparse.ArgumentParser(
        description='Prepare HAI 21.03 raw CSVs into leak-free prepared_v1 arrays.'
    )
    parser.add_argument(
        '--raw_dir',
        type=str,
        default='./dataset/HAI/21.03',
        help='Directory containing HAI 21.03 train1..3.csv and test1..5.csv (or .csv.gz)',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./dataset/HAI/prepared_v1',
        help='Output directory for prepared .npy segments and manifest.json',
    )
    parser.add_argument('--win_size', type=int, default=100)
    parser.add_argument('--train_fraction', type=float, default=0.8)
    args = parser.parse_args()
    prepare_hai(
        raw_dir=Path(args.raw_dir),
        output_dir=Path(args.output_dir),
        win_size=args.win_size,
        train_fraction=args.train_fraction,
    )


if __name__ == '__main__':
    main()
