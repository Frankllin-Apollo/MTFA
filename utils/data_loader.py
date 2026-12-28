"""Dataset loaders with leak-free chronological 80/20 train/validation splits.

Supported benchmarks (six datasets):
    SMD, MSL, SWaT, PSM, HAI, SWAN (directory: NIPS_TS_Swan).
"""

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader


TRAIN_FRACTION = 0.8


def _split_at_window_boundary(length, win_size):
    split = int(length * TRAIN_FRACTION)
    split -= split % win_size
    if split < win_size or length - split < win_size:
        raise ValueError(f'Cannot split sequence of length {length} with win_size={win_size}')
    return split


class _SplitWindowView:
    """Lightweight view over a single split (train / valid / test) without duplicating data."""

    def __init__(self, data, labels, win_size, step, mode, channels, dataset_name):
        self.data = data
        self.labels = labels
        self.win_size = win_size
        self.step = step
        self.mode = mode
        self.channels = channels
        self.dataset_name = dataset_name
        self.evaluation_segment_ends = np.array([len(self) * win_size], dtype=np.int64)

    def __len__(self):
        if len(self.data) < self.win_size:
            return 0
        return (len(self.data) - self.win_size) // self.step + 1

    def __getitem__(self, index):
        start = index * self.step
        stop = start + self.win_size
        window = np.float32(self.data[start:stop])
        if self.mode == 'test':
            labels = np.float32(self.labels[start:stop])
        else:
            labels = np.zeros(self.win_size, dtype=np.float32)
        return window, labels


def _load_and_scale_single_series(train_data, test_data, test_labels, win_size, dataset_name):
    train_data = np.asarray(train_data)
    test_data = np.asarray(test_data)
    test_labels = np.asarray(test_labels).reshape(-1)
    if len(test_data) != len(test_labels):
        raise ValueError(
            f'{dataset_name}: test points ({len(test_data)}) and '
            f'labels ({len(test_labels)}) differ'
        )
    split = _split_at_window_boundary(len(train_data), win_size)
    raw_train = train_data[:split]
    raw_valid = train_data[split:]

    scaler = StandardScaler()
    scaler.fit(raw_train)
    train_scaled = scaler.transform(raw_train).astype(np.float32, copy=False)
    valid_scaled = scaler.transform(raw_valid).astype(np.float32, copy=False)
    test_scaled = scaler.transform(test_data).astype(np.float32, copy=False)
    channels = int(train_data.shape[1])
    return train_scaled, valid_scaled, test_scaled, test_labels, channels


def _read_benchmark_arrays(dataset_dir, dataset):
    if dataset in ('SMD', 'MSL', 'SWaT', 'SWAN', 'NIPS_TS_Swan'):
        prefix = 'NIPS_TS_Swan' if dataset in ('SWAN', 'NIPS_TS_Swan') else dataset
        train = np.load(os.path.join(dataset_dir, f'{prefix}_train.npy'))
        test = np.load(os.path.join(dataset_dir, f'{prefix}_test.npy'))
        labels = np.load(os.path.join(dataset_dir, f'{prefix}_test_label.npy'))
        return train, test, labels, prefix
    if dataset == 'PSM':
        train = pd.read_csv(os.path.join(dataset_dir, 'train.csv')).values[:, 1:]
        test = pd.read_csv(os.path.join(dataset_dir, 'test.csv')).values[:, 1:]
        labels = pd.read_csv(os.path.join(dataset_dir, 'test_label.csv')).values[:, 1:]
        return np.nan_to_num(train), np.nan_to_num(test), labels, 'PSM'
    raise ValueError(f'Unsupported single-series dataset: {dataset}')


@lru_cache(maxsize=2)
def _hai_scaler(manifest_path, manifest_text):
    manifest = json.loads(manifest_text)
    scaler = StandardScaler()
    directory = os.path.dirname(manifest_path)
    for entry in manifest['train']:
        data = np.load(os.path.join(directory, entry['data']), mmap_mode='r')
        for start in range(0, len(data), 8192):
            scaler.partial_fit(data[start:start + 8192])
    return scaler


class HAISegLoader:
    """Multi-segment HAI loader respecting independent recording boundaries."""

    def __init__(self, data_path, win_size=100, step=100, mode='train'):
        if step != win_size:
            raise ValueError('HAI loader requires non-overlapping windows (step == win_size)')
        self.mode = mode
        self.win_size = win_size
        self.step = step

        manifest_path = os.path.join(data_path, 'prepared_v1', 'manifest.json')
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f'HAI prepared_v1 manifest not found at {manifest_path}. '
                'See README.md for preparing dataset/HAI/prepared_v1/.'
            )
        with open(manifest_path, encoding='utf-8') as stream:
            manifest_text = stream.read()
        self.manifest = json.loads(manifest_text)
        directory = os.path.dirname(manifest_path)
        self.scaler = _hai_scaler(manifest_path, manifest_text)

        part = 'valid' if mode in ('valid', 'val', 'validation') else mode
        if part not in ('train', 'valid', 'test'):
            raise ValueError(f'Unknown loader mode: {mode}')

        self.segments, self.labels, counts = [], [], []
        for entry in self.manifest[part]:
            data = np.load(os.path.join(directory, entry['data']), mmap_mode='r')
            labels = (
                np.load(os.path.join(directory, entry['labels']), mmap_mode='r')
                if part == 'test'
                else None
            )
            count = len(data) // win_size
            if count > 0:
                self.segments.append(data)
                self.labels.append(labels)
                counts.append(count)

        self.window_ends = np.cumsum(counts)
        self.evaluation_segment_ends = (self.window_ends * win_size).astype(np.int64)
        self.channels = int(self.manifest['channels'])
        print(
            f'HAI ({part}): {len(self)} windows across {len(counts)} segments, '
            f'channels={self.channels}'
        )

    def __len__(self):
        return int(self.window_ends[-1]) if len(self.window_ends) else 0

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        seg_idx = int(np.searchsorted(self.window_ends, index, side='right'))
        offset = int(self.window_ends[seg_idx - 1]) if seg_idx > 0 else 0
        start = (index - offset) * self.win_size
        stop = start + self.win_size
        window = self.scaler.transform(self.segments[seg_idx][start:stop]).astype(np.float32)
        if self.labels[seg_idx] is not None:
            labels = np.asarray(self.labels[seg_idx][start:stop], dtype=np.float32)
        else:
            labels = np.zeros(self.win_size, dtype=np.float32)
        return window, labels


_SUBDIRS = {
    'SMD': 'SMD',
    'MSL': 'MSL',
    'SWaT': 'SWaT',
    'PSM': 'PSM',
    'HAI': 'HAI',
    'SWAN': 'NIPS_TS_Swan',
    'NIPS_TS_Swan': 'NIPS_TS_Swan',
}


def get_loaders(data_path, batch_size, win_size=100, step=100, dataset='SMD'):
    """Build (train_loader, valid_loader, test_loader) with a single disk read and scaling."""
    if dataset not in _SUBDIRS:
        raise ValueError(
            f'Unknown dataset: {dataset}. Supported: SMD, MSL, SWaT, PSM, HAI, SWAN'
        )
    dataset_dir = os.path.join(data_path, _SUBDIRS[dataset])

    if dataset == 'HAI':
        train_ds = HAISegLoader(dataset_dir, win_size=win_size, step=step, mode='train')
        valid_ds = HAISegLoader(dataset_dir, win_size=win_size, step=step, mode='valid')
        test_ds = HAISegLoader(dataset_dir, win_size=win_size, step=step, mode='test')
    else:
        tr_raw, te_raw, te_lbl, name = _read_benchmark_arrays(dataset_dir, dataset)
        tr_s, val_s, te_s, lbl, ch = _load_and_scale_single_series(
            tr_raw, te_raw, te_lbl, win_size, name
        )
        train_ds = _SplitWindowView(tr_s, None, win_size, step, 'train', ch, name)
        valid_ds = _SplitWindowView(val_s, None, win_size, step, 'valid', ch, name)
        test_ds = _SplitWindowView(te_s, lbl, win_size, step, 'test', ch, name)
        print(
            f'{name}: train={len(tr_s)} ({len(train_ds)} win), '
            f'valid={len(val_s)} ({len(valid_ds)} win), '
            f'test={len(te_s)} ({len(test_ds)} win), channels={ch}'
        )

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0),
    )


def get_loader_segment(data_path, batch_size, win_size=100, step=100, mode='train', dataset='SMD'):
    """Return a single split DataLoader for convenience."""
    train_loader, valid_loader, test_loader = get_loaders(
        data_path, batch_size=batch_size, win_size=win_size, step=step, dataset=dataset
    )
    if mode == 'train':
        return train_loader
    if mode in ('valid', 'val', 'validation'):
        return valid_loader
    if mode == 'test':
        return test_loader
    raise ValueError(f'Unknown loader mode: {mode}')
