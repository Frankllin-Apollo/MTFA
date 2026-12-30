import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from model import MTFA, js_divergence
from utils import (
    EarlyStopping,
    check_metric_dependencies,
    evaluate_scores,
    get_loaders,
    mkdir,
)


MODEL_CONFIG_KEYS = (
    'dataset',
    'win_size',
    'input_c',
    'output_c',
    'd_model',
    'n_heads',
    'e_layers',
    'd_ff',
    'small_kernel',
    'large_kernel',
    'n_bands',
    'band_size',
    'freq_d_model',
    'freq_intra_heads',
    'freq_inter_heads',
    'freq_e_layers',
    'freq_d_ff',
)

EVAL_CONFIG_KEYS = (
    'lambda_js',
    'temp',
    'anomaly_ratio',
    'vus_buffer',
    'vus_thre',
    'lr',
    'num_epochs',
    'batch_size',
    'accumulation_steps',
)


def canonical_dataset_name(name):
    return 'SWAN' if name in ('SWAN', 'NIPS_TS_Swan') else name


def remap_checkpoint_keys(state_dict):
    """Map released MTFA checkpoint parameter names to the refactored module hierarchy."""
    mapped = {}
    for key, value in state_dict.items():
        new_key = key
        new_key = new_key.replace('lfam.', 'lfma.')
        new_key = new_key.replace('tokenConv.', 'token_conv.')
        new_key = new_key.replace('mtm_local_conv.', 'mtm_conv.')
        new_key = new_key.replace('mtm_conv.small.', 'mtm_conv.small_conv.')
        new_key = new_key.replace('mtm_conv.large.', 'mtm_conv.large_conv.')
        new_key = new_key.replace('encoder.attn_layers.', 'encoder.layers.')
        mapped[new_key] = value
    return mapped


class Trainer:
    """Training and leak-free evaluation driver for MTFA."""

    def __init__(self, config):
        self.__dict__.update(config)
        self.device = torch.device(self.device if torch.cuda.is_available() else 'cpu')
        self.train_loader, self.valid_loader, self.test_loader = get_loaders(
            self.data_path,
            batch_size=self.batch_size,
            win_size=self.win_size,
            step=self.win_size,
            dataset=self.dataset,
        )

        channels = getattr(self.train_loader.dataset, 'channels', self.input_c)
        if self.input_c != channels or self.output_c != channels:
            raise ValueError(f'{self.dataset} requires input_c=output_c={channels}')

        self.save_dir = os.path.join(self.model_save_path, f'seed{self.seed}', self.dataset)
        self.mse_loss = nn.MSELoss(reduction='mean')
        self._build_model()

    def _model_config(self):
        cfg = {key: getattr(self, key) for key in MODEL_CONFIG_KEYS}
        cfg['dataset'] = canonical_dataset_name(cfg['dataset'])
        return cfg

    def _eval_config(self):
        return {key: getattr(self, key) for key in EVAL_CONFIG_KEYS}

    def _validate_checkpoint_config(self, saved_cfg, source_label):
        expected = self._model_config()
        mismatches = []
        for key, exp_val in expected.items():
            if key not in saved_cfg:
                continue
            got_val = saved_cfg[key]
            if key == 'dataset':
                got_val = canonical_dataset_name(got_val)
            if got_val != exp_val:
                mismatches.append(f'{key}: checkpoint={got_val!r} vs current={exp_val!r}')
        if mismatches:
            raise ValueError(
                f'Checkpoint configuration mismatch ({source_label}): '
                + '; '.join(mismatches)
            )

    def _build_model(self):
        self.model = MTFA(
            win_size=self.win_size,
            enc_in=self.input_c,
            c_out=self.output_c,
            d_model=self.d_model,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            d_ff=self.d_ff,
            dropout=self.dropout,
            small_kernel=self.small_kernel,
            large_kernel=self.large_kernel,
            n_bands=self.n_bands,
            band_size=self.band_size,
            freq_d_model=self.freq_d_model,
            freq_intra_heads=self.freq_intra_heads,
            freq_inter_heads=self.freq_inter_heads,
            freq_e_layers=self.freq_e_layers,
            freq_d_ff=self.freq_d_ff,
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.95)

    def cal_loss(self, outputs, target):
        """Dual-branch reconstruction loss plus symmetric cross-view JS alignment."""
        rec_mtm, rec_fcm, attn_mtm, attn_fcm = outputs
        loss_mtm = self.mse_loss(rec_mtm, target)
        loss_fcm = self.mse_loss(rec_fcm, target)
        j_align = sum(js_divergence(p, q).mean() for p, q in zip(attn_mtm, attn_fcm))
        total = loss_mtm + loss_fcm + self.lambda_js * j_align
        return total, j_align

    def cal_base_score(self, outputs, target):
        """Pointwise multiplicative core: e_i^m * e_i^f * d_i."""
        rec_mtm, rec_fcm, attn_mtm, attn_fcm = outputs
        e_m = ((rec_mtm - target) ** 2).mean(dim=-1)
        e_f = ((rec_fcm - target) ** 2).mean(dim=-1)
        d_i = sum(js_divergence(p, q) * self.temp for p, q in zip(attn_mtm, attn_fcm))
        return e_m * e_f * d_i

    def _collect_scores(self, loader):
        """Collect base scores and dual-axis spectral interaction discrepancies (d^I, d^E)."""
        bases, d_intra_list, d_inter_list, labels_list = [], [], [], []
        lfma = self.model.lfma
        n_layers = len(lfma.layers)

        with torch.no_grad():
            for data, labels in loader:
                data = data.float().to(self.device)
                outputs = self.model(data)
                rec_mtm = outputs[0]
                base = self.cal_base_score(outputs, data)
                win_len = data.shape[1]
                bases.append(base.cpu().numpy())

                # Dual-axis spectral interaction consistency between X and \hat{X}_m
                intra_x = [ly._last_intra_out for ly in lfma.layers]
                inter_x = [ly._last_inter_out for ly in lfma.layers]
                _ = lfma(rec_mtm)

                d_intra_t = sum(
                    ((a - ly._last_intra_out) ** 2).mean(dim=(1, 2, 3, 4))
                    for a, ly in zip(intra_x, lfma.layers)
                ) / n_layers
                d_inter_t = sum(
                    ((a - ly._last_inter_out) ** 2).mean(dim=(1, 2, 3, 4))
                    for a, ly in zip(inter_x, lfma.layers)
                ) / n_layers
                d_intra = d_intra_t.cpu().numpy()[:, None]
                d_inter = d_inter_t.cpu().numpy()[:, None]
                d_intra_list.append(np.repeat(d_intra, win_len, axis=1))
                d_inter_list.append(np.repeat(d_inter, win_len, axis=1))
                labels_list.append(labels.numpy() if hasattr(labels, 'numpy') else np.asarray(labels))

        return (
            np.concatenate(bases, axis=0).reshape(-1),
            np.concatenate(d_intra_list, axis=0).reshape(-1),
            np.concatenate(d_inter_list, axis=0).reshape(-1),
            np.concatenate(labels_list, axis=0).reshape(-1),
        )

    @staticmethod
    def _combine_dual_spec(base, d_intra, d_inter, mean_intra, mean_inter):
        """Unified raw score: r_i = base * (1 + 0.5 * (d^I / m^I + d^E / m^E))."""
        factor = 1.0 + 0.5 * (d_intra / mean_intra + d_inter / mean_inter)
        return base * factor

    def validate(self):
        self.model.eval()
        loss_sum, count = 0.0, 0
        with torch.no_grad():
            for data, _ in self.valid_loader:
                data = data.float().to(self.device)
                loss, _ = self.cal_loss(self.model(data), data)
                loss_sum += loss.item() * len(data)
                count += len(data)
        if count == 0:
            raise ValueError('Validation loader is empty')
        return loss_sum / count

    def train(self):
        print('====================== TRAIN MODE ======================')
        mkdir(self.save_dir)
        # Clear stale outputs from previous runs in the same save directory
        for stale_name in ('checkpoint.pth', 'scores.npz', 'test_metrics.json'):
            stale_path = os.path.join(self.save_dir, stale_name)
            if os.path.isfile(stale_path):
                os.remove(stale_path)

        early_stopping = EarlyStopping(patience=self.patience, verbose=True)

        cfg_dump = {
            k: v
            for k, v in vars(self).items()
            if isinstance(v, (int, float, str, bool))
        }
        with open(os.path.join(self.save_dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(cfg_dump, f, indent=2, sort_keys=True)

        accum = max(int(self.accumulation_steps), 1)
        for epoch in range(self.num_epochs):
            self.model.train()
            loss_sum, js_sum, count = 0.0, 0.0, 0
            total_batches = len(self.train_loader)
            total_samples = len(self.train_loader.dataset)

            for batch_idx, (data, _) in enumerate(tqdm(self.train_loader, desc=f'Epoch {epoch + 1}')):
                if batch_idx % accum == 0:
                    self.optimizer.zero_grad()
                    group_batches = min(accum, total_batches - batch_idx)
                    group_samples = min(
                        group_batches * self.batch_size,
                        total_samples - batch_idx * self.batch_size,
                    )
                data = data.float().to(self.device)
                loss, j_align = self.cal_loss(self.model(data), data)
                (loss * (len(data) / group_samples)).backward()

                if (batch_idx + 1) % accum == 0 or (batch_idx + 1) == total_batches:
                    self.optimizer.step()

                loss_sum += loss.item() * len(data)
                js_sum += j_align.item() * len(data)
                count += len(data)

            self.scheduler.step()
            train_loss = loss_sum / count
            js_mean = js_sum / count
            val_loss = self.validate()
            print(
                f'Epoch {epoch + 1:02d} | Train Loss: {train_loss:.5f} | '
                f'J_align: {js_mean:.6f} | Val Loss: {val_loss:.5f}'
            )
            early_stopping(val_loss, self.model, self.save_dir, model_config=self._model_config())
            if early_stopping.early_stop:
                print('Early stopping triggered.')
                break

    def test(self):
        print('====================== TEST MODE ======================')
        check_metric_dependencies(
            require_all_metrics=getattr(self, 'require_all_metrics', False)
        )
        mkdir(self.save_dir)
        ckpt_path = getattr(self, 'checkpoint_path', None) or os.path.join(
            self.save_dir, 'checkpoint.pth'
        )
        raw_state = torch.load(ckpt_path, map_location=self.device)
        saved_cfg = None
        cfg_source = ckpt_path
        if isinstance(raw_state, dict) and 'state_dict' in raw_state:
            saved_cfg = raw_state.get('model_config') or raw_state.get('config')
            raw_state = raw_state['state_dict']
        if saved_cfg is None:
            sibling_cfg = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), 'config.json')
            if os.path.isfile(sibling_cfg):
                with open(sibling_cfg, encoding='utf-8') as f:
                    saved_cfg = json.load(f)
                cfg_source = sibling_cfg
        if isinstance(saved_cfg, dict):
            self._validate_checkpoint_config(saved_cfg, cfg_source)
        else:
            print(
                f'[Warning] No model_config found for {ckpt_path}; '
                'validating tensor shapes via strict state_dict loading only.'
            )
        self.model.load_state_dict(remap_checkpoint_keys(raw_state), strict=True)
        self.model.eval()

        # 1. Compute validation DualSpec normalization statistics & quantile threshold
        v_base, v_intra, v_inter, _ = self._collect_scores(self.valid_loader)
        mean_intra = max(float(v_intra.mean()), 1e-12)
        mean_inter = max(float(v_inter.mean()), 1e-12)
        val_scores = self._combine_dual_spec(v_base, v_intra, v_inter, mean_intra, mean_inter)
        threshold = float(np.percentile(val_scores, 100.0 - self.anomaly_ratio))

        # 2. Score test set and save raw score cache for reproducible re-evaluation
        t_base, t_intra, t_inter, gt = self._collect_scores(self.test_loader)
        test_scores = self._combine_dual_spec(t_base, t_intra, t_inter, mean_intra, mean_inter)
        segment_ends = getattr(self.test_loader.dataset, 'evaluation_segment_ends', None)
        ends_arr = (
            np.asarray([len(gt)], dtype=np.int64)
            if segment_ends is None
            else np.asarray(segment_ends, dtype=np.int64).reshape(-1)
        )
        np.savez_compressed(
            os.path.join(self.save_dir, 'scores.npz'),
            raw=test_scores.astype(np.float64),
            val_raw=val_scores.astype(np.float64),
            gt=gt.astype(np.int64),
            ends=ends_arr,
        )

        # 3. Evaluate with original official metrics (strict no-PA)
        metrics = evaluate_scores(
            gt=gt,
            raw_scores=test_scores,
            threshold=threshold,
            segment_ends=ends_arr,
            vus_buffer=self.vus_buffer,
            vus_thre=self.vus_thre,
            require_all_metrics=getattr(self, 'require_all_metrics', False),
        )

        print(f'Dataset: {self.dataset} | Seed: {self.seed} | Val Threshold: {threshold:.6e}')
        for key, val in metrics.items():
            print(f'  {key:15s}: {val * 100.0:.2f}%')

        report = {
            'dataset': self.dataset,
            'canonical_dataset': canonical_dataset_name(self.dataset),
            'seed': int(self.seed),
            'checkpoint_path': os.path.abspath(ckpt_path),
            'model_config': self._model_config(),
            'eval_config': self._eval_config(),
            'threshold': threshold,
            'val_mean_intra': mean_intra,
            'val_mean_inter': mean_inter,
            'evaluated_points': int(len(gt)),
            'metrics': metrics,
        }
        with open(os.path.join(self.save_dir, 'test_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        return metrics
