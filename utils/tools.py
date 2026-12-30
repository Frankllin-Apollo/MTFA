import os
import random

import numpy as np
import torch


def set_seed(seed):
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mkdir(directory):
    os.makedirs(directory, exist_ok=True)


class EarlyStopping:
    """Stop training and retain the checkpoint with the lowest validation loss."""

    def __init__(self, patience=3, verbose=False, delta=0.0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.loss_min = np.inf

    def __call__(self, val_loss, model, save_dir, model_config=None):
        if self.best_loss is None or val_loss <= self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
            self._save_checkpoint(val_loss, model, save_dir, model_config=model_config)
        else:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} / {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

    def _save_checkpoint(self, val_loss, model, save_dir, model_config=None):
        if self.verbose:
            print(
                f'Validation loss improved ({self.loss_min:.6f} -> {val_loss:.6f}). '
                'Saving checkpoint...'
            )
        ckpt_path = os.path.join(save_dir, 'checkpoint.pth')
        if model_config is not None:
            payload = {'state_dict': model.state_dict(), 'model_config': dict(model_config)}
            torch.save(payload, ckpt_path)
        else:
            torch.save(model.state_dict(), ckpt_path)
        self.loss_min = val_loss
