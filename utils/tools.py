import hashlib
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


def compute_state_dict_sha256(state_dict):
    """Compute a deterministic SHA-256 fingerprint over sorted parameter/buffer tensors."""
    digest = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().cpu().contiguous()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.to(torch.float32)
        digest.update(key.encode('utf-8'))
        digest.update(b'\0')
        digest.update(str(tensor.dtype).encode('utf-8'))
        digest.update(b'\0')
        digest.update(str(tuple(tensor.shape)).encode('utf-8'))
        digest.update(b'\0')
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class EarlyStopping:
    """Stop training and atomically retain the checkpoint with the lowest finite validation loss."""

    def __init__(self, patience=3, verbose=False, delta=0.0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.loss_min = np.inf
        self.saved = False

    def __call__(
        self,
        val_loss,
        model,
        save_dir,
        checkpoint_meta=None,
        filename='checkpoint.pth',
    ):
        if not np.isfinite(val_loss):
            raise FloatingPointError(f'Non-finite validation loss: {val_loss}')

        if self.best_loss is None or val_loss <= self.best_loss - self.delta:
            self.best_loss = float(val_loss)
            self.counter = 0
            self._save_checkpoint(
                val_loss,
                model,
                save_dir,
                checkpoint_meta=checkpoint_meta,
                filename=filename,
            )
        else:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} / {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

    def _save_checkpoint(
        self,
        val_loss,
        model,
        save_dir,
        checkpoint_meta=None,
        filename='checkpoint.pth',
    ):
        if self.verbose:
            print(
                f'Validation loss improved ({self.loss_min:.6f} -> {val_loss:.6f}). '
                'Saving checkpoint...'
            )
        dst_path = os.path.join(save_dir, filename)
        tmp_path = os.path.join(save_dir, f'.{filename}.tmp.{os.getpid()}')
        state = model.state_dict()
        if checkpoint_meta is not None:
            payload = {'state_dict': state}
            payload.update(checkpoint_meta)
            payload['best_val_loss'] = float(val_loss)
        else:
            payload = state

        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, dst_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        self.loss_min = float(val_loss)
        self.saved = True
