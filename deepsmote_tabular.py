"""
deepsmote_tabular.py
====================
DeepSMOTE for tabular data (binary AND multiclass), built around an MLP
autoencoder and a pluggable resampler that works in the latent space.

Pipeline
--------
1. (optional) standardise the features
2. train an MLP autoencoder on ALL classes (reconstruction loss + a
   "permutation / interpolation" penalty, see ``penalty`` below)
3. encode the data to the latent space
4. call ``resampler.fit_resample(Z, y)`` in the latent space
   (default: ``imblearn.over_sampling.SMOTE``)
5. decode ONLY the newly created latent points back to feature space;
   rows that the resampler kept unchanged are copied from the original data

Quick start
-----------
>>> from deepsmote_tabular import DeepSMOTE
>>> ds = DeepSMOTE(epochs=100, save_dir="checkpoints")
>>> X_res, y_res = ds.fit_resample(X_train_df, y_train)      # DataFrame in -> DataFrame out

Using another resampler (anything with ``fit_resample``):
>>> from imblearn.over_sampling import BorderlineSMOTE
>>> ds = DeepSMOTE(resampler=BorderlineSMOTE(random_state=0))

Requirements: numpy, pandas, torch, scikit-learn, imbalanced-learn, tqdm
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from imblearn.over_sampling import SMOTE
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm  # picks the notebook bar in Jupyter, console bar elsewhere


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _mlp(in_dim, hidden_dim, out_dim, hidden_layers):
    """Linear -> ReLU blocks followed by a plain linear output layer."""
    layers, d = [], in_dim
    for _ in range(hidden_layers):
        layers += [nn.Linear(d, hidden_dim), nn.ReLU()]
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def _same_class_partner(y, rng):
    """
    For every position i in the batch return a partner index j with the SAME
    class (random cyclic pairing inside each class). Classes that appear only
    once in the batch are paired with themselves.
    """
    partner = np.arange(len(y))
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) > 1:
            idx = rng.permutation(idx)
            partner[idx] = np.roll(idx, -1)  # idx[k] -> idx[k+1]
    return partner


def _state_to_cpu(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


# --------------------------------------------------------------------------- #
# Main class
# --------------------------------------------------------------------------- #
class DeepSMOTE:
    """
    Parameters
    ----------
    resampler : object with ``fit_resample(X, y)`` or None
        Resampler applied in the latent space. ``None`` -> imblearn ``SMOTE``
        built from ``sampling_strategy``, ``k_neighbors`` and ``random_state``.
        If you pass your own instance, ``sampling_strategy`` and
        ``k_neighbors`` are ignored (configure the instance yourself). The
        instance is cloned, so the object you pass is never modified.
    sampling_strategy, k_neighbors :
        Only used for the default SMOTE. ``k_neighbors`` is automatically
        reduced when the smallest class is too small.
    latent_dim : int or None
        Size of the latent space. None -> ``min(32, max(2, n_features // 2))``.
    hidden_dim, hidden_layers : int
        Width and number of hidden layers of encoder and decoder.
    epochs, batch_size, lr : training settings (Adam).
    penalty : {"interpolate", "aligned", "none"}
        Second training loss (the "permutation step"):
        - "interpolate": decode a random same-class interpolation of two
          latent codes and compare it with the same interpolation of the two
          inputs. Trains the decoder on exactly the kind of latent points
          SMOTE will feed it. (recommended)
        - "aligned": faithful to the official DeepSMOTE code: latent codes of
          a class are cyclically shifted and the targets are shifted the same
          way. With an MLP (no BatchNorm) this is almost the same as a second
          reconstruction loss.
        - "none": reconstruction loss only.
    penalty_weight : float
        Weight of the penalty term in the total loss.
    scale : bool
        Standardise features internally (strongly recommended). Synthetic rows
        are converted back to the original scale.
    val_fraction : float in [0, 1)
        If > 0, this share of the data is held out and the best-epoch tracking
        uses the validation loss instead of the training loss.
    n_best : int
        Number of best epochs (lowest loss) to keep.
    save_dir : str, Path or None
        If given, the ``n_best`` checkpoints are written there as ``.pt``
        files (worse ones are deleted as better ones arrive). If None they are
        kept in memory only.
    restore_int_dtypes : bool
        Round synthetic values and cast back to int/bool for DataFrame columns
        that are integer/bool in the input.
    output : {"auto", "dataframe", "numpy"}
        "auto" mirrors the input type of ``X``.
    device : str or None   ("cuda"/"cpu"; None = cuda if available)
    progress : bool        show the tqdm progress bar
    random_state : int

    Attributes (after fit)
    ----------------------
    best_models_ : list of dicts {"epoch", "loss", "path"}, best first
    history_     : list of per-epoch dicts (losses)
    classes_     : array of class labels seen in fit
    """

    def __init__(self, resampler=None, sampling_strategy="auto", k_neighbors=5,
                 latent_dim=None, hidden_dim=64, hidden_layers=2,
                 epochs=100, batch_size=64, lr=1e-3,
                 penalty="interpolate", penalty_weight=1.0,
                 scale=True, val_fraction=0.0,
                 n_best=3, save_dir=None,
                 restore_int_dtypes=True, output="auto",
                 device=None, progress=True, random_state=11):
        self.resampler = resampler
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.penalty = penalty
        self.penalty_weight = penalty_weight
        self.scale = scale
        self.val_fraction = val_fraction
        self.n_best = n_best
        self.save_dir = save_dir
        self.restore_int_dtypes = restore_int_dtypes
        self.output = output
        self.device = device
        self.progress = progress
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # input handling
    # ------------------------------------------------------------------ #
    def _check_params(self):
        if self.penalty not in ("interpolate", "aligned", "none"):
            raise ValueError("penalty must be 'interpolate', 'aligned' or 'none'.")
        if self.output not in ("auto", "dataframe", "numpy"):
            raise ValueError("output must be 'auto', 'dataframe' or 'numpy'.")
        if self.n_best < 1:
            raise ValueError("n_best must be >= 1.")
        if not 0 <= self.val_fraction < 1:
            raise ValueError("val_fraction must be in [0, 1).")
        if self.resampler is not None and not hasattr(self.resampler, "fit_resample"):
            raise TypeError("resampler must implement fit_resample(X, y).")

    @staticmethod
    def _to_array(X):
        """DataFrame / array-like -> float64 ndarray (+ column list or None)."""
        cols = None
        if isinstance(X, pd.DataFrame):
            bad = [c for c in X.columns
                   if not (is_numeric_dtype(X[c]) or is_bool_dtype(X[c]))]
            if bad:
                raise ValueError(
                    f"Non-numeric columns {bad}. Encode categorical columns "
                    "(e.g. one-hot / ordinal) before using DeepSMOTE.")
            cols = list(X.columns)
            arr = X.to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("X must be 2-dimensional.")
        if not np.isfinite(arr).all():
            raise ValueError("X contains NaN or infinite values; impute them first.")
        return arr, cols

    # ------------------------------------------------------------------ #
    # model + loss
    # ------------------------------------------------------------------ #
    def _build_models(self):
        self.encoder_ = _mlp(self.input_dim_, self.hidden_dim, self.latent_dim_,
                             self.hidden_layers).to(self.device_)
        self.decoder_ = _mlp(self.latent_dim_, self.hidden_dim, self.input_dim_,
                             self.hidden_layers).to(self.device_)

    def _batch_loss(self, xb, yb, rng):
        """Return (total, reconstruction, penalty) for one batch."""
        z = self.encoder_(xb)
        recon = F.mse_loss(self.decoder_(z), xb)

        if self.penalty == "none" or self.penalty_weight == 0:
            pen = torch.zeros((), device=xb.device)
        else:
            partner = torch.from_numpy(_same_class_partner(yb, rng)).to(xb.device)
            if self.penalty == "aligned":
                # shift latent codes AND targets in the same way
                pen = F.mse_loss(self.decoder_(z[partner]), xb[partner])
            else:  # "interpolate"
                lam = torch.from_numpy(
                    rng.random((len(yb), 1)).astype(np.float32)).to(xb.device)
                z_mix = (1 - lam) * z + lam * z[partner]
                x_mix = (1 - lam) * xb + lam * xb[partner]
                pen = F.mse_loss(self.decoder_(z_mix), x_mix)

        return recon + self.penalty_weight * pen, recon, pen

    @torch.no_grad()
    def _eval_loss(self, X, y):
        """Deterministic loss on a held-out set (fixed rng so epochs compare)."""
        self.encoder_.eval()
        self.decoder_.eval()
        rng = np.random.default_rng(int(self.random_state) + 12345)
        tot, cnt = 0.0, 0
        for s in range(0, len(X), self.batch_size):
            xb, yb = X[s:s + self.batch_size], y[s:s + self.batch_size]
            if len(yb) < 2:
                continue
            loss, _, _ = self._batch_loss(xb, yb, rng)
            tot += loss.item() * len(yb)
            cnt += len(yb)
        return tot / max(cnt, 1)

    # ------------------------------------------------------------------ #
    # best-epoch tracking / checkpoints
    # ------------------------------------------------------------------ #
    def _payload(self, epoch, loss):
        return {
            "encoder": _state_to_cpu(self.encoder_),
            "decoder": _state_to_cpu(self.decoder_),
            "epoch": int(epoch), "loss": float(loss),
            "input_dim": int(self.input_dim_), "latent_dim": int(self.latent_dim_),
            "hidden_dim": int(self.hidden_dim), "hidden_layers": int(self.hidden_layers),
            "mean": self.mean_.tolist(), "std": self.std_.tolist(),
            "columns": self.columns_,
        }

    def _update_best(self, epoch, loss):
        full = len(self.best_models_) >= self.n_best
        if full and loss >= self.best_models_[-1]["loss"]:
            return
        payload = self._payload(epoch, loss)
        entry = {"epoch": int(epoch), "loss": float(loss), "path": None, "_state": None}
        if self.save_dir is not None:
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
            path = Path(self.save_dir) / f"deepsmote_epoch{epoch:04d}_loss{loss:.6f}.pt"
            torch.save(payload, path)
            entry["path"] = str(path)
        else:
            entry["_state"] = payload
        self.best_models_.append(entry)
        self.best_models_.sort(key=lambda e: e["loss"])
        while len(self.best_models_) > self.n_best:
            dropped = self.best_models_.pop()
            if dropped["path"]:
                Path(dropped["path"]).unlink(missing_ok=True)

    def _load_payload(self, p):
        self.input_dim_ = p["input_dim"]
        self.latent_dim_ = p["latent_dim"]
        self.hidden_dim = p["hidden_dim"]
        self.hidden_layers = p["hidden_layers"]
        self.mean_ = np.asarray(p["mean"], dtype=np.float64)
        self.std_ = np.asarray(p["std"], dtype=np.float64)
        self.columns_ = p["columns"]
        if not hasattr(self, "device_"):
            self.device_ = torch.device(
                self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._build_models()
        self.encoder_.load_state_dict(p["encoder"])
        self.decoder_.load_state_dict(p["decoder"])
        self.encoder_.eval()
        self.decoder_.eval()
        self.is_fitted_ = True

    def use_best(self, rank=0):
        """Load the rank-th best checkpoint (0 = best) into the active models."""
        entry = self.best_models_[rank]
        payload = entry["_state"] if entry["path"] is None else torch.load(
            entry["path"], map_location="cpu")
        self._load_payload(payload)
        return self

    def load_checkpoint(self, path):
        """Load a ``.pt`` file written by a previous run (trusted files only)."""
        self._load_payload(torch.load(path, map_location="cpu"))
        return self

    # ------------------------------------------------------------------ #
    # training
    # ------------------------------------------------------------------ #
    def fit(self, X, y):
        self._check_params()
        X_arr, self.columns_ = self._to_array(X)
        y_arr = np.asarray(y).ravel()
        if len(y_arr) != len(X_arr):
            raise ValueError("X and y have different lengths.")
        self.classes_, y_enc = np.unique(y_arr, return_inverse=True)
        n, d = X_arr.shape
        if n < 4:
            raise ValueError("Need at least 4 samples to train the autoencoder.")

        self.input_dim_ = d
        self.latent_dim_ = int(self.latent_dim) if self.latent_dim else min(32, max(2, d // 2))
        if self.scale:
            self.mean_ = X_arr.mean(axis=0)
            self.std_ = X_arr.std(axis=0)
            self.std_[self.std_ < 1e-8] = 1.0  # constant columns
        else:
            self.mean_, self.std_ = np.zeros(d), np.ones(d)
        Xs = ((X_arr - self.mean_) / self.std_).astype(np.float32)

        # optional validation split (stratified when possible)
        idx_all = np.arange(n)
        if self.val_fraction > 0:
            try:
                tr_idx, va_idx = train_test_split(
                    idx_all, test_size=self.val_fraction, stratify=y_enc,
                    random_state=self.random_state)
            except ValueError:
                tr_idx, va_idx = train_test_split(
                    idx_all, test_size=self.val_fraction,
                    random_state=self.random_state)
        else:
            tr_idx, va_idx = idx_all, None
        if len(tr_idx) < 2:
            raise ValueError("Too few training samples after the validation split.")

        self.device_ = torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(int(self.random_state))
        rng = np.random.default_rng(int(self.random_state))
        self._build_models()

        X_tr = torch.from_numpy(Xs[tr_idx]).to(self.device_)
        y_tr = y_enc[tr_idx]
        if va_idx is not None:
            X_va = torch.from_numpy(Xs[va_idx]).to(self.device_)
            y_va = y_enc[va_idx]

        optimizer = torch.optim.Adam(
            list(self.encoder_.parameters()) + list(self.decoder_.parameters()),
            lr=self.lr)

        self.best_models_, self.history_ = [], []
        n_tr = len(tr_idx)
        pbar = tqdm(range(1, self.epochs + 1), desc="DeepSMOTE", disable=not self.progress)
        for epoch in pbar:
            self.encoder_.train()
            self.decoder_.train()
            order = rng.permutation(n_tr)
            tot = rec = pen_sum = 0.0
            cnt = 0
            for s in range(0, n_tr, self.batch_size):
                idx = order[s:s + self.batch_size]
                if len(idx) < 2:          # the penalty needs >= 2 samples
                    continue
                xb = X_tr[torch.from_numpy(idx).to(self.device_)]
                loss, recon, pen = self._batch_loss(xb, y_tr[idx], rng)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                m = len(idx)
                tot += loss.item() * m
                rec += recon.item() * m
                pen_sum += pen.item() * m
                cnt += m

            train_loss = tot / cnt
            val_loss = self._eval_loss(X_va, y_va) if va_idx is not None else None
            score = val_loss if val_loss is not None else train_loss
            self._update_best(epoch, score)
            self.history_.append({"epoch": epoch, "train_loss": train_loss,
                                  "recon": rec / cnt, "penalty": pen_sum / cnt,
                                  "val_loss": val_loss})
            pbar.set_postfix(loss=f"{score:.5f}",
                             best=f"{self.best_models_[0]['loss']:.5f}"
                                  f"@{self.best_models_[0]['epoch']}")

        self.use_best(0)  # generation uses the best epoch, not the last one
        return self

    # ------------------------------------------------------------------ #
    # generation
    # ------------------------------------------------------------------ #
    def _make_resampler(self, y_arr):
        if self.resampler is not None:
            try:
                return clone(self.resampler)
            except Exception:
                return copy.deepcopy(self.resampler)
        min_count = np.unique(y_arr, return_counts=True)[1].min()
        if min_count < 2:
            raise ValueError("SMOTE needs at least 2 samples in every class.")
        k = min(self.k_neighbors, int(min_count) - 1)
        if k < self.k_neighbors:
            print(f"[DeepSMOTE] k_neighbors reduced to {k} (smallest class has "
                  f"{min_count} samples).")
        return SMOTE(sampling_strategy=self.sampling_strategy, k_neighbors=k,
                     random_state=self.random_state)

    @torch.no_grad()
    def _encode(self, X_scaled):
        self.encoder_.eval()
        out = []
        for s in range(0, len(X_scaled), 8192):
            xb = torch.from_numpy(X_scaled[s:s + 8192].astype(np.float32)).to(self.device_)
            out.append(self.encoder_(xb).cpu().numpy())
        return np.vstack(out)

    @torch.no_grad()
    def _decode(self, Z):
        """Latent -> feature space, back on the ORIGINAL scale (float64)."""
        self.decoder_.eval()
        out = []
        for s in range(0, len(Z), 8192):
            zb = torch.from_numpy(Z[s:s + 8192].astype(np.float32)).to(self.device_)
            out.append(self.decoder_(zb).cpu().numpy())
        return np.vstack(out).astype(np.float64) * self.std_ + self.mean_

    def resample(self, X, y):
        """Encode -> resampler.fit_resample in latent space -> decode new points."""
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("Call fit() or load_checkpoint() first.")

        X_df = None
        if isinstance(X, pd.DataFrame):
            if self.columns_ is not None:
                if set(X.columns) != set(self.columns_):
                    raise ValueError("X columns differ from the ones used in fit().")
                X = X[self.columns_]
            X_df = X
        X_arr, _ = self._to_array(X)
        if X_arr.shape[1] != self.input_dim_:
            raise ValueError("X has a different number of features than in fit().")
        y_in = y
        y_arr = np.asarray(y).ravel()

        Z = self._encode((X_arr - self.mean_) / self.std_).astype(np.float64)
        Z_res, y_res = self._make_resampler(y_arr).fit_resample(Z, y_arr)
        Z_res = np.asarray(Z_res, dtype=np.float64)
        y_res = np.asarray(y_res)

        # Which output rows are untouched originals? (works for oversamplers,
        # undersamplers and hybrids: matching is done on the exact latent row)
        lookup = {}
        for i, (row, lab) in enumerate(zip(Z, y_arr)):
            lookup.setdefault((row.tobytes(), lab), i)
        src = np.array([lookup.get((row.tobytes(), lab), -1)
                        for row, lab in zip(Z_res, y_res)], dtype=np.int64)
        is_new = src < 0

        X_out = np.empty((len(Z_res), self.input_dim_), dtype=np.float64)
        X_out[~is_new] = X_arr[src[~is_new]]           # exact original rows
        if is_new.any():
            X_out[is_new] = self._decode(Z_res[is_new])  # synthetic rows

        # ---- build outputs ------------------------------------------------
        as_df = self.output == "dataframe" or (self.output == "auto" and X_df is not None)
        if as_df:
            cols = list(X_df.columns) if X_df is not None else (
                self.columns_ or [f"x{i}" for i in range(self.input_dim_)])
            X_ret = pd.DataFrame(X_out, columns=cols)
            if self.restore_int_dtypes and X_df is not None:
                for c in cols:
                    dt = X_df[c].dtype
                    if is_bool_dtype(dt):
                        X_ret[c] = X_ret[c] >= 0.5
                    elif is_integer_dtype(dt):
                        X_ret[c] = np.round(X_ret[c]).astype(dt)
            if isinstance(y_in, pd.Series):
                y_ret = pd.Series(y_res, name=y_in.name)
            else:
                y_ret = pd.Series(y_res, name="target")
        else:
            X_ret = X_out
            y_ret = y_res if self.output == "numpy" or not isinstance(y_in, pd.Series) \
                else pd.Series(y_res, name=y_in.name)
        return X_ret, y_ret

    def fit_resample(self, X, y):
        return self.fit(X, y).resample(X, y)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from sklearn.datasets import make_classification

    X_np, y_np = make_classification(
        n_samples=2000, n_features=12, n_informative=6, n_classes=3,
        weights=[0.8, 0.15, 0.05], random_state=0)
    X_df = pd.DataFrame(X_np, columns=[f"f{i}" for i in range(12)])
    y_s = pd.Series(y_np, name="label")
    print("before:", y_s.value_counts().to_dict())

    ds = DeepSMOTE(epochs=30, val_fraction=0.1, save_dir="ckpt_demo", random_state=42, progress=True, device="cpu")
    X_res, y_res = ds.fit_resample(X_df, y_s)
    print("after :", y_res.value_counts().to_dict(), type(X_res).__name__, X_res.shape)
    print("best epochs:", [(e["epoch"], round(e["loss"], 5)) for e in ds.best_models_])
