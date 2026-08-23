"""Gaussian-process surrogate over a fixed sequence embedding."""
from __future__ import annotations

import logging

import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern,
    RBF,
    WhiteKernel,
)

from patrol.data_types import SequenceRecord
from patrol.surrogate.base import AbstractSurrogate

logger = logging.getLogger(__name__)


def _build_kernel(kernel_type: str):
    if kernel_type == "rbf":
        k = RBF()
    elif kernel_type == "matern":
        k = Matern(nu=2.5)
    else:
        raise ValueError(f"Unknown kernel: {kernel_type}")
    return ConstantKernel() * k + WhiteKernel()


class GPRSurrogate(AbstractSurrogate):
    """One sklearn GPR per variant, fed by a frozen embedding (BLOSUM or AbLang2).

    Before any data lands, ``predict`` returns the prior (mu=0, sigma=1).
    PCA is applied when the embedding dim exceeds the sample count.
    """

    def __init__(
        self,
        embedding: str = "blosum",
        kernel: str = "rbf",
        pca_variance: float = 0.95,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.embedding = embedding
        self.kernel_type = kernel
        self.pca_variance = pca_variance
        self.seed = seed
        self.device = device

        self._gps: dict[str, GaussianProcessRegressor] = {}
        self._pca: dict[str, PCA | None] = {}
        self._variant_names: list[str] = []
        self._is_fitted = False

    def _embed(self, records: list[SequenceRecord]) -> np.ndarray:
        if self.embedding == "blosum":
            from patrol.embeddings import blosum_embeddings
            return blosum_embeddings([r.cdrh3_seq for r in records])
        if self.embedding == "ablang2":
            from patrol.embeddings import ablang2_embeddings
            pairs = [(r.full_heavy_seq, r.light_seq) for r in records]
            return ablang2_embeddings(pairs, device=self.device)
        raise ValueError(f"Unknown embedding: {self.embedding}")

    def fit(self, oracle_records: list[SequenceRecord], variant_names: list[str]) -> None:
        self._variant_names = variant_names
        if not oracle_records:
            return

        X = self._embed(oracle_records)

        for var in variant_names:
            y = np.array([r.oracle_ddg.get(var, np.nan) for r in oracle_records])
            valid = ~np.isnan(y)
            if valid.sum() == 0:
                continue
            X_valid = X[valid]
            y = y[valid]

            if X_valid.shape[1] > X_valid.shape[0] and self.pca_variance < 1.0:
                pca = PCA(
                    n_components=min(X_valid.shape[0], X_valid.shape[1]),
                    random_state=self.seed,
                )
                X_fit = pca.fit_transform(X_valid)
                cum_var = np.cumsum(pca.explained_variance_ratio_)
                n_keep = int(np.searchsorted(cum_var, self.pca_variance)) + 1
                pca.n_components_ = n_keep
                X_fit = X_fit[:, :n_keep]
                self._pca[var] = pca
            else:
                self._pca[var] = None
                X_fit = X_valid

            gp = GaussianProcessRegressor(
                kernel=_build_kernel(self.kernel_type),
                random_state=self.seed,
                normalize_y=True,
                n_restarts_optimizer=2,
            )
            gp.fit(X_fit, y)
            self._gps[var] = gp

        self._is_fitted = True

    def predict(self, records: list[SequenceRecord]) -> tuple[np.ndarray, np.ndarray]:
        n = len(records)
        n_var = max(len(self._variant_names), 1)

        if not self._is_fitted or not records:
            return np.zeros((n, n_var)), np.ones((n, n_var))

        X = self._embed(records)
        mus = np.zeros((n, n_var))
        sigmas = np.ones((n, n_var))

        for j, var in enumerate(self._variant_names):
            pca = self._pca.get(var)
            X_pred = pca.transform(X)[:, : pca.n_components_] if pca else X
            mu, sigma = self._gps[var].predict(X_pred, return_std=True)
            mus[:, j] = mu
            sigmas[:, j] = np.maximum(sigma, 1e-6)

        return mus, sigmas
