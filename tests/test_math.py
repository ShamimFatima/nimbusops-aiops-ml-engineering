import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score

from common import sigmoid
import gaussian
import logreg
import metrics
import mlp
import pca


def test_sigmoid_is_stable():
    with np.errstate(over="raise", invalid="raise"):
        s = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.allclose(s, [0.0, 0.5, 1.0])


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.normal(size=300) + y
    s[:50] = np.round(s[:50], 1)
    assert abs(metrics.roc_auc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_logreg_gradient():
    rng = np.random.default_rng(1)
    X = np.hstack([np.ones((100, 1)), rng.normal(size=(100, 4))])
    y = (rng.random(100) < 0.3).astype(float)
    assert logreg.grad_check(X, y, lam=0.1) < 1e-6


def test_pca_reconstruction_identity():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))
    mu, Vt, ev = pca.pca_fit(X)
    n = X.shape[0]
    for k in range(1, 6):
        assert np.isclose(
            pca.reconstruction_error(X, mu, Vt, k).mean(),
            ev[k:].sum() * (n - 1) / n
        )


def test_gaussian_logpdf_matches_scipy():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 4)) @ rng.normal(size=(4, 4))
    det = gaussian.GaussianDetector().fit(X)
    ref = stats.multivariate_normal(det.mu_, det.cov_).logpdf(X)
    assert np.allclose(det.logpdf(X), ref, atol=1e-8)


def test_gaussian_rejects_singular_covariance():
    X = np.column_stack([
        np.random.default_rng(4).normal(size=(100, 3)),
        np.zeros(100)
    ])
    with pytest.raises(np.linalg.LinAlgError):
        gaussian.GaussianDetector().fit(X)


def test_mlp_gradients():
    assert mlp.grad_check() < 1e-6
