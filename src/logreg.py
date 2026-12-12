import json
import numpy as np
from sklearn.linear_model import LogisticRegression

from common import (
    load, Standardizer, add_bias, sigmoid,
    FEATURES, MODELS, REPORTS
)

def penalty_mask(d):
    mask = np.ones(d)
    mask[0] = 0.0
    return mask

def loss(w, X, y, lam):
    z = X @ w
    return float(
        np.mean(np.logaddexp(0.0, z) - y * z)
        + (lam / 2.0) * np.sum((penalty_mask(len(w)) * w) ** 2)
    )

def gradient(w, X, y, lam):
    p = sigmoid(X @ w)
    return (
        X.T @ (p - y) / len(y)
        + lam * penalty_mask(len(w)) * w
    )

def numerical_gradient(f, w, eps=1e-5):
    result = np.zeros_like(w, dtype=float)
    for j in range(len(w)):
        step = np.zeros_like(w, dtype=float)
        step[j] = eps
        result[j] = (f(w + step) - f(w - step)) / (2 * eps)
    return result

def grad_check(X, y, lam, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.5, X.shape[1])
    analytic = gradient(w, X, y, lam)
    numeric = numerical_gradient(lambda v: loss(v, X, y, lam), w)
    return float(
        np.linalg.norm(analytic - numeric)
        / (np.linalg.norm(analytic) + np.linalg.norm(numeric))
    )

def predict_proba(w, X):
    return sigmoid(X @ w)

def fit(X, y, lam=0.01, iters=20000, tol=1e-8):
    n, d = X.shape
    L = 0.25 * np.linalg.eigvalsh(X.T @ X / n).max() + lam
    lr = 1.0 / L
    w = np.zeros(d)

    for t in range(1, iters + 1):
        g = gradient(w, X, y, lam)
        gnorm = float(np.linalg.norm(g))
        if gnorm < tol:
            break
        w -= lr * g

    return w, {
        "iterations": t,
        "lr": float(lr),
        "grad_norm": gnorm,
        "loss": loss(w, X, y, lam)
    }

def prepare(df, scaler=None):
    Xraw = df[FEATURES].to_numpy(float)
    if scaler is None:
        scaler = Standardizer().fit(Xraw)
    X = add_bias(scaler.transform(Xraw))
    y = df["incident"].to_numpy(float)
    return X, y, scaler

def main():
    lam = 0.01
    train, val, test = load("train"), load("val"), load("test")

    Xtr, ytr, scaler = prepare(train)
    Xva, yva, _ = prepare(val, scaler)
    Xte, yte, _ = prepare(test, scaler)

    print("===== ANALYTIC GRADIENT CHECK =====")
    grad_error = grad_check(Xtr, ytr, lam)
    print(f"Relative gradient error: {grad_error:.3e}")
    assert grad_error < 1e-6

    print("\n===== TRAIN NUMPY LOGISTIC REGRESSION =====")
    w, info = fit(Xtr, ytr, lam)
    print(info)

    p_test = predict_proba(w, Xte)
    pred_test = (p_test >= 0.5).astype(int)
    accuracy = float(np.mean(pred_test == yte))
    print(f"Test accuracy: {accuracy:.4f}")

    print("\n===== COMPARE WITH SCIKIT-LEARN =====")
    C = 1.0 / (lam * len(ytr))
    # sklearn leaves its separately fitted intercept unpenalized.
    # Therefore pass only the feature columns, not our explicit bias column.
    reference = LogisticRegression(
        C=C, penalty="l2", solver="lbfgs",
        fit_intercept=True, tol=1e-12, max_iter=10000
    )
    reference.fit(Xtr[:, 1:], ytr)
    sklearn_w = np.concatenate([
        [reference.intercept_[0]], reference.coef_.ravel()
    ])
    max_diff = float(np.max(np.abs(w - sklearn_w)))
    print(f"sklearn C: {C:.8f}")
    print(f"Maximum coefficient difference: {max_diff:.3e}")

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    np.savez(
        MODELS / "logreg.npz",
        weights=w,
        mean=scaler.mean_,
        std=scaler.std_,
        lam=lam
    )

    report = {
        "grad_check_rel_error": grad_error,
        "max_diff_sklearn": max_diff,
        "iterations": info["iterations"],
        "learning_rate": info["lr"],
        "grad_norm": info["grad_norm"],
        "loss": info["loss"],
        "test_accuracy": accuracy,
        "test_incident_rate": float(yte.mean()),
        "lambda": lam,
        "sklearn_C": C
    }
    (REPORTS / "logreg.json").write_text(json.dumps(report, indent=2))

    assert max_diff < 1e-3, max_diff
    print("\nTask 3 implementation checks: PASS")

if __name__ == "__main__":
    main()
