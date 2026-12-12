"""Task 7: one-hidden-layer neural network (tanh + softmax) trained with backprop and Adam."""
import argparse
import json
import numpy as np
from scipy.special import logsumexp
from common import load, Standardizer, FEATURES, CATEGORIES, MODELS, REPORTS


def init_params(d, h, k, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(1.0 / d), (d, h)),
        "b1": np.zeros(h),
        "W2": rng.normal(0, np.sqrt(1.0 / h), (h, k)),
        "b2": np.zeros(k)
    }


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y, k):
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def forward(params, X):
    H = np.tanh(X @ params["W1"] + params["b1"])
    logits = H @ params["W2"] + params["b2"]
    return softmax(logits), {"X": X, "H": H, "logits": logits}


def backward(params, cache, P, y, lam):
    X, H = cache["X"], cache["H"]
    n, k = P.shape
    dlogits = (P - one_hot(y, k)) / n
    dA1 = (dlogits @ params["W2"].T) * (1.0 - H ** 2)
    return {
        "W2": H.T @ dlogits + lam * params["W2"],
        "b2": dlogits.sum(axis=0),
        "W1": X.T @ dA1 + lam * params["W1"],
        "b1": dA1.sum(axis=0)
    }


def loss_fn(params, X, y, lam):
    _, cache = forward(params, X)
    logits = cache["logits"]
    n = X.shape[0]
    ce = np.mean(logsumexp(logits, axis=1) - logits[np.arange(n), y])
    reg = 0.5 * lam * (
        np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2)
    )
    return float(ce + reg)


def grad_check(seed=1, n=40, d=8, h=5, k=4, lam=1e-3, eps=1e-5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = rng.integers(0, k, n)
    params = init_params(d, h, k, seed)
    P, cache = forward(params, X)
    grads = backward(params, cache, P, y, lam)
    worst = 0.0

    for name, p in params.items():
        num = np.zeros_like(p)
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + eps
            fp = loss_fn(params, X, y, lam)
            p[i] = old - eps
            fm = loss_fn(params, X, y, lam)
            p[i] = old
            num[i] = (fp - fm) / (2 * eps)

        rel = float(
            np.linalg.norm(num - grads[name]) /
            (np.linalg.norm(num) + np.linalg.norm(grads[name]) + 1e-12)
        )
        print(f"  {name}: relative error {rel:.2e}")
        worst = max(worst, rel)

    return worst


class Adam:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1*self.m[k] + (1-self.b1)*grads[k]
            self.v[k] = self.b2*self.v[k] + (1-self.b2)*grads[k]**2
            mh = self.m[k] / (1-self.b1**self.t)
            vh = self.v[k] / (1-self.b2**self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def train(X, y, h=16, lam=1e-4, lr=0.01,
          epochs=200, batch=128, seed=0, log_every=40):
    params = init_params(X.shape[1], h, len(CATEGORIES), seed)
    opt = Adam(params, lr)
    rng = np.random.default_rng(seed)
    n = X.shape[0]

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            idx = perm[s:s+batch]
            P, cache = forward(params, X[idx])
            opt.step(params, backward(params, cache, P, y[idx], lam))

        if epoch == 1 or epoch % log_every == 0:
            print(f"  epoch {epoch:4d}  train loss={loss_fn(params, X, y, lam):.4f}")

    return params


def confusion_matrix(y, yhat, k):
    M = np.zeros((k, k), dtype=int)
    np.add.at(M, (y, yhat), 1)
    return M


def per_class_f1(M):
    tp = np.diag(M).astype(float)
    fp = M.sum(axis=0) - tp
    fn = M.sum(axis=1) - tp
    denom = 2*tp + fp + fn
    return np.where(denom > 0, 2*tp / np.maximum(denom, 1), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lam", type=float, default=1e-4)
    args = ap.parse_args()

    print("gradient check:")
    rel = grad_check()
    print(f"worst relative error: {rel:.2e} -> {'PASS' if rel < 1e-6 else 'FAIL'}")
    if rel >= 1e-6:
        raise SystemExit("fix backward() before training")

    tr, te = load("train"), load("test")
    sc = Standardizer().fit(tr[FEATURES].to_numpy(float))
    Xtr = sc.transform(tr[FEATURES].to_numpy(float))
    Xte = sc.transform(te[FEATURES].to_numpy(float))
    ytr = tr["category"].to_numpy(int)
    yte = te["category"].to_numpy(int)

    print("training:")
    params = train(
        Xtr, ytr, h=args.hidden, lam=args.lam,
        lr=args.lr, epochs=args.epochs
    )

    yhat = forward(params, Xte)[0].argmax(axis=1)
    M = confusion_matrix(yte, yhat, len(CATEGORIES))
    f1s = per_class_f1(M)
    acc = float(np.mean(yhat == yte))
    macro = float(f1s.mean())

    from sklearn.metrics import f1_score
    sk_macro = f1_score(
        yte, yhat, average="macro", labels=list(range(4)),
        zero_division=0
    )

    print("\ntest confusion matrix (rows = true, cols = predicted):")
    print(" " * 21 + " ".join(f"{c[:7]:>8s}" for c in CATEGORIES))
    for name, row in zip(CATEGORIES, M):
        print(f"{name:>20s} " + " ".join(f"{v:8d}" for v in row))
    for name, f in zip(CATEGORIES, f1s):
        print(f"  F1 {name:20s}: {f:.3f}")

    print(
        f"test accuracy = {acc:.4f}   macro F1 = {macro:.4f}   "
        f"(sklearn macro F1 = {sk_macro:.4f})"
    )

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    np.savez(MODELS / "mlp.npz", **params, mean=sc.mean_, std=sc.std_)

    report = {
        "grad_check_rel_error": rel,
        "test_accuracy": acc,
        "test_macro_f1": macro,
        "sklearn_macro_f1": float(sk_macro),
        "per_class_f1": dict(zip(CATEGORIES, map(float, f1s)))
    }
    (REPORTS / "mlp.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
