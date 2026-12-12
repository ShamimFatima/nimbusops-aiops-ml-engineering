import argparse
import json
import numpy as np

from common import (
    load, Standardizer, add_bias,
    REG_FEATURES, REG_TARGET, REPORTS
)

TRUE_COEF = {
    "cpu_util": 1.5,
    "mem_util": 0.0,
    "req_rate": 0.08,
    "disk_io_wait": 0.0,
    "gc_pause_ms": 0.8,
    "net_retrans": 40.0
}

def penalty_mask(d):
    mask = np.ones(d)
    mask[0] = 0.0
    return mask

def mse(X, y, w):
    residual = X @ w - y
    return float(np.mean(residual ** 2))

def r2_score(y, yhat):
    return float(
        1.0 - np.sum((y-yhat)**2) / np.sum((y-y.mean())**2)
    )

def fit_closed_form(X, y, lam=0.0):
    n, d = X.shape
    A = X.T @ X / n + lam * np.diag(penalty_mask(d))
    return np.linalg.solve(A, X.T @ y / n)

def hessian(X, lam=0.0):
    n, d = X.shape
    return (
        2.0 * X.T @ X / n
        + 2.0 * lam * np.diag(penalty_mask(d))
    )

def fit_gd(X, y, lam=0.0, lr=None, iters=5000):
    n, d = X.shape
    mask = penalty_mask(d)

    if lr is None:
        largest = np.linalg.eigvalsh(hessian(X, lam)).max()
        lr = 1.0 / largest

    w = np.zeros(d)
    history = []
    step = max(1, iters // 5)

    for t in range(iters):
        grad = (
            2.0 * X.T @ (X @ w - y) / n
            + 2.0 * lam * mask * w
        )
        w -= lr * grad

        if t % step == 0 or t == iters - 1:
            history.append((t, mse(X, y, w)))

    return w, lr, history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--iters", type=int, default=5000)
    args = parser.parse_args()

    tr, va, te = load("train"), load("val"), load("test")

    Xtr_raw = tr[REG_FEATURES].to_numpy(float)
    ytr = tr[REG_TARGET].to_numpy(float)
    yva = va[REG_TARGET].to_numpy(float)
    yte = te[REG_TARGET].to_numpy(float)

    if args.raw:
        X = add_bias(Xtr_raw)
        ev = np.linalg.eigvalsh(hessian(X))
        print(f"cond(X'X) raw            : {ev.max()/ev.min():.3e}")
        print(f"largest Hessian eigenval : {ev.max():.3e}")
        print(f"max stable lr (2/L)      : {2.0/ev.max():.3e}")

        lr = 0.01 if args.lr is None else args.lr
        with np.errstate(over="ignore", invalid="ignore"):
            _, _, history = fit_gd(
                X, ytr, lr=lr, iters=args.iters
            )

        for t, loss in history:
            print(f"iter {t:5d}  lr={lr:.1e}  mse={loss:.4e}")
        return

    scaler = Standardizer().fit(Xtr_raw)

    Xtr = add_bias(scaler.transform(Xtr_raw))
    Xva = add_bias(scaler.transform(va[REG_FEATURES].to_numpy(float)))
    Xte = add_bias(scaler.transform(te[REG_FEATURES].to_numpy(float)))

    ev = np.linalg.eigvalsh(hessian(Xtr))
    print(f"cond(X'X) standardised   : {ev.max()/ev.min():.3e}")

    w_cf = fit_closed_form(Xtr, ytr)
    w_ls, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    w_gd, lr, history = fit_gd(
        Xtr, ytr, lr=args.lr, iters=args.iters
    )

    print(f"gradient descent lr = 1/L = {lr:.6f}")
    for t, loss in history:
        print(f"iter {t:5d}  train mse={loss:.4f}")

    d_ls = float(np.abs(w_cf-w_ls).max())
    d_gd = float(np.abs(w_cf-w_gd).max())

    print(f"max |w_closed - w_lstsq| = {d_ls:.2e}")
    print(f"max |w_closed - w_gd|    = {d_gd:.2e}")

    coef_raw = w_cf[1:] / scaler.std_
    intercept_raw = float(
        w_cf[0] - np.sum(w_cf[1:] * scaler.mean_ / scaler.std_)
    )

    print(f"\n{'feature':15s} {'true':>8s} {'estimated':>10s}")
    print(f"{'intercept':15s} {120.0:8.3f} {intercept_raw:10.3f}")

    for name, coef in zip(REG_FEATURES, coef_raw):
        print(f"{name:15s} {TRUE_COEF[name]:8.3f} {coef:10.3f}")

    r2 = r2_score(yte, Xte @ w_cf)
    rmse = float(np.sqrt(mse(Xte, yte, w_cf)))
    print(f"\ntest R^2 = {r2:.4f}   test RMSE = {rmse:.2f} ms")

    print("\nRidge path:")
    lambdas = [0.0, 0.01, 0.1, 1.0, 10.0]
    norms, val_mse = [], []

    for lam in lambdas:
        w = fit_closed_form(Xtr, ytr, lam)
        norms.append(float(np.linalg.norm(w[1:])))
        val_mse.append(mse(Xva, yva, w))
        print(
            f"lambda={lam:<6} ||w||={norms[-1]:8.3f} "
            f"val mse={val_mse[-1]:10.3f}"
        )

    best = lambdas[int(np.argmin(val_mse))]
    print("Best validation lambda:", best)

    REPORTS.mkdir(exist_ok=True)
    report = {
        "r2_test": r2,
        "rmse_test": rmse,
        "max_diff_lstsq_closed": d_ls,
        "max_diff_gd_closed": d_gd,
        "intercept_raw": intercept_raw,
        "coef_raw": {
            k: float(v) for k, v in zip(REG_FEATURES, coef_raw)
        },
        "ridge_lambdas": lambdas,
        "ridge_norms": norms,
        "ridge_val_mse": val_mse,
        "best_lambda": best
    }

    (REPORTS / "linreg.json").write_text(
        json.dumps(report, indent=2)
    )

if __name__ == "__main__":
    main()
