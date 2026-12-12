import argparse
import json
import numpy as np
from scipy import linalg, stats

from common import load, Standardizer, FEATURES, MODELS, REPORTS
from metrics import roc_auc, precision_recall_f1, best_threshold


class GaussianDetector:
    def __init__(self, shrink=0.0):
        self.shrink = shrink

    def fit(self, X):
        n, d = X.shape
        self.d_ = d
        self.mu_ = X.mean(axis=0)
        cov = np.cov(X, rowvar=False)
        if self.shrink > 0:
            cov = cov + self.shrink * np.eye(d)
        self.cov_ = cov
        self.L_ = np.linalg.cholesky(cov)
        return self

    def mahalanobis_sq(self, X):
        Z = linalg.solve_triangular(
            self.L_, (X - self.mu_).T, lower=True
        )
        return np.sum(Z * Z, axis=0)

    def logpdf(self, X):
        logdet = 2.0 * np.sum(np.log(np.diag(self.L_)))
        return -0.5 * (
            self.d_ * np.log(2.0 * np.pi)
            + logdet + self.mahalanobis_sq(X)
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--add-constant", action="store_true")
    ap.add_argument("--shrink", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=0.001)
    args = ap.parse_args()

    tr, va, te = load("train"), load("val"), load("test")
    feats = list(FEATURES)

    if args.add_constant:
        for df in (tr, va, te):
            df["replicas"] = 3.0
        feats.append("replicas")

    normal = tr[tr.category == 0]
    sc = Standardizer().fit(normal[feats].to_numpy(float))
    Xn = sc.transform(normal[feats].to_numpy(float))
    Xva = sc.transform(va[feats].to_numpy(float))
    Xte = sc.transform(te[feats].to_numpy(float))

    yva = va["incident"].to_numpy(int)
    yte = te["incident"].to_numpy(int)
    va_normal = (va["category"] == 0).to_numpy()

    try:
        det = GaussianDetector(shrink=args.shrink).fit(Xn)
    except np.linalg.LinAlgError as exc:
        ev = np.linalg.eigvalsh(np.cov(Xn, rowvar=False))
        print(f"Cholesky failed: {exc}")
        print(f"smallest covariance eigenvalue: {ev.min():.3e}")
        print("Hint: drop zero-variance/duplicate features, or re-run with --shrink 1e-3")
        raise SystemExit(1)

    lp_scipy = stats.multivariate_normal(
        mean=det.mu_, cov=det.cov_
    ).logpdf(Xte)
    d_lp = float(np.abs(det.logpdf(Xte) - lp_scipy).max())

    thr = float(stats.chi2.ppf(1.0 - args.alpha, df=len(feats)))
    d2n = det.mahalanobis_sq(Xva[va_normal])
    fpr = float(np.mean(d2n > thr))

    s_va = det.mahalanobis_sq(Xva)
    s_te = det.mahalanobis_sq(Xte)
    auc = roc_auc(yte, s_te)

    P, R, F = precision_recall_f1(yte, (s_te > thr).astype(int))
    t_f1, _ = best_threshold(yva, s_va, "f1")
    P2, R2, F2 = precision_recall_f1(yte, (s_te >= t_f1).astype(int))

    print(f"features used: {len(feats)}  shrink={args.shrink}")
    print(f"max |logpdf ours - scipy| = {d_lp:.2e}")
    print(f"chi-square threshold (alpha={args.alpha}, df={len(feats)}): {thr:.3f}")
    print(f"normal val rows: mean d^2 = {d2n.mean():.3f} (theory {len(feats)}), false-positive rate = {fpr:.4f} (target {args.alpha})")
    print(f"test ROC AUC (score = d^2): {auc:.4f}")
    print(f"test @chi2 threshold        : precision={P:.3f} recall={R:.3f} f1={F:.3f}")
    print(f"test @F1 threshold {t_f1:8.2f} : precision={P2:.3f} recall={R2:.3f} f1={F2:.3f}")

    per_cat = {}
    for c, name in [
        (1, "cpu_saturation"),
        (2, "memory_leak"),
        (3, "network_degradation")
    ]:
        per_cat[name] = float(np.mean(s_te[te.category.to_numpy() == c] > thr))
        print(f"  recall {name:20s}: {per_cat[name]:.3f}")

    if not args.add_constant:
        MODELS.mkdir(exist_ok=True)
        REPORTS.mkdir(exist_ok=True)
        np.savez(
            MODELS / "gauss.npz",
            mu=det.mu_, cov=det.cov_, L=det.L_,
            mean=sc.mean_, std=sc.std_,
            threshold=thr, threshold_f1=t_f1
        )
        report = {
            "max_diff_logpdf_scipy": d_lp,
            "chi2_threshold": thr,
            "val_normal_mean_d2": float(d2n.mean()),
            "val_normal_fpr": fpr,
            "test_auc": auc,
            "test_precision": P,
            "test_recall": R,
            "threshold_f1": t_f1,
            "per_category_recall": per_cat
        }
        (REPORTS / "gaussian.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
