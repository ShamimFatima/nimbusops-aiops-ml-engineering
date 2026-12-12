"""Task 4: evaluation metrics, threshold selection and k-fold CV."""
import json
import numpy as np
from scipy.stats import rankdata
from common import load, Standardizer, add_bias, FEATURES, MODELS, REPORTS
import logreg


def confusion(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def precision_recall_f1(y_true, y_pred):
    tp, fp, fn, _ = confusion(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def roc_auc(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    ranks = rankdata(scores)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes present")
    return float(
        (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0)
        / (n_pos * n_neg)
    )


def expected_cost(y_true, y_pred, c_fn=10.0, c_fp=1.0):
    _, fp, fn, _ = confusion(y_true, y_pred)
    return (c_fn * fn + c_fp * fp) / len(y_true)


def best_threshold(y_true, scores, objective="f1", c_fn=10.0, c_fp=1.0):
    best_t, best_v = None, None
    for t in np.unique(scores):
        pred = (scores >= t).astype(int)
        if objective == "f1":
            value = precision_recall_f1(y_true, pred)[2]
            better = best_v is None or value > best_v
        else:
            value = expected_cost(y_true, pred, c_fn, c_fp)
            better = best_v is None or value < best_v
        if better:
            best_t, best_v = float(t), float(value)
    return best_t, best_v


def kfold_indices(n, k=5, seed=0):
    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    for i in range(k):
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train_idx, folds[i]


def cross_validate(X_raw, y, lams, k=5, iters=5000):
    results = {}
    for lam in lams:
        losses, aucs = [], []
        for tr_idx, va_idx in kfold_indices(len(y), k):
            scaler = Standardizer().fit(X_raw[tr_idx])
            Xa = add_bias(scaler.transform(X_raw[tr_idx]))
            Xb = add_bias(scaler.transform(X_raw[va_idx]))
            w, _ = logreg.fit(Xa, y[tr_idx], lam=lam, iters=iters)
            losses.append(logreg.loss(w, Xb, y[va_idx], 0.0))
            aucs.append(roc_auc(y[va_idx], logreg.predict_proba(w, Xb)))
        results[str(lam)] = {
            "val_logloss_mean": float(np.mean(losses)),
            "val_logloss_std": float(np.std(losses)),
            "val_auc_mean": float(np.mean(aucs))
        }
    return results


def main():
    REPORTS.mkdir(exist_ok=True)
    model = np.load(MODELS / "logreg.npz")
    scaler = Standardizer()
    scaler.mean_, scaler.std_ = model["mean"], model["std"]
    w = model["weights"]

    tr, va, te = load("train"), load("val"), load("test")
    Xva = add_bias(scaler.transform(va[FEATURES].to_numpy(float)))
    Xte = add_bias(scaler.transform(te[FEATURES].to_numpy(float)))
    yva = va["incident"].to_numpy(int)
    yte = te["incident"].to_numpy(int)
    p_va = logreg.predict_proba(w, Xva)
    p_te = logreg.predict_proba(w, Xte)

    from sklearn import metrics as skm
    yhat = (p_te >= 0.5).astype(int)
    tp, fp, fn, tn = confusion(yte, yhat)
    sk_tn, sk_fp, sk_fn, sk_tp = skm.confusion_matrix(
        yte, yhat, labels=[0, 1]
    ).ravel()
    prec, rec, f1 = precision_recall_f1(yte, yhat)
    auc = roc_auc(yte, p_te)

    checks = {
        "confusion": bool((tp, fp, fn, tn) == (sk_tp, sk_fp, sk_fn, sk_tn)),
        "precision": bool(abs(prec - skm.precision_score(yte, yhat, zero_division=0)) < 1e-10),
        "recall": bool(abs(rec - skm.recall_score(yte, yhat, zero_division=0)) < 1e-10),
        "f1": bool(abs(f1 - skm.f1_score(yte, yhat, zero_division=0)) < 1e-10),
        "roc_auc": bool(abs(auc - skm.roc_auc_score(yte, p_te)) < 1e-10)
    }

    print("Comparison with scikit-learn at threshold 0.5 (test set):")
    for name, ok in checks.items():
        print(f"  {name:10s} {'MATCH' if ok else 'MISMATCH'}")
    print(f"  TP={tp} FP={fp} FN={fn} TN={tn} AUC={auc:.4f}")

    t_f1, _ = best_threshold(yva, p_va, "f1")
    t_cost, _ = best_threshold(yva, p_va, "cost")

    print(f"\nBayes-optimal threshold for c_fn=10, c_fp=1: {1/11:.4f}")
    print(f"{'policy':22s} {'threshold':>9s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'cost':>7s}")
    for label, threshold in [
        ("default 0.5", 0.5),
        ("F1-optimal (val)", t_f1),
        ("cost-optimal (val)", t_cost)
    ]:
        yh = (p_te >= threshold).astype(int)
        a, b, c, _ = confusion(yte, yh)
        P, R, F = precision_recall_f1(yte, yh)
        print(f"{label:22s} {threshold:9.4f} {a:4d} {b:4d} {c:4d} {P:6.3f} {R:6.3f} {F:6.3f} {expected_cost(yte, yh):7.4f}")

    lams = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    X_raw = tr[FEATURES].to_numpy(float)
    y = tr["incident"].to_numpy(float)
    cv = cross_validate(X_raw, y, lams)

    print("\n5-fold CV on train (scaler refitted inside every fold):")
    for lam, result in cv.items():
        print(f"  lambda={lam:<7s} logloss={result['val_logloss_mean']:.4f} +/- {result['val_logloss_std']:.4f} auc={result['val_auc_mean']:.4f}")

    best_lam = min(cv, key=lambda key: cv[key]["val_logloss_mean"])
    print(f"best lambda by CV log-loss: {best_lam}")

    report = {
        "checks": checks,
        "test_auc": auc,
        "threshold_f1": t_f1,
        "threshold_cost": t_cost,
        "cv": cv,
        "best_lambda_cv": float(best_lam)
    }
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
