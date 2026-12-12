"""Task 8: deterministic batch scoring and incident reporting."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from common import DATA, MODELS, REPORTS, FEATURES, CATEGORIES, Standardizer, add_bias, sigmoid
from metrics import precision_recall_f1
import mlp


def scaler_from(model):
    sc = Standardizer()
    sc.mean_ = model["mean"]
    sc.std_ = model["std"]
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="new_batch.csv")
    ap.add_argument("--output", default="incident_report.json")
    args = ap.parse_args()

    path = DATA / args.input
    if not path.exists():
        raise SystemExit(f"input file not found: {path}")

    df = pd.read_csv(path)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise SystemExit(f"input is missing columns: {missing}")
    if df[FEATURES].isna().any().any():
        raise SystemExit("input contains NaN values; fix the exporter before scoring")

    try:
        X = df[FEATURES].to_numpy(dtype=float)
    except (ValueError, TypeError):
        raise SystemExit("input contains non-numeric feature values")

    if not np.isfinite(X).all():
        raise SystemExit("input contains non-finite feature values")

    lr_m = np.load(MODELS / "logreg.npz")
    g_m = np.load(MODELS / "gauss.npz")
    m_m = np.load(MODELS / "mlp.npz")
    metrics = json.loads((REPORTS / "metrics.json").read_text())

    # Logistic regression incident probability
    X_lr = scaler_from(lr_m).transform(X)
    p_inc = sigmoid(add_bias(X_lr) @ lr_m["weights"])
    threshold_f1 = float(metrics["threshold_f1"])
    alert_clf = p_inc >= threshold_f1

    # Gaussian anomaly detection
    X_g = scaler_from(g_m).transform(X)
    d2 = np.sum(
        solve_triangular(
            g_m["L"], (X_g - g_m["mu"]).T, lower=True
        ) ** 2,
        axis=0
    )
    alert_anom = d2 > float(g_m["threshold"])

    # MLP root-cause classification
    params = {k: m_m[k] for k in ("W1", "b1", "W2", "b2")}
    X_m = scaler_from(m_m).transform(X)
    cat_pred = mlp.forward(params, X_m)[0].argmax(axis=1)

    alert = alert_clf | alert_anom
    categories = np.array(CATEGORIES)
    root = np.where(
        cat_pred > 0,
        categories[cat_pred],
        "unknown_anomaly"
    )

    report = {
        "input": args.input,
        "rows": int(len(df)),
        "alerts": int(alert.sum()),
        "alerts_by_source": {
            "classifier": int(alert_clf.sum()),
            "anomaly_detector": int(alert_anom.sum()),
            "both": int((alert_clf & alert_anom).sum())
        },
        "root_cause_counts": {
            name: int(np.sum(alert & (root == name)))
            for name in list(CATEGORIES[1:]) + ["unknown_anomaly"]
        },
        "top_anomalies": [
            {
                "row": int(i),
                "mahalanobis_sq": round(float(d2[i]), 3),
                "p_incident": round(float(p_inc[i]), 4),
                "root_cause": str(root[i]) if alert[i] else "none"
            }
            for i in np.argsort(-d2)[:5]
        ]
    }

    if "incident" in df.columns:
        y = df["incident"].to_numpy(dtype=int)
        P, R, F = precision_recall_f1(y, alert.astype(int))
        detected = alert & (y == 1)
        rc_acc = (
            float(np.mean(
                cat_pred[detected] ==
                df["category"].to_numpy(dtype=int)[detected]
            ))
            if detected.any() and "category" in df.columns else 0.0
        )
        report["evaluation"] = {
            "precision": round(P, 4),
            "recall": round(R, 4),
            "f1": round(F, 4),
            "root_cause_accuracy_on_detected": round(rc_acc, 4)
        }

    REPORTS.mkdir(exist_ok=True)
    output_path = REPORTS / args.output
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nSaved report: {output_path}")


if __name__ == "__main__":
    main()
