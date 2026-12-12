"""Final validation for all eight AIOps ML lab tasks."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
R, M, D = ROOT / "reports", ROOT / "models", ROOT / "data"
results = []

def j(name):
    return json.loads((R / name).read_text())

def check(name, fn):
    try:
        ok = bool(fn())
    except Exception as exc:
        ok, name = False, f"{name} ({type(exc).__name__}: {exc})"
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}")

def rows(f):
    with open(D / f) as fh:
        return sum(1 for _ in fh) - 1

check("T1 data splits are 3600/1200/1200",
      lambda: [rows(f"{s}.csv") for s in ("train", "val", "test")] == [3600, 1200, 1200])

check("T2 R^2 > 0.9 and GD equals closed form",
      lambda: j("linreg.json")["r2_test"] > 0.9
      and j("linreg.json")["max_diff_gd_closed"] < 1e-4)

check("T2 ridge norm shrinks as lambda grows",
      lambda: all(a >= b for a, b in zip(
          j("linreg.json")["ridge_norms"],
          j("linreg.json")["ridge_norms"][1:])))

check("T3 logistic gradient verified and matches sklearn",
      lambda: j("logreg.json")["grad_check_rel_error"] < 1e-6
      and j("logreg.json")["max_diff_sklearn"] < 1e-3
      and (M / "logreg.npz").exists())

check("T4 metrics match sklearn and CV completed",
      lambda: all(j("metrics.json")["checks"].values())
      and len(j("metrics.json")["cv"]) == 5)

check("T5 PCA identities hold and AUC > 0.8",
      lambda: j("pca.json")["max_diff_eig_vs_svd"] < 1e-8
      and j("pca.json")["identity_gap"] < 1e-8
      and j("pca.json")["test_auc"] > 0.8)

check("T6 Gaussian detector correct and calibrated",
      lambda: j("gaussian.json")["max_diff_logpdf_scipy"] < 1e-8
      and j("gaussian.json")["test_auc"] > 0.95
      and j("gaussian.json")["val_normal_fpr"] < 0.01)

check("T7 MLP gradients verified and macro F1 > 0.85",
      lambda: j("mlp.json")["grad_check_rel_error"] < 1e-6
      and j("mlp.json")["test_macro_f1"] > 0.85
      and np.load(M / "mlp.npz")["W1"].shape == (8, 16))

check("T8 incident report produced with recall > 0.8",
      lambda: j("incident_report.json")["rows"] == 500
      and j("incident_report.json")["evaluation"]["recall"] > 0.8)

check("T8 scorer is deterministic",
      lambda: (R / "run_a.json").read_bytes()
      == (R / "run_b.json").read_bytes())

check("T8 unit tests pass",
      lambda: subprocess.run(
          [sys.executable, "-m", "pytest", "-q"],
          cwd=ROOT, capture_output=True
      ).returncode == 0)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
