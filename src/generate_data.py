import argparse
import numpy as np
import pandas as pd
from common import DATA, CATEGORIES

def simulate(n, seed):
    rng = np.random.default_rng(seed)
    load = rng.normal(0.0, 1.0, n)
    cpu = 45 + 12 * load + rng.normal(0, 4, n)
    req = 800 + 200 * load + rng.normal(0, 50, n)
    mem = 55 + 5 * load + rng.normal(0, 5, n)
    disk = 5 + 1.5 * load + rng.normal(0, 1, n)
    net = 0.5 + 0.1 * load + rng.normal(0, 0.15, n)
    cat = rng.choice(4, size=n, p=[0.88, 0.04, 0.04, 0.04])

    c1, c2, c3 = cat == 1, cat == 2, cat == 3
    cpu[c1] += rng.uniform(25, 40, c1.sum())
    disk[c1] += rng.uniform(1, 3, c1.sum())
    mem[c2] += rng.uniform(20, 35, c2.sum())
    gc = 20 + 0.8 * (mem - 55) + rng.normal(0, 3, n)
    gc[c2] += rng.uniform(30, 60, c2.sum())
    net[c3] += rng.uniform(1.5, 3.0, c3.sum())

    cpu = np.clip(cpu, 0, 100)
    mem = np.clip(mem, 0, 100)
    req = np.clip(req, 0, None)
    disk = np.clip(disk, 0, None)
    gc = np.clip(gc, 0, None)
    net = np.clip(net, 0, None)

    latency = (
        120 + 0.08 * req + 1.5 * cpu + 0.8 * gc
        + 40 * net + rng.normal(0, 10, n)
    )
    error = 0.5 + 0.005 * (latency - 200) + rng.normal(0, 0.1, n)
    error[c3] += rng.uniform(2, 5, c3.sum())
    error = np.clip(error, 0, None)

    df = pd.DataFrame({
        "cpu_util": cpu, "mem_util": mem, "req_rate": req,
        "disk_io_wait": disk, "gc_pause_ms": gc,
        "net_retrans": net, "p95_latency_ms": latency,
        "error_rate": error
    }).round(4)
    df["category"] = cat
    df["category_name"] = [CATEGORIES[c] for c in cat]
    df["incident"] = (cat > 0).astype(int)
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    DATA.mkdir(exist_ok=True)
    df = simulate(args.n, args.seed)
    idx = np.random.default_rng(args.seed + 1).permutation(len(df))
    n_train = int(0.6 * len(df))
    n_val = int(0.2 * len(df))
    parts = {
        "train": idx[:n_train],
        "val": idx[n_train:n_train + n_val],
        "test": idx[n_train + n_val:]
    }
    for name, indices in parts.items():
        frame = df.iloc[indices].reset_index(drop=True)
        frame.to_csv(DATA / f"{name}.csv", index=False)
        print(
            f"{name:5s} rows={len(frame):5d} "
            f"incidents={int(frame.incident.sum()):4d} "
            f"({frame.incident.mean():.1%})"
        )

if __name__ == "__main__":
    main()
