"""Re-run the synthetic pilot using the native CLI. Requires NumPy; no downloaded benchmark data.

    python tools/bench-group-intervals.py target/release/tabicl-anywhere path/to/regressor-v2-half.tirs
"""
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

Z95 = 1.6448536269514722


def rows(shared, split):
    sizes = {"train": [6] * 48, "holdout": [2, 3, 4, 8, 12] * 13, "test": [2, 3, 4, 8, 12] * 20}
    r = np.random.default_rng({"train": 81273, "holdout": 657331, "test": 90319}[split])
    n = len(sizes[split])
    g = np.repeat(np.arange(n), sizes[split])
    high = r.random(n) < .55
    x, z = (r.uniform(-2, 2, len(g)) for _ in range(2))
    mu = 12 + 2.5 * x + 1.7 * np.tanh(x * z) + .5 * z * z
    sigma = .55 + .4 / (1 + np.exp(-z)) + .35 * abs(x) / 2
    eps = r.standard_t(6, len(g)) * math.sqrt(4 / 6)
    u = r.standard_t(6, n)[g] * math.sqrt(4 / 6)
    rho = np.where(high[g], .76, .20) if shared else 0.
    y = mu + sigma * (np.sqrt(rho) * u + np.sqrt(1 - rho) * eps)
    return g, np.column_stack([x, z]), y

def write(path, g, x, y=None):
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["group", *(f"x{i}" for i in range(x.shape[1])), *(["y"] if y is not None else [])])
        for i in range(len(g)):
            out.writerow([g[i], *x[i], *([y[i]] if y is not None else [])])


def aggregate(values, groups):
    out = {}
    for g, v in zip(groups, values):
        out[g] = out.get(g, 0.) + v
    return out


def summarize(lo, hi, actual):
    inside = [(a <= t <= b) for a, b, t in zip(lo, hi, actual)]
    width = np.asarray(hi) - np.asarray(lo)
    penalty = 20 * (np.maximum(np.asarray(lo) - actual, 0) + np.maximum(actual - np.asarray(hi), 0))
    p, n = np.mean(inside), len(inside)
    k = 1.96
    d = 1 + k*k/n
    center = (p+k*k/(2*n))/d
    half = k*math.sqrt(p*(1-p)/n+k*k/(4*n*n))/d
    return dict(covered=int(sum(inside)), groups=n, coverage_ci=[center-half, center+half], width=width.mean(), score=(width+penalty).mean())


def run(bin_path, weights, shared, work):
    def cli(*args):
        p = subprocess.run([bin_path, *map(str, args), "--threads", "2"], check=True, text=True, capture_output=True)
        return p.stdout, p.stderr

    g, hx, hy = rows(shared, "holdout")
    # Reserve 25 independent groups for dependence estimation and 40 for coverage calibration.
    dep = g < 25
    path = {k: work / (k + ".csv") for k in ["train", "dep", "cal", "test"]}
    g0, x0, y0 = rows(shared, "train")
    gt, xt, yt = rows(shared, "test")
    tags = lambda label, g: [f"{label}{i:03}" for i in g]
    train_id, dep_id, cal_id, test_id = (tags(a, b) for a, b in [("train", g0), ("dep", g[dep]), ("cal", g[~dep]), ("test", gt)])
    write(path["train"], train_id, x0, y0)
    write(path["dep"], dep_id, hx[dep], hy[dep])
    write(path["cal"], cal_id, hx[~dep], hy[~dep])
    write(path["test"], test_id, xt)
    t0 = time.perf_counter()
    native, notes = cli("group-intervals", weights, path["train"], path["dep"], path["cal"], path["test"], "--target", "y", "--group", "group")
    grouped_ms = 1000 * (time.perf_counter() - t0)
    print(notes.strip(), file=sys.stderr)
    n = list(csv.DictReader(io.StringIO(native)))
    truths = aggregate(yt, test_id)
    actual = np.array([truths[r["group"]] for r in n])
    coupled = summarize([float(r["low90"]) for r in n], [float(r["high90"]) for r in n], actual)
    # Matched zero-dependence baseline: same row model and calibration split, different total scale.
    # Strip group metadata before the usual fit, just like group-intervals.
    training = work / "row-train.csv"
    lines = list(csv.reader(io.StringIO(path["train"].read_text())))
    with training.open("w", newline="") as f:
        csv.writer(f).writerows(r[1:] for r in lines)
    cache = work / "regression.tirs"
    cli("fit", weights, training, "--target", "y", cache, "--estimators", "1", "--kv", "i16")

    def total_scale(file, names):
        raw, _ = cli("predict", weights, cache, file, "--resident")
        q = np.loadtxt(io.StringIO(raw), skiprows=1, delimiter=",")
        means = aggregate(q[:, 0], names)
        sd2 = aggregate(((q[:, 3] - q[:, 2]) / (2 * Z95)) ** 2, names)
        return means, {k: math.sqrt(v) for k, v in sd2.items()}

    cm, cs = total_scale(path["cal"], cal_id)
    truth_cal = aggregate(hy[~dep], cal_id)
    errors = sorted(abs(truth_cal[k] - m) / cs[k] for k, m in cm.items())
    c = errors[math.ceil(.9 * (len(errors) + 1)) - 1]
    tm, ts = total_scale(path["test"], test_id)
    order = [r["group"] for r in n]
    independent = summarize([tm[k] - c * ts[k] for k in order], [tm[k] + c * ts[k] for k in order], actual)
    print(json.dumps(dict(shared=shared, grouped=coupled, independence=independent, cli_ms=round(grouped_ms, 1))))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    for shared in (True, False):
        with tempfile.TemporaryDirectory() as tmp:
            run(*(str(Path(v).resolve()) for v in sys.argv[1:]), shared, Path(tmp))
