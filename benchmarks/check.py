"""Full-panel estimation, merger parity and in-process FP64 comparisons."""

import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

for key in (
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np
import scipy
from scipy.linalg.blas import dgemv
from scipy.optimize import root

TARGET = Path("target")
DIGESTS = {
    "blp_products.csv": "d203985e5caf6fbcf518ef4ca81748b06f749a3822277dddf8e77bc004859a01",
    "blp_agents.csv": "40d0c6c0fcdaf6ae2b238f89d4ae7674f9419c81191908bd5c0cf86605a05cc8",
}


def command(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def cli(*args, **kwargs):
    return json.loads(command("target/release/mergersim", *args, **kwargs))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, shape):
    path = Path("data") / name
    assert digest(path) == DIGESTS[name]
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert (len(rows), len(rows[0])) == shape
    markets = defaultdict(list)
    for row in rows:
        assert all(v and v.lower() != "nan" for v in row.values())
        markets[int(row["market_ids"])].append(row)
    assert list(markets) == list(range(1971, 1991))
    return markets


def column(rows, key, kind=float):
    return np.array([kind(row[key]) for row in rows])


def compare(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)


def empirical(products, agents):
    rows = [row for market in products.values() for row in market]
    p, q = column(rows, "prices"), column(rows, "shares")
    year = column(rows, "market_ids", int)
    outside = 1 - np.bincount(year, weights=q)[year]
    y = np.log(q / outside)
    x = np.column_stack(
        [-p, np.ones(len(p)), *(column(rows, k) for k in ("hpwt", "air", "mpd"))]
    )
    z = np.column_stack(
        [x[:, 1:], *(column(rows, f"demand_instruments{i}") for i in range(8))]
    )
    projected = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    params = np.linalg.lstsq(projected, y, rcond=None)[0]
    # Independent product-level influence and annual totals for the IV estimator.
    influence = np.linalg.pinv(projected)
    scores = influence * (y - x @ params)
    totals = np.stack([scores[:, year == t].sum(axis=1) for t in products], axis=1)
    cov = totals @ totals.T * len(products) / (len(products) - 1)
    path = "data/blp_products.csv"
    iv = cli("estimate", path, "crv1")
    compare(params, iv["parameters"])
    compare(cov, np.reshape(iv["covariance"], cov.shape))
    residual = y - x @ params
    # For IV the hat matrix is oblique. CR2 uses the residual maker times its transpose.
    h = x @ influence
    residual_maker = np.eye(len(x)) - h
    hc2 = scores / np.linalg.norm(residual_maker, axis=1)
    hc3 = scores / np.diag(residual_maker)
    cr2, cr3 = [], []
    for t in products:
        block = residual_maker[year == t]
        vals, vecs = np.linalg.eigh(block @ block.T)
        e = residual[year == t]
        b = influence[:, year == t]
        cr2.append(b @ vecs @ ((vecs.T @ e) / np.sqrt(vals)))
        cr3.append(b @ np.linalg.solve(block[:, year == t], e))
    hac = totals @ totals.T
    for lag in (1, 2):
        cross = totals[:, lag:] @ totals[:, :-lag].T
        hac += (cross + cross.T) * (1 - lag / 3)
    expected = {
        "hc0": scores @ scores.T,
        "hc1": scores @ scores.T * len(x) / (len(x) - x.shape[1]),
        "hc2": hc2 @ hc2.T,
        "hc3": hc3 @ hc3.T,
        "crv1": cov,
        "crv2": np.transpose(cr2) @ cr2,
        "crv3": np.transpose(cr3) @ cr3,
    }
    expected["hac:2"] = hac
    differences = {}
    for name, reference in expected.items():
        fit = iv if name == "crv1" else cli("estimate", path, name)
        actual = np.reshape(fit["covariance"], reference.shape)
        compare(actual, reference)
        differences[name] = float(np.max(np.abs(actual - reference)))
    mixed = cli("estimate", path, "crv1", "data/blp_agents.csv")
    joint = cli("estimate", path, "crv1", "-", "joint")

    joint_mixed = cli("estimate", path, "crv1", "data/blp_agents.csv", "joint")

    # Recompute objective values from the original instrument spaces.
    def loss(z, e):
        return np.linalg.norm(np.linalg.qr(z)[0].T @ e) ** 2 / len(e)

    cost_x = np.column_stack(
        [x[:, 1:4], *(column(rows, k) for k in ("mpg", "space", "trend"))]
    )
    zs = np.column_stack(
        [cost_x, *(column(rows, f"supply_instruments{i}") for i in range(12))]
    )
    for fit, supply in ((mixed, False), (joint, True), (joint_mixed, True)):
        alpha, *coef = fit["parameters"]
        loading = coef.pop(0) if fit is not joint else 0.0
        delta, margins = [], []
        for t, market in products.items():
            mass = column(agents[t], "weights")
            mass /= mass.sum()
            mu = np.exp(
                loading * np.outer(column(agents[t], "nodes3"), column(market, "mpd"))
            )
            s = column(market, "shares")
            base = s / (1 - s.sum())
            for _ in range(32):
                base = s / ((mass / (1 + mu @ base)) @ mu)
            delta.extend(np.log(base))
            if supply:
                prob = base * mu
                prob /= 1 + prob.sum(axis=1, keepdims=True)
                f = column(market, "firm_ids", int)
                derivative = np.diag(s) - (prob.T * mass) @ prob
                margins.extend(np.linalg.solve(np.equal.outer(f, f) * derivative, s))
        objective = loss(z, delta + alpha * p - x[:, 1:] @ coef[:4])
        if supply:
            costs = p - np.array(margins) / alpha
            objective += loss(zs, costs - cost_x @ coef[4:])
        compare(objective, fit["objective"][-1])
    results = {
        "covariance_max_abs_diff": differences,
        "iv_parameter_max_abs_diff": float(max(abs(params - iv["parameters"]))),
    }
    for key, fit in (
        ("iv", iv),
        ("mixed", mixed),
        ("joint", joint),
        ("joint_mixed", joint_mixed),
    ):
        results[key] = {
            k: fit[k]
            for k in (
                "names",
                "parameters",
                "standard_errors",
                "instrument_rank",
                "singular_values",
            )
        }
        results[key]["objective"] = fit["objective"][-1]
    return results


def equilibrium(rows, year):
    firm = column(rows, "firm_ids", int)
    p, q = column(rows, "prices"), column(rows, "shares")
    post = np.where(firm == 18, 19, firm)
    h = np.equal.outer(post, post)
    margin = 1 / (1 - np.equal.outer(firm, firm) @ q)
    inside = q / q.sum()

    def hhi(ids):
        return 10000 * np.square(np.bincount(ids, weights=inside)).sum()

    def shares(x):
        v = q * np.exp(p - x)
        return v / (1 - q.sum() + v.sum())

    def foc(x):
        v = shares(x)
        mark = x - p + margin
        return mark - h @ (v * mark) - 1

    fit = root(foc, p, tol=1e-12)
    assert fit.success
    x = fit.x
    cs = np.log1p(q @ np.expm1(p - x))
    ps = (x - p + margin) @ shares(x) - margin @ q
    methods = ["zeta", "newton"] if year == 1988 else ["zeta"]
    for method in methods:
        data = cli("1", method, "data/blp_products.csv", str(year), "18", "19")
        compare(data["price"], x)
        compare(data["quantity"], shares(x))
        compare(data["cost"], p - margin)
        compare(data["delta_cs"], cs)
        compare(data["delta_ps"], ps)
        compare(data["hhi"], hhi(firm))
        compare(data["delta_hhi"], hhi(post) - hhi(firm))
        compare(foc(data["price"]), 0.0)
    return {
        "products": len(q),
        "inside_share": q.sum(),
        "hhi": hhi(firm),
        "delta_hhi": hhi(post) - hhi(firm),
        "delta_cs": cs,
        "delta_ps": ps,
        "max_price_change": max(x - p),
    }


def residuals(rows, grouped=False):
    firm = column(rows, "firm_ids", int)
    q = column(rows, "shares")
    post = np.where(firm == 18, 19, firm)
    a = np.equal.outer(post, post) * (np.outer(q, q) - np.diag(q))
    margin = 1 / (1 - np.equal.outer(firm, firm) @ q)
    rng = np.random.default_rng(1995)
    margins = margin + rng.normal(0.0, 0.05, (10000, len(q)))
    if grouped:
        order = np.argsort(post, kind="stable")
        _, counts = np.unique(post, return_counts=True)
        ends = np.cumsum(counts)
        starts = np.r_[0, ends[:-1]]
        q = q[order]
        m = np.ascontiguousarray(
            margins[:, order].reshape(-1, 16, len(q)).transpose(0, 2, 1)
        )
        with (TARGET / "grouped.bin").open("wb") as f:
            for arr in ([len(q), len(ends)], ends, q, m):
                np.asarray(arr, dtype="<f8").tofile(f)
        shares = q[None, :, None]
        out = np.empty_like(m)

        def grouped_run():
            np.multiply(shares, m, out=out)
            sums = np.add.reduceat(out, starts, axis=1)
            np.subtract(m, np.repeat(sums, counts, axis=1), out=out)
            np.subtract(1.0, out, out=out)
            np.multiply(out, shares, out=out)
            return out

        dense_result = (margins @ a.T)[:, order] + q
        compare(
            grouped_run().transpose(0, 2, 1).reshape(dense_result.shape), dense_result
        )
        return grouped_run
    with (TARGET / "dense.bin").open("wb") as f:
        for arr in ([len(q)], q, a, margins):
            np.asarray(arr, dtype="<f8").tofile(f)
    a = np.asfortranarray(a)
    out = np.empty_like(margins)

    def run():
        for m, row in zip(margins, out):
            dgemv(1.0, a, m, y=row, overwrite_y=1)
            row += q
        return out

    return run


def panel(products, agents, loading):
    markets = []
    with (TARGET / "panel.bin").open("wb") as f:
        for year, rows in products.items():
            q = column(rows, "shares")
            initial = q / (1 - q.sum())
            w = column(agents[year], "weights")
            assert len(w) == 200 and min(w) > 0
            w /= w.sum()
            mu = np.exp(
                loading * np.outer(column(agents[year], "nodes3"), column(rows, "mpd"))
            )
            for arr in ([len(q), len(w)], w, mu, q, initial):
                np.asarray(arr, dtype="<f8").tofile(f)
            markets.append((w, mu, q, initial, np.empty_like(q)))

    def run():
        for w, mu, q, initial, base in markets:
            base[:] = initial
            for _ in range(16):
                shares = base * ((w / (1 + mu @ base)) @ mu)
                base *= q / shares
        return markets

    return run


def local(products):
    blocks = []
    with (TARGET / "local.bin").open("wb") as f:
        for key in ("hpwt", "air", "mpd", "space"):
            values = [column(rows, key) for rows in products.values()]
            pairs = sum(len(x) * (len(x) - 1) for x in values)
            scale = math.sqrt(
                sum(np.square(np.subtract.outer(x, x)).sum() for x in values) / pairs
            )
            for x, rows in zip(values, products.values()):
                order = x.argsort()
                firms = np.unique(column(rows, "firm_ids", int), return_inverse=True)[
                    1
                ][order]
                for arr in ([len(x), scale], x[order], firms):
                    np.asarray(arr, dtype="<f8").tofile(f)
                blocks.append((x[order], firms, scale))
    out = np.empty((sum(len(x) for x, _, _ in blocks), 2))

    def run():
        index = 0
        for x, firms, scale in blocks:
            near = abs(np.subtract.outer(x, x)) < scale
            same = np.equal.outer(firms, firms)
            own = np.count_nonzero(near & same, axis=1)
            out[index : index + len(x), 0] = own - 1
            out[index : index + len(x), 1] = np.count_nonzero(near, axis=1) - own
            index += len(x)
        return out

    return run


def bench(name, run):
    times = []
    for _ in range(10):
        start = time.perf_counter_ns()
        for _pass in range(64 if name == "local" else 1):
            result = run()
        times.append((time.perf_counter_ns() - start) * 1e-6)
    if name == "panel":
        for w, mu, q, _, base in result:
            compare(base * ((w / (1 + mu @ base)) @ mu), q, 1e-12)
        result = np.concatenate([m[-1] for m in result])
    arrays = {"python": result.ravel()}
    samples = {"python": times[1:]}
    commands = {
        "rust": ["target/release/kernel"],
        "clang": ["target/release/reference"],
    }
    if shutil.which("Rscript"):
        commands["R"] = ["Rscript", "--vanilla", "benchmarks/reference.R"]
    for key, cmd in commands.items():
        samples[key] = json.loads(command(*cmd, name))
        arrays[key] = np.fromfile(TARGET / f"{key}.bin", dtype="<f8")
    checksum = math.fsum(arrays["rust"])
    engines = {}
    for key in [*commands, "python"]:
        values = arrays[key]
        timings = samples[key]
        assert values.shape == arrays["rust"].shape
        assert len(timings) == 9 and min(timings) > 0
        median = statistics.median(timings)
        total = math.fsum(values)
        error = float(np.max(np.abs(values - arrays["rust"])))
        assert error <= 1e-10 and abs(total - checksum) <= 1e-10, (
            key,
            error,
            total,
            checksum,
        )
        engines[key] = {
            "samples_ms": timings,
            "median_ms": median,
            "rust_speedup": median / statistics.median(samples["rust"]),
            "checksum": total,
            "checksum_diff": abs(total - checksum),
            "max_abs_diff": error,
        }
    return {
        "input_sha256": digest(TARGET / f"{name}.bin"),
        "outputs": len(arrays["rust"]),
        "engines": engines,
    }


def main():
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    products = load("blp_products.csv", (2217, 33))
    agents = load("blp_agents.csv", (4000, 8))
    fits = empirical(products, agents)
    annual = {y: equilibrium(rows, y) for y, rows in products.items()}
    iv = fits["iv"]
    bootstrap = cli(
        str(iv["parameters"][0]),
        "zeta",
        "data/blp_products.csv",
        "1988",
        "18",
        "19",
        str(iv["standard_errors"][0]),
        "10000",
    )
    # With no savings and recalibration at each alpha, welfare scales with 1 / alpha.
    inverse = np.array(bootstrap["inverse_alpha"])
    for stat in ("delta_cs", "delta_ps"):
        compare(bootstrap[stat], sorted(inverse * annual[1988][stat]))
    mac = platform.system() == "Darwin"
    host = {
        "platform": platform.platform(),
        "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if mac
        else platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "clang": command("clang", "--version").splitlines()[0],
        "rust": command("rustc", "-V"),
        "R": command("Rscript", "--version") if shutil.which("Rscript") else None,
    }
    if mac:
        host.update(
            memory_bytes=int(command("sysctl", "-n", "hw.memsize")),
            physical_cores=int(command("sysctl", "-n", "hw.physicalcpu")),
        )
    receipt = {
        "host": host,
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_sha256": DIGESTS,
        "estimates": fits,
        "annual": annual,
        "bootstrap": bootstrap,
        "workloads": {
            "local": "1971-1990, 64 passes of strict local IV counts, 4 pre-sorted characteristics",
            "dense": "1988, 10000 dense J by J FOCs at 150 products",
            "grouped": "same shocks and FOCs, sorted by firm, blocks of 16 draws",
            "panel": "1971-1990, 443400 agent-product pairs, 16 Berry updates per market",
        },
        "flags": {
            "rust": os.environ.get("RUSTFLAGS"),
            "clang": os.environ.get("CFLAGS"),
        },
        "warmups": 1,
        "runs": 9,
        "threads": 1,
        "dense": bench("dense", residuals(products[1988])),
        "local": bench("local", local(products)),
        "grouped": bench("grouped", residuals(products[1988], True)),
        "panel": bench(
            "panel", panel(products, agents, fits["mixed"]["parameters"][1])
        ),
    }
    (TARGET / "results.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    for name in ("dense", "grouped", "panel", "local"):
        print(
            name,
            {
                k: (v["median_ms"], v["rust_speedup"], v["max_abs_diff"])
                for k, v in receipt[name]["engines"].items()
            },
        )


if __name__ == "__main__":
    main()
