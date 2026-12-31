"""Independent logit equilibrium checks and single-thread dense kernel timings."""
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import scipy
from scipy.optimize import root
from scipy.linalg.blas import dgemv


def command(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def parity():
    p = np.array([4., 5., 6.])
    s = np.array([.2, .25, .1])
    h = np.array([[1,1,0],[1,1,0],[0,0,1]])
    c = p - 1/(1-s) - np.array([.1, .05, 0.])

    def shares(x):
        v = s*np.exp(p-x)
        return v/(1-s.sum()+v.sum())

    def foc(x):
        v = shares(x)
        return v + (h*(np.outer(v,v)-np.diag(v))) @ (x-c)

    fit = root(foc, p, tol=1e-12)
    assert fit.success
    for method in ("newton", "zeta"):
        data = json.loads(command("target/release/mergersim", "1", method,
                                  input="4,.2,1,1,.1\n5,.25,2,1,.05\n6,.1,3,3,0\n"))
        np.testing.assert_allclose(data["price"], fit.x, atol=1e-9, rtol=0)
        np.testing.assert_allclose(data["quantity"], shares(fit.x), atol=1e-10, rtol=0)
        np.testing.assert_allclose(data["cost"], c, atol=1e-12, rtol=0)
        np.testing.assert_allclose(data["delta_cs"], np.log(1-s.sum()+s@np.exp(p-fit.x)), atol=1e-9)
        assert max(abs(foc(np.array(data["price"])))) < 1e-11


def inputs():
    path = Path("benchmarks/auto1988.csv")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "5f8e697cc7f161b3d43bc5e8c720d577eaa6a01129cf9338abcd1630b2937f59"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    firm = np.array([int(r["firm_ids"]) for r in rows])
    p = np.array([float(r["prices"]) for r in rows])
    q = np.array([float(r["shares"]) for r in rows])
    post = np.where(firm == 18, 19, firm)
    ownership = np.equal.outer(post, post)
    margin = 1/(1-np.equal.outer(firm, firm)@q)
    # Independently verify full-precision counterfactuals on the observed market.
    feed = "".join(f"{x},{s},{i},{j},0\n" for x,s,i,j in zip(p,q,firm,post))
    for method in ("newton","zeta"):
        data = json.loads(command("target/release/mergersim","1",method,input=feed))
        x = np.array(data["price"])
        v = q*np.exp(p-x)
        v /= 1-q.sum()+v.sum()
        mark = x-p+margin
        np.testing.assert_allclose(mark-ownership@(v*mark),1.,atol=1e-9,rtol=0)
        np.testing.assert_allclose(data["quantity"],v,atol=1e-12,rtol=0)
    a = ownership*(np.outer(q,q)-np.diag(q))
    rng = np.random.default_rng(1995)
    margins = margin + rng.normal(0.,0.05,(10000,len(q)))
    # Common dyadic inputs make the FP64 reductions exactly representable.
    q = np.ldexp(np.rint(np.ldexp(q,32)),-32)
    a = np.ldexp(np.rint(np.ldexp(a,32)),-32)
    margins = np.ldexp(np.rint(np.ldexp(margins,12)),-12)
    with open("target/workload.bin","wb") as f:
        for x in (q,a,margins):
            x.astype("=f8").tofile(f)
    return q, np.asfortranarray(a), margins


def bench(q,a,margins):
    out = q.copy()
    times = []
    for trial in range(10):
        start = time.perf_counter()
        checksum = 0.
        for m in margins:
            dgemv(1., a, m, y=out, overwrite_y=1)
            out += q
            checksum += out.sum()
        times.append(time.perf_counter()-start)
    return dict(times=times[1:], checksum=float(checksum))


parity()
workload = inputs()
results = {name: json.loads(command("target/release/"+name)) for name in ("kernel","reference")}
results["scipy"] = bench(*workload)
for row in results.values():
    assert len(row["times"]) >= 7 and min(row["times"]) > 0
    assert row["checksum"] == results["kernel"]["checksum"] != 0
    row["median_seconds"] = statistics.median(row["times"])
    row["rust_speedup"] = row["median_seconds"]/results["kernel"]["median_seconds"]
results["input_sha256"] = hashlib.sha256(Path("target/workload.bin").read_bytes()).hexdigest()
results["host"] = dict(platform=platform.platform(), cpu=command("sysctl","-n","machdep.cpu.brand_string")
                       if platform.system()=="Darwin" else platform.processor(),
                       python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                       clang=command("clang","--version").splitlines()[0], rust=command("rustc","-V"))
results["workload"] = "BLP 1988, 150 products, 10000 dense FOC evaluations, one warmup, nine measured runs, Clang -O3"
output = json.dumps(results, indent=2, allow_nan=False)
print(output)
Path("benchmarks/results.json").write_text(output+"\n")
