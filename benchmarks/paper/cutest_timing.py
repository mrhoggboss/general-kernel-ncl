#!/usr/bin/env python3
"""Checks of a CUTEst timing run (benchmarks/paper/cutest_timing.sh), and the published CSVs with its times.

  python3 benchmarks/paper/cutest_timing.py <tasks.csv> <run outdir> <dest dir>

<tasks.csv> lists the timed (problem, configuration) rows: benchmarks/instances/cutest_timing.csv, every row whose status
was not a wall or kill status (max_time, MAXIMUM_WALLTIME_EXCEEDED, EXTERNAL_KILL) and whose time was below 3500 s. Each
timed row must equal its row in benchmarks/results/paper/cutest/ in every column but time; a row that does not is listed
and keeps its published values. Writes <dest>/spliced/ (the published CSVs with the time of every other timed row
replaced) and <dest>/report.txt (the checks, the new/published time ratios, the rows flagged, and the compilation time
spent in the tasks when the run recorded it).
"""
import csv, os, statistics, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PUB = f"{ROOT}/benchmarks/results/paper/cutest"
CONFIGS = ["W", "U6A", "S", "SP", "liftedkkt", "madnlp", "ipopt"]
SAME = ("nvar", "ncon", "n_eq", "status", "iter", "nfact", "viol", "obj", "n_outer", "dual_feas")


def rows(path):
    return {r["name"]: r for r in csv.DictReader(open(path))}


def q(v, p):  # nearest rank
    v = sorted(v)
    return v[round(p * (len(v) - 1))]


def report(tasksfile, run, dest):
    lines = []
    def pr(s=""):
        lines.append(s); print(s)
    want = {c: [] for c in CONFIGS}
    for l in open(tasksfile):
        l = l.strip()
        if l and not l.startswith("#") and l != "name,config":
            n, c = l.split(",")[:2]
            want[c].append(n)
    os.makedirs(f"{dest}/spliced", exist_ok=True)
    for c in CONFIGS:
        base = rows(f"{PUB}/cutest__{c}__ma57.csv")
        new = rows(f"{run}/cutest__{c}__ma57.csv")
        cf = f"{run}/compile__{c}__ma57.csv"
        comp = {n: float(r["compile_s"]) for n, r in rows(cf).items()} if os.path.exists(cf) else {}
        missing = [n for n in want[c] if n not in new]
        bad = {}
        for n in want[c]:
            if n in new:
                d = [(k, base[n][k], new[n][k]) for k in SAME if new[n][k] != base[n][k]]
                if d:
                    bad[n] = d
        ok = [n for n in want[c] if n in new and n not in bad]
        pr(f"{c}: tasks {len(want[c])}, rows {len(want[c]) - len(missing)}, identical {len(ok)}, "
           f"mismatches {len(bad)}, missing {len(missing)} {missing}")
        for n, d in bad.items():
            pr(f"  MISMATCH {n}: " + "; ".join(f"{k} {a} -> {b}" for k, a, b in d))
        rs = {n: float(new[n]["time"]) / float(base[n]["time"]) for n in ok if float(base[n]["time"]) > 0}
        v = list(rs.values())
        if v:
            pr(f"  new/published time over {len(v)} rows: median {statistics.median(v):.3f} p10 {q(v, .1):.3f} "
               f"p90 {q(v, .9):.3f} (min {min(v):.3f}, max {max(v):.3f})")
        if comp:
            cz = [comp[n] for n in ok if n in comp]
            pr(f"  compilation time inside the tasks: {sum(x > 0 for x in cz)} of {len(cz)} > 0 s, max {max(cz):.4f} s")
        fmt = lambda n: (f"{n} {float(base[n]['time']):.4g} -> {float(new[n]['time']):.4g} s (x{rs[n]:.3g}"
                         f"{', compile %.3g s' % comp[n] if n in comp else ''})")
        low = [n for n in rs if rs[n] < 0.1 and float(base[n]["time"]) > 1]
        high = [n for n in rs if rs[n] > 3]
        pr(f"  new/published < 0.1 at published > 1 s: {len(low)}" + "".join(f"\n    {fmt(n)}" for n in low))
        pr(f"  new/published > 3: {len(high)}" + "".join(f"\n    {fmt(n)}" for n in high))
        # the published CSV with only the time field (index 7) of the identical timed rows replaced
        src = open(f"{PUB}/cutest__{c}__ma57.csv").read().split("\n")
        out, keep = [src[0]], set(ok)
        for l in src[1:]:
            if l:
                fs = l.split(",")
                assert len(fs) == 12, (c, fs[0])
                if fs[0] in keep:
                    fs[7] = new[fs[0]]["time"]
                l = ",".join(fs)
            out.append(l)
        open(f"{dest}/spliced/cutest__{c}__ma57.csv", "w").write("\n".join(out))
    open(f"{dest}/report.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    report(*sys.argv[1:4])
