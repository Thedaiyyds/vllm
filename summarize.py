"""Summarize the raw warm rounds without counting warmups or pooling server boots."""
import csv
import itertools
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")


def rows(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


print("Microseconds per launch; medians of 9 rounds, speedup = base / candidate")
for key, group in itertools.groupby(rows("final-micro.csv"), lambda r: tuple(r[k] for k in ("batch", "words", "length", "mode"))):
    group = list(group)
    assert len(group) == 9
    a, b = (st.median(float(r[k]) for r in group) for k in ("A_us", "B_us"))
    print(*key, f"{a:.3f}", f"{b:.3f}", f"{a/b:.3f}x")

for exp, n in [("e2e", 12), ("extended", 12), ("aa", 8)]:
    print(exp, "metric, median milliseconds A/B, median paired time saving %, min/max, positive rounds")
    values = rows(f"final-{exp}.csv")
    for key, by_case in itertools.groupby(values, lambda r: (r["batch"], r["phrases"])):
        pairs = {(int(r["round"]), r["arm"]):r for r in by_case if int(r["round"]) >= 0}
        assert len(pairs) == 2*n
        for metric in ("elapsed_ms", "after_first_step_ms"):
            a, b = ([float(pairs[i,arm][metric]) for i in range(n)] for arm in "AB")
            diff = [100*(1-y/x) for x, y in zip(a, b)]
            print(*key, metric, *(f"{v:.3f}" for v in (st.median(a), st.median(b), st.median(diff), min(diff), max(diff))), sum(v>0 for v in diff), "/",n)

runs = ["A1", "B1", "B2", "A2"]
if all((root / f"http-{run}.csv").exists() for run in runs):
    print("HTTP elapsed ms; each column is the median of eight warm requests in an independent server boot")
    for nwords in (64,256):
        timings = {}
        for run in runs:
            r = [x for x in rows(f"http-{run}.csv") if int(x["phrases"]) == nwords and int(x["round"]) >= 0]
            assert len(r) == 8
            timings[run] = st.median(float(x["elapsed_ms"]) for x in r)
        print(nwords, " ".join(f"{k}={v:.3f}" for k,v in timings.items()),
              "paired time savings(%)", *[f"{100*(1-timings['B'+i]/timings['A'+i]):.3f}" for i in "12"])

if (root / "http-switch.csv").exists():
    values = rows("http-switch.csv")
    print("Interleaved HTTP; 12 randomized triads, A and C baseline, B candidate")
    for case in ("short64", "long24", "long192"):
        r = {(int(x["round"]), x["arm"]):float(x["elapsed_ms"]) for x in values if x["case"] == case and int(x["round"]) >= 0}
        assert len(r)==36
        a,b,c = ([r[i,arm] for i in range(12)] for arm in "ABC")
        primary = [100*(1-bb/aa) for aa,bb in zip(a,b)]
        aa = [100*(1-cc/base) for base,cc in zip(a,c)]
        rank = sorted(primary)
        # For 12 iid continuous pairs [3rd,10th] is a 96.14% sign interval.
        print(case, "A/B/C ms", *(f"{st.median(v):.3f}" for v in (a,b,c)),
              "paired A/B savings %, median, range, sign interval", *(f"{v:.3f}" for v in (st.median(primary),min(primary),max(primary),rank[2],rank[9])),
              "wins",sum(x>0 for x in primary), "A/A median and range %", *(f"{v:.3f}" for v in (st.median(aa),min(aa),max(aa))))

if all((root / f"long-{run}.csv").exists() for run in runs):
    timings = {}
    for run in runs:
        rr = [x for x in rows(f"long-{run}.csv") if int(x["round"]) >= 0]
        assert len(rr) == 8 and all(x["phrases"] == "192" for x in rr)
        timings[run] = st.median(float(x["elapsed_ms"]) for x in rr)
    print("192 long phrases, independent HTTP boots, ms", " ".join(f"{k}={v:.3f}" for k,v in timings.items()),
          "paired savings(%)", *[f"{100*(1-timings['B'+i]/timings['A'+i]):.3f}" for i in "12"])
