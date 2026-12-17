"""Offline numeric checks. Requires only Python 3.10+."""
import csv
from pathlib import Path
from statistics import mean, stdev
from math import isclose

root = Path(__file__).resolve().parent / "results"


def rows(name):
    with (root / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(a, b):
    if not isclose(float(a), float(b), abs_tol=1e-8):
        raise ValueError((a, b))


rates = rows("02_ablation/per_rate.csv")
seeds = rows("02_ablation/per_seed.csv")
table = rows("02_ablation/table2.csv")
main = rows("01_main/main.csv")
assert (len(rates), len(seeds), len(table), len(main)) == (240, 24, 8, 20)
for ds in ("mosi", "mosei"):
    for mode in ("ordinary", "Hard", "top_cr", "ee_cr"):
        def select(data):
            return [r for r in data if r["dataset"] == ds and r["mode"] == mode]
        summary, = select(table)
        group = select(seeds)
        assert {r["training_seed"] for r in group} == {"1111", "2222", "3333"}
        for key in ("Acc7", "Acc2_nonzero", "F1_nonzero", "MAE", "Corr"):
            values = [float(r[key]) for r in group]
            check(mean(values), summary["mean_" + key])
            check(stdev(values), summary["sd_" + key])
            for row in group:
                parts = [r for r in select(rates) if r["training_seed"] == row["training_seed"]]
                assert sorted(float(r["rate"]) for r in parts) == [i / 10 for i in range(10)]
                check(mean(float(r[key]) for r in parts), row[key])
                if mode == "ee_cr" and row["training_seed"] == "1111":
                    ref, = [r for r in main if r["dataset"] == ds and r["method"] == "EECR"]
                    check(row[key], ref[key])
print("Verified 240 rate rows, 24 runs, 8 ablation summaries and both EECR main rows.")
