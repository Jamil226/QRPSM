#!/usr/bin/env python3
"""Replicate Bayrak & Demir (2018) Tables 1-4; write JSON + CSV."""
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qrpsm import basis, replication as rep  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results" / "prototype"


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = {}
    comparisons = {
        "table1_ex1_case1_published_convention": rep.compare_table(
            rep.TABLE1, rep.table1_term, convention="published", kmax=9),
        "table1_ex1_case1_standard_caputo": rep.compare_table(
            rep.TABLE1, rep.table1_term, convention="caputo"),
        "table2_ex1_case2": rep.compare_table(rep.TABLE2, rep.table2_term),
        "table3_ex2_case1": rep.compare_table(rep.TABLE3, rep.table3_term),
        "table4_ex2_case2": rep.compare_table(rep.TABLE4, rep.table4_term),
    }
    all_rows = []
    for name, comp in comparisons.items():
        out[name] = {k: comp[k] for k in
                     ("n_entries", "n_match_rounding", "max_abs_diff")}
        for row in comp["rows"]:
            all_rows.append(dict(table=name, **row))
        print(f"{name}: {comp['n_match_rounding']}/{comp['n_entries']} "
              f"match to rounding, max |diff| = {comp['max_abs_diff']:.3e}")

    # True errors at alpha=1, beta=2 (exact solutions known), x=0.2
    true_errors = []
    for t in rep.TS:
        for M in range(0, 7):
            approx = float(basis.ex1_u(0.2, t, 1.0, 2.0, M, kmax=40))
            true_errors.append(dict(
                example=1, x=0.2, t=t, M=M,
                consecutive_next_term=rep.table1_term(
                    M + 1, 1.0, 2.0, t=t, convention="published", kmax=40),
                true_error=abs(approx - math.exp(0.2 + t))))
        approx2 = float(basis.ex2_u(0.2, t, 1.0, 2.0))
        true_errors.append(dict(
            example=2, x=0.2, t=t, M=4, consecutive_next_term=None,
            true_error=abs(approx2 - math.exp(0.2 * t))))
    out["true_errors_integer_order"] = true_errors
    out["notes"] = [
        "x=0.2 fixed in all published tables; rows are t=0.2,0.4,0.6,0.8 "
        "(verified from PDF word coordinates).",
        "Table 1 published values use k=2m..9 in the e^x series, not the "
        "standard Caputo D_x^{m beta} e^x series (k from ceil(m beta)).",
        "Table 2 (2,1) row is not reproduced by the stated formula; "
        "published values are smaller (max diff 1.93e-4).",
    ]
    out["wall_seconds"] = time.time() - t0
    (RESULTS / "replication.json").write_text(json.dumps(out, indent=2))
    with open(RESULTS / "replication_tables.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {RESULTS}/replication.json and replication_tables.csv "
          f"in {out['wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
