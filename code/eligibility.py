"""Section 5.6 of the paper: recording eligibility (Proposition 12).

With passive delivery and a uniform population, the recorded eligibility frequency of regime j is
q_j + q_{j+1} = 2/n. The program checks, for n = 3..30 and r = 1/10, whether some prior q satisfies
the rejection inequalities q_j <= r q_{j+1} and the recorded pair sums for the first 1, 2 or 3
adjacent regimes: feasible for one regime, infeasible for two or three.
  (a) exact: for one regime, the prior with mass 0 on state 0, 2/n on state 1 and the rest spread
      over the other states is checked in rational arithmetic;
  (b) floating point: a feasibility linear program for 1, 2 and 3 regimes. (Infeasibility for two
      regimes is proved in the paper; the program only confirms it.)
  (c) the tolerance threshold of Proposition 12(c) for n = 3, 4, 5 and five ratios: the witness of the
      proof is checked exactly at the threshold, and a linear program finds no explanation 1e-4 below it.
Writes results/eligibility.out and results/eligibility.csv.
"""
import csv
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def main():
    out = []
    log = out.append
    r = F(1, 10)
    rows = [["n", "adjacent_regimes", "feasible"]]
    for n in range(3, 31):
        # exact witness for one regime
        q = [F(0), F(2, n)] + [(1 - F(2, n)) / (n - 2)] * (n - 2)
        assert sum(q) == 1 and q[0] + q[1] == F(2, n) and q[0] <= r * q[1]
        I = np.eye(n); J = np.roll(I, -1, axis=0)
        for k in (1, 2, 3):
            res = linprog(np.zeros(n), A_ub=(I - float(r) * J)[:k], b_ub=np.zeros(k),
                          A_eq=np.vstack([np.ones(n), (I + J)[:k]]), b_eq=np.r_[1, np.full(k, 2 / n)],
                          method="highs")
            assert res.success == (k == 1), (n, k)
            rows.append([n, k, res.success])
    log("Recorded eligibility, r = 1/10, n = 3..30 (Proposition 12):")
    log("  one regime: feasible (exact witness and LP); two or three adjacent regimes: infeasible (LP).")
    log("")
    # Proposition 12(c): smallest tolerance tau for two adjacent regimes (states 0, 1, 2)
    log("Tolerance threshold of Proposition 12(c) (exact witness at the threshold, LP 1e-4 below it):")
    for n in (3, 4, 5):
        nu = F(2, n)
        for r in (F(1, 10), F(1, 4), F(1, 2), F(2, 3), F(9, 10)):
            if n == 3:
                tau = (1 - r) * (2 + r) / (3 * (1 + r + r * r))
                mu = r / (1 + r + r * r)
                q = [r * mu, mu, 1 - r * mu - mu]
                assert tau > nu * (1 - r) / (1 + r)
            else:
                tau = nu * (1 - r) / (1 + r)
                mu = (nu - tau) / (1 + r)
                q = [r * mu, mu, mu / r]
                q += [(1 - sum(q)) / (n - 3)] * (n - 3)
            assert min(q) >= 0 and sum(q) == 1
            assert q[0] <= r * q[1] and q[1] <= r * q[2]
            assert abs(q[0] + q[1] - nu) <= tau and abs(q[1] + q[2] - nu) <= tau
            # LP: is there an explanation with tolerance tau - 1e-4?
            tl = float(tau) - 1e-4
            rf = float(r)
            A = np.zeros((6, n)); b = np.zeros(6)
            A[0, 0], A[0, 1] = 1, -rf                       # q0 <= r q1
            A[1, 1], A[1, 2] = 1, -rf                       # q1 <= r q2
            for row, (i, sgn) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1)), start=2):
                A[row, i] = A[row, i + 1] = sgn            # |q_i + q_{i+1} - nu| <= tl
                b[row] = sgn * float(nu) + tl
            res = linprog(np.zeros(n), A_ub=A, b_ub=b, A_eq=[np.ones(n)], b_eq=[1], method="highs")
            assert res.status == 2, (n, r)
            log(f"  n = {n}, r = {r}: threshold {tau} = {float(tau):.6f}")
    log("")
    log("All checks passed.")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "eligibility.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    text = "\n".join(out) + "\n"
    (RESULTS / "eligibility.out").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
