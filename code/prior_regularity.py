"""Sections 3 and 4 of the paper: the attaining system of Theorem 2 and the example of Section 4.1.

Checks:
  1. Theorem 2, attaining system (state j delivers with probability c = min(1, 1/beta) in its own
     state and beta' = min(beta, 1) elsewhere, beta = (1-t)/(t(n+K-2))), for K in {1, 11/10, 2, 7, n, n^2},
     t = 2/5 with n = 2..31, and t in {1/20, 1/10, 1/2, 9/10} with n = 2..16:
     (a) exact: the local priors (weight K on the deleted state, 1 elsewhere) satisfy every
         retained rejection inequality with equality, their exposure equals
         alpha_0 = min(1/(t(n+K-1)), (n+K-2)/((1-t)(n+K-1))) of Theorem 6, and the uniform prior
         satisfies every inequality with reduction D_K, with equality;
     (b) floating point, for t = 2/5: the largest common rejection margin of the joint problem
         (a linear program) is zero at d = D_K and c (d - D_K)/n < 0 at d = D_K - 1/10000, as the
         summation argument predicts. For K = 1, D_K = 0 and the trial at -1/10000 is outside the
         model (d < 0); it only checks the algebra.
  2. Example of Section 4.1 (n = 3, K = 2, t = 2/5, certain delivery), exact: the local priors
     (2,1,1) and rotations make every retained inequality bind, and the smallest reduction for
     the joint explanation is 1/7, attained by the uniform prior.
Writes results/prior_regularity.out and results/prior_regularity.csv.
"""
import csv
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def matching_example(n, K, t):
    """Delivery e[j][s], gross return u[j][s] of the attaining system: state j is the good state of regime j."""
    beta = (1 - t) / (t * (n + K - 2))
    c = min(F(1), 1 / beta)                   # delivery in the good state
    bp = min(beta, F(1))                      # delivery in the other states
    assert c * (1 - t) == t * (n + K - 2) * bp
    e = [[c if s == j else bp for s in range(n)] for j in range(n)]
    u = [[F(1) if s == j else F(0) for s in range(n)] for j in range(n)]
    return c, bp, e, u


def gain(q, e, u, j, t, d):
    """Unnormalized gain from investing in regime j: q . (e_j ((1-d) u_j - t))."""
    return sum(q[s] * e[j][s] * ((1 - d) * u[j][s] - t) for s in range(len(q)))


def joint_margin(e, u, t, d):
    """max over priors q of min over regimes of -q.(e_j((1-d)u_j - t)) (floating point LP)."""
    n = len(e)
    G = np.array([[float(e[j][s] * ((1 - d) * u[j][s] - t)) for s in range(n)] for j in range(n)])
    # variables q (n), m; maximize m subject to G q + m <= 0, sum q = 1
    res = linprog(np.r_[np.zeros(n), -1], A_ub=np.c_[G, np.ones(n)], b_ub=np.zeros(n),
                  A_eq=[np.r_[np.ones(n), 0]], b_eq=[1], bounds=[(0, None)] * n + [(None, None)],
                  method="highs")
    assert res.success
    return res.x[-1]


def main():
    out = []
    log = out.append
    rows = [["n", "K", "t", "c", "beta_prime", "trial_d", "alpha_0", "LP_margin", "predicted_margin"]]
    count = 0
    for t in [F(1, 20), F(1, 10), F(2, 5), F(1, 2), F(9, 10)]:
        for n in range(2, 32 if t == F(2, 5) else 17):
            for K in [F(1), F(11, 10), F(2), F(7), F(n), F(n * n)]:
                DK = (1 - t) * (K - 1) / (n + K - 2)
                c, bp, e, u = matching_example(n, K, t)
                alpha0 = min(1 / (t * (n + K - 1)), (n + K - 2) / ((1 - t) * (n + K - 1)))
                for k in range(n):                       # deleted experiment k
                    q = [K if s == k else F(1) for s in range(n)]
                    tot = sum(q)
                    for j in range(n):
                        if j != k:
                            assert gain(q, e, u, j, t, 0) == 0                          # binds
                            assert sum(q[s] * e[j][s] for s in range(n)) / tot == alpha0  # exposure
                uni = [F(1, n)] * n
                for j in range(n):
                    assert gain(uni, e, u, j, t, DK) == 0
                # summing the joint inequalities: (1-d-t) c - t beta' (n-1) <= 0 gives d >= D_K
                assert 1 - t - t * bp * (n - 1) / c == DK
                count += 1
                if t != F(2, 5) or n < 3:
                    continue
                for h in (DK, DK - F(1, 10000)):
                    margin = joint_margin(e, u, t, h)
                    pred = float(c * (h - DK)) / n   # uniform prior: gain_j = c (D_K - h)/n in every regime
                    assert abs(margin - pred) < 1e-8
                    rows.append([n, float(K), float(t), float(c), float(bp), float(h), float(alpha0), margin, pred])
    log("Attaining system of Theorem 2, K in {1, 11/10, 2, 7, n, n^2}; t = 2/5 with n = 2..31, and")
    log("  t in {1/20, 1/10, 1/2, 9/10} with n = 2..16:")
    log(f"  {count} systems: exact check of the local priors (binding, exposure alpha_0 of Theorem 6), of the")
    log("  uniform prior at D_K, and of d >= D_K from the summed inequalities. For t = 2/5 and n >= 3 the")
    log("  joint LP margin is 0 at D_K and c (d - D_K)/n < 0 at d = D_K - 1/10000, within 1e-8 (floating point).")
    log("")
    # Example of Section 4.1
    t = F(2, 5)
    n, K = 3, F(2)
    e = [[F(1)] * 3 for _ in range(3)]
    u = [[F(1) if s == j else F(1, 5) for s in range(3)] for j in range(3)]
    for k in range(3):
        q = [K if s == k else F(1) for s in range(3)]
        for j in range(3):
            if j != k:
                assert gain(q, e, u, j, t, 0) == 0
    # joint: (1-d) (1/5 + 4/5 q_j) <= 2/5 for all j; the smallest max_j q_j is 1/3
    d_star = 1 - t / (F(1, 5) + F(4, 5) * F(1, 3))
    assert d_star == F(1, 7)
    assert all(gain([F(1, 3)] * 3, e, u, j, t, d_star) == 0 for j in range(3))
    assert all(gain([F(1, 3)] * 3, e, u, j, t, d_star - F(1, 1000)) > 0 for j in range(3))
    DK = (1 - t) * (K - 1) / (n + K - 2)
    Dalpha = (1 - t) / (1 + (n - 1) * t)
    alpha0 = 1 / (t * (n + K - 1))
    log("Example of Section 4.1 (n = 3, K = 2, t = 2/5, alpha = 1), exact:")
    log(f"  D_K = {DK}, D_alpha = {Dalpha}, alpha_0 = {alpha0}; the system with returns 1 and 1/5 has")
    log(f"  binding local priors (2,1,1) and rotations, exposure 1, and smallest joint reduction {d_star}.")
    log("")
    log("All checks passed.")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "prior_regularity.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    text = "\n".join(out) + "\n"
    (RESULTS / "prior_regularity.out").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
