"""Section 4 of the paper: grid brackets for the joint supremum (Proposition 7).

For a mesh denominator M, the separator weights y run over the points of the simplex with
coordinates in multiples of 1/M, sorted in increasing order (the problem is symmetric under
relabelling the experiments). For fixed d and y the system of Theorem 5 is a linear feasibility
problem in the pattern masses mu_S and the aggregated deliveries e_Sj and returns b_Sj.
  lower bracket: the largest d (by bisection) at which some grid point gives a feasible system;
  upper bracket: the smallest d (by bisection on [0, min(D_K, D_alpha)]) at which no grid point
                 gives a feasible system after the right side of the separation
                 constraint is lowered to -n mu_S / M.
Floating point (SciPy HiGHS); the printed numbers carry solver tolerances and the bisection error
cap/2^steps, and are not rigorous certificates.

Usage: python3 -I joint_brackets.py [--n 3 --K 2 --t 0.4 --alpha 1 --M 6 --steps 9]
Without arguments it runs the two cases reported in the paper and writes results/joint_brackets.out.
"""
import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def sorted_grid(n, M):
    """Nondecreasing integer vectors of length n with sum M (the grid y * M)."""
    if n == 1:
        yield (M,)
        return
    for h in range(M // n + 1):
        for tail in sorted_grid(n - 1, M - n * h):
            yield (h,) + tuple(x + h for x in tail)


def constraints(n, K, t, alpha):
    """Rows A (A v <= 0) for the local and exposure constraints and the bounds b <= e <= mu.

    Per pattern S the variables are (mu_S, e_S1..e_Sn, b_S1..b_Sn); patterns are the 0/1 vectors
    of length n and x_Sk = 1 + (K-1) [k in S].
    """
    X = 1 + (K - 1) * np.array(list(product([0., 1.], repeat=n)))
    npat = len(X)
    width = 1 + 2 * n
    rows = []
    for j in range(n):
        e, b = 1 + j, 1 + n + j
        for k in range(n):
            if k == j:
                continue
            z = np.zeros((npat, width)); z[:, b] = X[:, k]; z[:, e] = -t * X[:, k]
            rows.append(z.ravel())                    # sum_S x_Sk (b_Sj - t e_Sj) <= 0
            z = np.zeros((npat, width)); z[:, 0] = alpha * X[:, k]; z[:, e] = -X[:, k]
            rows.append(z.ravel())                    # sum_S x_Sk (e_Sj - alpha mu_S) >= 0
        for hi, lo in ((e, 0), (b, e)):               # e_Sj <= mu_S and b_Sj <= e_Sj
            z = np.eye(width)[hi] - np.eye(width)[lo]
            rows.extend(np.kron(np.eye(npat), z))
    norm = np.tile(np.eye(width)[0], npat)            # sum_S mu_S = 1
    return np.array(rows), norm, npat


def bracket(n, K, t, alpha, M, steps):
    A, norm, npat = constraints(n, K, t, alpha)
    grid = [np.array(y) / M for y in sorted_grid(n, M)]

    def feasible(d, slack):
        for y in grid:
            # separation: sum_j y_j [(1-d) b_Sj - t e_Sj] >= -slack mu_S for every pattern S
            sep = np.kron(np.eye(npat), np.r_[-slack, t * y, (d - 1) * y])
            U = np.vstack([A, sep])
            for method in ("highs", "highs-ds", "highs-ipm"):   # retry if a solver is undecided
                res = linprog(0 * norm, A_ub=U, b_ub=np.zeros(len(U)), A_eq=[norm], b_eq=[1], method=method)
                if res.status in (0, 2):
                    break
            if res.status == 0:
                return True
            if res.status != 2:
                raise RuntimeError(res.message)
        return False

    cap = min((1 - t) * (K - 1) / (n + K - 2), (1 - t) / (1 + (n - 1) * t * alpha))
    result = []
    for slack in (0, n / M):
        lo, hi = 0.0, cap
        if slack and feasible(cap, slack):
            result.append(cap)                         # the upper bracket is the cap itself
            continue
        for _ in range(steps):
            d = (lo + hi) / 2
            if feasible(d, slack):
                lo = d
            else:
                hi = d
        result.append(hi if slack else lo)
    return result, cap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int)
    p.add_argument("--K", type=float, default=2.0)
    p.add_argument("--t", type=float, default=0.4)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--M", type=int, default=6)
    p.add_argument("--steps", type=int, default=9)
    a = p.parse_args()
    if a.n is not None:
        (lo, hi), cap = bracket(a.n, a.K, a.t, a.alpha, a.M, a.steps)
        print(f"n={a.n} K={a.K} t={a.t} alpha={a.alpha} M={a.M}: [{lo:.5f}, {hi:.5f}], min(D_K, D_alpha) = {cap:.5f}")
        return
    out = []
    log = out.append
    log("Grid brackets for the joint supremum (Proposition 7), n = 3, K = 2, t = 0.4; floating point.")
    log("D_K = 0.2, alpha_0 = 0.625; for alpha = 1 the example of Section 4.1 gives the lower bound 1/7 = 0.142857.")
    for alpha, M, steps in ((1.0, 6, 9), (1.0, 24, 14), (1.0, 60, 12), (0.5, 24, 14)):
        (lo, hi), cap = bracket(3, 2.0, 0.4, alpha, M, steps)
        log(f"  alpha = {alpha}, M = {M}, {steps} bisection steps: [{lo:.5f}, {hi:.5f}]"
            f"   (bisection error at most {cap / 2 ** steps:.5f})")
    log("")
    log("Done.")
    RESULTS.mkdir(exist_ok=True)
    text = "\n".join(out) + "\n"
    (RESULTS / "joint_brackets.out").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
