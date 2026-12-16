"""Section 5 of the paper: the cycle of offers, passive and strategic delivery.

Checks, for the cycle with n states and payoff ratio r:
  1. Proposition 9 (passive delivery): n * V_p = 1 / sigma_{n-1}(r).
     (a) exact: the rotated construction of the proof, in rational arithmetic;
     (b) floating point: the minimum over all buyer plans, one linear program per plan.
  2. Theorem 10 and Proposition 11 (strategic delivery): n * V_s = 1 / (2T).
     (a) exact: the closed form of T in Proposition 11 against the definition of T, and the two
         equilibrium constructions of the proof, with every obedience condition of the buyer and of
         the intermediary checked in rational arithmetic;
     (b) floating point: the chain program of Theorem 10 solved as a linear program;
     (c) floating point: the full equilibrium linear program written from the definition of the game,
         with one variable for each buyer plan, state and pair of delivery recommendations to the
         intermediary, and no symmetry assumed.
  3. The jump of the strategic distance at r = 1/2 (Proposition 11), exact.

Notation as in the paper: sigma_k(r) = 1 + r + ... + r^(k-1). States and regimes are 0, ..., n-1,
regime j delivers in states j (high return) and j+1 (low return), indices modulo n. Delivery is
"standard" (probability 1/2) or "expanded" (probability 1).
Writes results/cycle_distances.out and results/cycle_distances.csv.
"""
import csv
import itertools
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
TOL = 1e-7


def sigma(k, r):
    """sigma_k(r) = sum_{i<k} r^i (zero for k = 0)."""
    return sum(r ** i for i in range(k))


# ---------------------------------------------------------------- chain value T

def chain_value_closed(n, r):
    """T of Theorem 10, from the closed form (eq. Tclosed) of Proposition 11 for r < 1/2 (exact if r is a Fraction)."""
    if r >= F(1, 2):
        return sigma(n - 1, r) + 1 / (2 * (1 - r))
    # p = largest integer in {0, ..., n-2} with (2r) + (2r)^2 + ... + (2r)^p <= 1
    p = 0
    while p + 1 <= n - 2 and sum((2 * r) ** i for i in range(1, p + 2)) <= 1:
        p += 1
    R = 1 - sum((2 * r) ** i for i in range(1, p + 1))       # standard mass left after position p
    return sigma(p + 1, 2 * r) + (r * (2 * r) ** p + R / 2) * sigma(n - 2 - p, r)


def chain_greedy(n, r):
    """The chain (xi, zeta) of Proposition 11 for r < 1/2, exact."""
    m = n - 1
    xi, zeta, budget = [F(1)], [F(0)], F(1)
    for i in range(1, m):
        z = min(2 * r * xi[-1], budget)
        budget -= z
        zeta.append(z)
        xi.append(r * xi[-1] + z / 2)
    return xi, zeta


def chain_value_lp(n, r):
    """T for r < 1/2 from the linear program in Theorem 10 (floating point)."""
    m = n - 1
    if m == 1:
        return 1.0
    nv = 2 * m                      # xi_0..xi_{m-1}, zeta_0..zeta_{m-1}
    A, b = [], []
    row = np.zeros(nv); row[m + 1:] = 1; A.append(row); b.append(1.0)      # sum zeta <= 1
    for i in range(1, m):
        row = np.zeros(nv); row[i] = 1; row[i - 1] = -r; row[m + i] = -.5   # xi_i <= r xi_{i-1} + zeta_i/2
        A.append(row); b.append(0.0)
        row = np.zeros(nv); row[m + i] = 1; row[i] = -1                    # zeta_i <= xi_i
        A.append(row); b.append(0.0)
    bounds = [(1, 1)] + [(0, None)] * (m - 1) + [(0, 0)] + [(0, None)] * (m - 1)
    c = np.zeros(nv); c[:m] = -1
    res = linprog(c, A_ub=np.array(A), b_ub=b, bounds=bounds, method="highs")
    assert res.success
    return -res.fun


# ---------------------------------------------------------------- exact constructions

def check_equilibrium(n, r, mass, sender=True):
    """Check a joint distribution of (buyer plan, state, recommendation pair) exactly.

    mass maps (plan, state, (h_high, h_low)) to an unnormalized rational mass; plan is a 0/1 tuple
    (1 = invest on receipt in that regime); h = 1 is expanded and h = 0 standard delivery, for the
    regime in which the state is high (regime = state) and the one in which it is low
    (regime = state - 1). Returns n times the largest investment probability over regimes.
    """
    total = sum(mass.values())
    w = {0: F(1, 2), 1: F(1)}
    # buyer: for each plan and regime, delivered high mass minus r times delivered low mass
    plans = {key[0] for key in mass}
    for plan in plans:
        for j in range(n):
            hi = sum(v * w[rec[0]] for (pl, s, rec), v in mass.items() if pl == plan and s == j)
            lo = sum(v * w[rec[1]] for (pl, s, rec), v in mass.items() if pl == plan and s == (j + 1) % n)
            gain = hi - r * lo
            if plan[j] == 1:
                assert gain >= 0, ("purchase not optimal", plan, j)
            else:
                assert gain <= 0, ("rejection not optimal", plan, j)
    # intermediary: in state s and with recommendation pair rec, for its high regime s and its low
    # regime s-1, the probability of investment on receipt is <= 1/2 if expanded, >= 1/2 if standard
    for s in range(n if sender else 0):
        for rec in itertools.product((0, 1), repeat=2):
            for role, regime in ((0, s), (1, (s - 1) % n)):
                buy = sum(v for (pl, st, rc), v in mass.items() if st == s and rc == rec and pl[regime] == 1)
                rej = sum(v for (pl, st, rc), v in mass.items() if st == s and rc == rec and pl[regime] == 0)
                if buy + rej == 0:
                    continue
                if rec[role] == 1:
                    assert buy <= rej, ("expansion not optimal", s, rec, role)
                else:
                    assert buy >= rej, ("standard delivery not optimal", s, rec, role)
    inv = []
    for j in range(n):
        x = sum(v * w[rec[0]] for (pl, s, rec), v in mass.items() if s == j and pl[j] == 1)
        x += sum(v * w[rec[1]] for (pl, s, rec), v in mass.items() if s == (j + 1) % n and pl[j] == 1)
        inv.append(x / total)
    assert len(set(inv)) == 1          # equal investment in every regime
    return n * max(inv)


def strategic_construction(n, r):
    """The equilibrium of the proof of Theorem 10 (attainment), exact; returns n * V_s."""
    mass = {}
    def add(key, v):
        if v:
            mass[key] = mass.get(key, F(0)) + v
    if r < F(1, 2):
        xi, zeta = chain_greedy(n, r)
        for j in range(n):                       # rotation with the single purchase at regime j
            plan = tuple(1 if i == j else 0 for i in range(n))
            for pos in range(n - 1):             # state j - pos carries xi_pos
                s = (j - pos) % n
                if pos == 0:
                    add((plan, s, (0, 1)), xi[0])                    # standard at the purchase
                else:
                    add((plan, s, (0, 1)), zeta[pos])                # standard on zeta
                    add((plan, s, (1, 1)), xi[pos] - zeta[pos])      # expanded on the rest
            # state j+1 carries zero mass
    else:
        for j in range(n):
            plan = tuple(1 if i == j else 0 for i in range(n))
            for pos in range(n - 1):
                s = (j - pos) % n
                add((plan, s, (0 if pos == 0 else 1, 1)), r ** pos)
        reject = tuple([0] * n)
        each = 1 / (2 * (1 - r))                 # all-rejection mass in every state
        p = 2 * (1 - r)                          # probability of standard high delivery there
        for s in range(n):
            add((reject, s, (0, 1)), each * p)
            add((reject, s, (1, 1)), each * (1 - p))
    return check_equilibrium(n, r, mass)


def passive_construction(n, r):
    """The rotated construction of Proposition 9, exact; returns n * V_p."""
    mass = {}
    for j in range(n):
        plan = tuple(1 if i == j else 0 for i in range(n))
        for pos in range(n - 1):
            mass[(plan, (j - pos) % n, (1, 1))] = r ** pos   # passive: delivery always certain
    return check_equilibrium(n, r, mass, sender=False)


# ---------------------------------------------------------------- floating point programs

def passive_lp(n, r):
    """Minimum over buyer plans of the total investment when all offers are delivered."""
    I = np.eye(n); J = np.roll(I, -1, axis=0)       # (J q)_j = q_{j+1}
    best = np.inf
    for b in itertools.product((0, 1), repeat=n):
        b = np.array(b)
        # reject: q_j - r q_{j+1} <= 0; invest: -(q_j - r q_{j+1}) <= 0
        res = linprog(b @ (I + J), A_ub=(1 - 2 * b[:, None]) * (I - r * J), b_ub=np.zeros(n),
                      A_eq=[np.ones(n)], b_eq=[1], method="highs")
        if res.success:
            best = min(best, res.fun)
    return best          # total investment over regimes; at the optimum it equals n * V_p


def strategic_lp(n, r):
    """Full equilibrium linear program for the strategic game, no symmetry assumed.

    Variables: mass of (plan, state, h_high, h_low) and the largest regime investment v.
    Minimizes v; returns n * v.
    """
    plans = list(itertools.product((0, 1), repeat=n))
    cols = [(p, s, hh, hl) for p in range(len(plans)) for s in range(n) for hh in (0, 1) for hl in (0, 1)]
    nc = len(cols) + 1
    w = (.5, 1.)
    rows = []
    # buyer obedience, one row per plan and regime
    buyer = {}
    for c, (p, s, hh, hl) in enumerate(cols):
        b = plans[p]
        j = s                       # s is the high state of regime s
        sign = 1 - 2 * b[j]         # reject: gain <= 0; invest: -gain <= 0
        buyer.setdefault((p, j), {})[c] = buyer.get((p, j), {}).get(c, 0) + sign * w[hh]
        j = (s - 1) % n             # s is the low state of regime s-1
        sign = 1 - 2 * b[j]
        buyer.setdefault((p, j), {})[c] = buyer.get((p, j), {}).get(c, 0) - sign * r * w[hl]
    rows.extend(buyer.values())
    # intermediary obedience, one row per state, recommendation pair and role
    for s in range(n):
        for hh in (0, 1):
            for hl in (0, 1):
                for role, regime, h in ((0, s, hh), (1, (s - 1) % n, hl)):
                    row = {}
                    for c, (p, st, a, bb) in enumerate(cols):
                        if st == s and a == hh and bb == hl:
                            x = plans[p][regime]
                            # expanded (h=1): buy - reject <= 0; standard (h=0): reject - buy <= 0
                            row[c] = (2 * h - 1) * (2 * x - 1)
                    rows.append(row)
    # investment in each regime <= v
    for j in range(n):
        row = {nc - 1: -1.0}
        for c, (p, s, hh, hl) in enumerate(cols):
            if plans[p][j] == 1:
                if s == j:
                    row[c] = row.get(c, 0) + w[hh]
                if s == (j + 1) % n:
                    row[c] = row.get(c, 0) + w[hl]
        rows.append(row)
    A = lil_matrix((len(rows), nc))
    for i, row in enumerate(rows):
        for c, v in row.items():
            A[i, c] = v
    cost = np.zeros(nc); cost[-1] = 1
    eq = np.ones((1, nc)); eq[0, -1] = 0
    res = linprog(cost, A_ub=A.tocsr(), b_ub=np.zeros(len(rows)), A_eq=eq, b_eq=[1], method="highs")
    assert res.success, res.message
    return n * res.fun


# ---------------------------------------------------------------- main

def main():
    out = []
    log = out.append
    ratios = [F(1, 50), F(1, 10), F(3, 20), F(1, 4), F(3, 10), F(2, 5), F(49, 100), F(4999, 10000),
              F(1, 2), F(11, 20), F(2, 3), F(3, 4), F(19, 20), F(99, 100)]
    log("Cycle of offers: passive and strategic delivery (Section 5)")
    log("")
    log("Exact checks (rational arithmetic), n = 2..9 and the ratios listed below:")
    count = 0
    for n in range(2, 10):
        for r in ratios:
            T = chain_value_closed(n, r)
            if r < F(1, 2):
                xi, zeta = chain_greedy(n, r)
                assert sum(xi) == T
                # the greedy chain satisfies the constraints of T
                assert xi[0] == 1 and zeta[0] == 0 and sum(zeta[1:]) <= 1
                for i in range(1, n - 1):
                    assert 0 <= zeta[i] <= xi[i] and xi[i] == r * xi[i - 1] + zeta[i] / 2
                if r <= F(1, 4):
                    assert T == sigma(n - 1, 2 * r)
            assert strategic_construction(n, r) == 1 / (2 * T)
            assert passive_construction(n, r) == 1 / sigma(n - 1, r)
            count += 1
    agree = 0
    for n in range(2, 31):                                  # closed form against the greedy chain
        for r in [F(k, 200) for k in range(1, 100)] + [F(1, 4), F(1, 2) - F(1, 10 ** 6)]:
            assert sum(chain_greedy(n, r)[0]) == chain_value_closed(n, r)
            agree += 1
    log(f"  closed form (Proposition 11(a)) = greedy chain of Step 7, exactly, on {agree} pairs, n = 2..30.")
    log(f"  {count} pairs (n, r): the closed form of T in Proposition 11 satisfies the constraints of")
    log("  Theorem 10, equals sigma_{n-1}(2r) for r <= 1/4, and both equilibrium constructions of the proof")
    log("  of Theorem 10 and the construction of Proposition 9 satisfy every obedience condition and give")
    log("  n*V_s = 1/(2T) and n*V_p = 1/sigma_{n-1}(r) exactly.")
    log("")
    log("Jump at r = 1/2 (Proposition 11), exact: limit of n*V_s as r rises to 1/2, value at r = 1/2")
    for n in range(2, 10):
        m = n - 1
        left = 3 - F(2) ** (3 - n)
        right = sigma(m, F(1, 2)) + 1
        assert right - left == F(2) ** (2 - n)          # T jumps up by 2^(2-n)
        # the closed form approaches `left` as r rises to 1/2
        near = chain_value_closed(n, F(1, 2) - F(1, 10 ** 9))
        assert abs(near - left) < F(1, 10 ** 6)
        log(f"  n = {n}: left limit {1 / (2 * left)}, value at 1/2 {1 / (2 * right)}")
    log("")
    rows = [["n", "r", "full_equilibrium_LP", "theorem_8", "chain_LP_or_formula", "passive_formula", "passive_LP"]]
    log("Floating point linear programs (HiGHS), tolerance 1e-7:")
    for n in range(2, 8):
        for r in ratios:
            rf = float(r)
            th = float(1 / (2 * chain_value_closed(n, r)))
            ch = .5 / chain_value_lp(n, rf) if r < F(1, 2) else th
            assert abs(ch - th) < TOL, (n, r, ch, th)
            full = strategic_lp(n, rf)
            assert abs(full - th) < TOL, (n, r, full, th)
            pf = float(1 / sigma(n - 1, r))
            pl = ""
            if r in (F(1, 50), F(3, 20), F(2, 3), F(19, 20)):
                pl = passive_lp(n, rf)
                assert abs(pl - pf) < TOL
            rows.append([n, rf, full, th, ch, pf, pl])
    log(f"  {len(rows) - 1} pairs (n, r), n = 2..7: the full equilibrium LP (no symmetry), the chain LP and")
    log("  the closed form agree; the passive enumeration over all plans agrees with Proposition 9 on")
    log("  the rows where it is filled in.")
    log("")
    log("Example of Section 5.4 (n = 5, r = 1/10):")
    log(f"  n*V_p = 1/sigma_4(1/10) = {float(1 / sigma(4, F(1, 10))):.5f}")
    log(f"  n*V_s = 1/(2 sigma_4(1/5)) = {float(1 / (2 * sigma(4, F(1, 5)))):.5f}")
    log("")
    log("All checks passed.")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "cycle_distances.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    text = "\n".join(out) + "\n"
    (RESULTS / "cycle_distances.out").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
