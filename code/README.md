# Programs for "The Limits of Bayesian Representation"

Python 3.11.0 with NumPy, SciPy and Matplotlib (versions in `../requirements.txt`). Each program can be run
from any folder in isolated mode (`python3 -I <path>/<name>.py`) and writes its printed output to
`../results/<name>.out`, relative to its own folder. Assertions must be enabled (do not use `python -O`): the
programs stop if a checked statement fails. All systems and games are constructed from the definitions of the
paper; no data are read. Run times are wall times of one run on a desktop computer.

Sections, theorems, propositions, lemmas and corollaries are those of the paper (they share one sequence of
numbers).

## `prior_regularity.py` (about 60 s)

Output: `results/prior_regularity.out`, `results/prior_regularity.csv`. Theorem 2, Theorem 6 and Section 4.1.

- Exact, for K in {1, 11/10, 2, 7, n, n^2}, with t = 2/5 and n = 2..31 and with t in {1/20, 1/10, 1/2, 9/10}
  and n = 2..16 (including cases with t(n + K - 1) < 1): the local explanations of the attaining system of
  Theorem 2 bind and have exposure alpha_0 = min{1/(t(n+K-1)), (n+K-2)/((1-t)(n+K-1))}; the uniform prior
  binds at D_K.
- Floating point, t = 2/5 and n >= 3: the largest common rejection margin of the joint problem is 0 at D_K and
  c (d - D_K)/n at d = D_K - 1/10000, with c the delivery in the good state (for K = 1 this trial has d < 0
  and checks the algebra only).
- Exact: the example of Section 4.1 (local priors (2,1,1), required reduction 1/7).

## `joint_brackets.py` (about 45 to 65 s)

Output: `results/joint_brackets.out`. Proposition 7, floating point: grid brackets for n = 3, K = 2, t = 0.4,
for alpha = 1 with meshes M = 6, 24, 60 and for alpha = 0.5 with M = 24. Other cases:
`python3 -I joint_brackets.py --n 3 --K 2 --t 0.4 --alpha 1 --M 6 --steps 9`.

## `cycle_distances.py` (about 25 s)

Output: `results/cycle_distances.out`, `results/cycle_distances.csv`. Section 5.

- Exact, n = 2..30 and 101 ratios below 1/2: the closed form of T (Proposition 11(a)) equals the value of the
  greedy chain of Step 7.
- Exact, n = 2..9 and fourteen ratios r: the closed form of T against the constraints of Theorem 10; the two
  equilibrium constructions in the proof of Theorem 10 and the construction of Proposition 9, with every
  obedience condition of the buyer and of the intermediary, giving n V_s = 1/(2T) and
  n V_p = 1/sigma_{n-1}(r); the jump of T by 2^(2-n) at r = 1/2 (Proposition 11(c)).
- Floating point, n = 2..7: the chain program of Theorem 10 and a full equilibrium linear program (one variable
  per buyer plan, state and pair of recommendations to the intermediary, no symmetry assumed) against the closed
  form; for four ratios, the minimum over all buyer plans under passive delivery against Proposition 9; the
  numbers of the example in Section 5.4.

## `eligibility.py` (about 7 s)

Output: `results/eligibility.out`, `results/eligibility.csv`. Proposition 12.

- n = 3..30 and r = 1/10: one experiment with recorded eligibility can be explained (exact witness and linear
  program), two or three adjacent ones cannot (linear program).
- n = 3, 4, 5 and five ratios: the witness of the proof of Proposition 12(c) is checked exactly at the threshold
  tolerance, and a linear program finds no explanation 1e-4 below it.

## `figure.py` (about 10 s)

Output: `../paper/frontiers.pdf`, `results/figure.out`. Draws Figure 1 from the closed forms of Theorem 2,
Proposition 9, Theorem 10 and Proposition 11; prints the values 2/11 and 4/23 at r = 1/2.

## Notes

- Exact checks use Python fractions. Linear programs use SciPy's HiGHS solver in floating point; comparisons
  use a tolerance of 1e-7 (1e-8 in `prior_regularity.py`).
- The grid brackets printed by `joint_brackets.py` carry solver tolerances and the bisection error, which the
  program prints; they are not rigorous certificates. The upper bracket printed
  is min(upsilon_M, D_K, D_alpha); at the meshes run it equals 0.2 for alpha = 1.
- The programs check constructions and values for small n and selected parameters. They do not verify any
  statement for all parameters; those rest on the proofs in the paper.
- `figure.py` imports `cycle_distances.py` from its own folder.
