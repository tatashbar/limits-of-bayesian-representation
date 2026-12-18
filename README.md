# The Limits of Bayesian Representation

Discovery, prior regularity and the observation of opportunities

Tohid Atashbar. Version 1.0, 16 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25265788 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25265789

## What this is

A paper (`paper/limits_of_bayesian_representation.pdf`, with its LaTeX source and figure), the programs that
check its constructions and values (`code/`), and their saved outputs (`results/`).

## Summary

A buyer repeatedly declines projects because she has never conceived of a diagnostic that would help her
operate them. The paper asks what a fully aware Bayesian model must assume to reproduce these decisions across
n experiments, if it must use one prior and one fixed signal structure for all of them (a Bayesian
representation). Explanations of different subsets of experiments may use different priors.

- **Prior regularity.** If every collection obtained by deleting one experiment has an explanation, with
  correct beliefs about the diagnostic, whose prior has largest-to-smallest probability ratio at most K, all n
  experiments can be explained with a reduction in perceived accuracy of at most
  D_K = (1 - t)(K - 1)/(n + K - 2), where t is the safe return. For every n >= 2, K >= 1 and t in (0, 1) a
  finite system attains the bound. With K = n the bound is (1 - t)/2, so no bound of the form C log(K)/n holds.
- **Exposure.** A lower bound alpha on the probability of receiving offers under the local explanations gives
  a second bound (1 - t)/(1 + (n - 1)t alpha). The largest reduction compatible with both restrictions is the
  value of a finite, nonconvex problem over at most 2^n patterns. D_K is attained exactly when alpha <= alpha_0,
  where alpha_0 = min{1/(t(n + K - 1)), (n + K - 2)/((1 - t)(n + K - 1))}; in an example with n = 3, neither
  D_K nor the smaller of the two bounds is attained.
- **A cycle of offers.** With correct beliefs, the smallest equilibrium probability of investment (the
  distance from universal rejection) is 1/(n sigma_{n-1}(r)) under automatic delivery, where r is a payoff
  ratio and sigma_{n-1}(r) = 1 + r + ... + r^(n-2). If an intermediary who observes the state chooses between
  standard and expanded delivery, the distance is 1/(2nT), with T in closed form; it falls discontinuously at
  r = 1/2.
- **Recording eligibility.** With at least three experiments, recording how often offers could arrive in two
  adjacent experiments contradicts every explanation, while with investment alone every n - 1 experiments can be
  explained. If the recorded frequencies are known only up to a tolerance, the smallest tolerance that allows an
  explanation is given exactly.

Limits. A violation rejects one class of Bayesian explanations: one prior and one signal structure across
experiments. It does not identify unawareness, since universal rejection is also produced by pessimism,
inattention, model error or an arbitrary cost of investing, and it does not refute the Harsanyi framework. Ratio
bounds depend on the given set of states. Beyond the region where D_K is attained the joint problem has no
closed form, no claim of polynomial running time, and no claim that its supremum is attained by a finite system;
its numerical brackets are computed with floating-point linear programs, and in the n = 3 example the value is
only known to lie in [1/7, 0.2). The strategic results use specific payoffs (a reward 1/2 for a delivered and
rejected offer, an expansion cost 1/8), delivery probabilities 1/2 and 1, an intermediary informed of the state
and a buyer who sees only receipt; other primitives can change the threshold at one half. The eligibility result
assumes automatic delivery and a uniform population. The programs check constructions and values for small n and
selected parameters and verify no statement for all parameters. The paper has a section on its limits, and its
last section lists which statements are proved, which are also checked by computation and which are only
computed.

## How to run

Python 3.11.0 with NumPy, SciPy and Matplotlib (`requirements.txt`). Each program can be run from any folder in
isolated mode:

    python3 -I code/prior_regularity.py
    python3 -I code/joint_brackets.py
    python3 -I code/cycle_distances.py
    python3 -I code/eligibility.py
    python3 -I code/figure.py

Each writes its printed output to `results/<name>.out`; `figure.py` also writes `paper/frontiers.pdf`. Together
they take about two and a half minutes. `code/README.md` gives the output files, the run time and the statements
of the paper that each program checks. To rebuild the paper, run
`pdflatex limits_of_bayesian_representation.tex` three times in `paper/`; the reference list is written out in
the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3
(OpenAI) and Claude Fable 5.2 (Anthropic), under the author's direction and step-by-step guidance; see the
section of that name in the paper. The author has read the statements of the results and followed the overall
structure of the proofs, but has not checked every argument line by line. The line-by-line verification was
delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and corrected them
where needed. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its
Executive Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
