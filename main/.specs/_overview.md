---
predictable: overview
---
## Project overview

`main` — “Radon v1.3 is a **Geometric Artificial Intelligence** that replaces standard Deep Learning "Curve Fitting" with **Manifold Mapping**.” 1 module.

Needs attention: 1 violated requirement, in `radon_core.py`. The analysis produced 2 obligations in all: 1 not known to be reached by any caller and 1 at entry points nothing in the project calls. The requirements and the observed behaviours are on the specification pages themselves, and Needs attention below lists one finding per class of defect, so a class with several findings gets one row and the rest are on the pages below.

`obligation` — one thing this run had to settle about one operation, most often that a particular failure cannot be reached. The 85 above are counted in these, and an obligation is not a finding: one the run could not settle reaches a page only when it can be stated as something a caller could act on.
`class of defect` — the family a row stands for, not one occurrence. A class can hold several distinct checks, so one row can stand for several findings. The module list further down gives each file's own counts.

### How these numbers reconcile

The rest name a throw and the condition that reaches it, and no caller this analysis can see is known to meet that condition — so they are counted here and are on no page rather than stated as something a caller must do; they are in the findings in Predictable Code (the Control Center, or your editor).

This analysis looked at 13 functions: 2 carry an obligation it could not discharge, 11 came back clean,. 1 of those 2 do not reach a page: an obligation this analysis cannot state in a way a reader could act on is counted here and withheld there. Every one of the 11 had no recorded obligation, so nothing was established about any of them. Here `clean` means this analysis refuted nothing, never that nothing is wrong. No requirement was proved in this run: `verified` means the operation performs the check in its own code, read from that code, and nothing here was discharged as a theorem.

Modules: Radon_core

- `radon_core.py` — Provides `RadonManifoldCast.__init__`, `RadonManifoldCast.forward`, `IntrinsicMobiusLinear.__init__`, `IntrinsicMobiusLinear.forward` and 9 more. 1 requirement: 1 violated.

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

**violated** — the analysis found a case where the condition fails.

