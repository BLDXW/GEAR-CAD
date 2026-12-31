# GEAR-CAD 1.4.0 observability research preview

Cumulative native successor to GEAR 1.3.2. The unified entry remains
`Main/gear10.py`. No CRAFT is required. Do not place a second runtime or
a duplicate refinement stack beside the current one. Merge source changes
with local modifications before replacing 1.3.2; 1.3.2 is the rollback
reference. Historical module filenames are retained for import compatibility.

## One loop, two development phases

The first phase (P1–P3) keeps the original candidate generation, B-Rep
validation, evidence renderer, residual vector, attribution graph and
numeric host. The second phase (P4–P7) uses that same host and evidence rather
than duplicating it.

* **P1 Pose/shape coupling.** Evaluate 24 proper cube rotations for calibrated
  orthographic input. Keep the original and up to two near-best distinct
  B-Rep hypotheses; check rotational geometry equivalence by symmetric
  Boolean difference in the original physical scale. Short equal-budget
  fit-only probes use the same numeric engine. If probes are incomplete,
  compare coarse costs instead of unfairly favoring one branch. Large pose
  changes need independent envelope or localized edge/metric-depth support.
  Save all coarse pose scores, the retained beam and rejection reasons.
  Distinct near-equivalent hypotheses are marked ambiguous. An exact shape
  symmetry is not an unknown geometric error.
* **P2 visibility-conditioned authorization.** Per-mode derivative support
  distinguishes responsive groups, weak visible groups, and
  not-visible-or-unassigned groups. Lack of projected sensitivity is not
  automatically a proof of occlusion. Retain the two-independent-view
  default. A one-view numerical mode can be admitted only with trusted
  calibrated metric-depth support on enough visible pixels; actual finite
  edits must also pass transition evidence. Estimated monocular/VGGT
  confidence alone is not calibrated depth. In a strongly bracketed
  finite profile only, localized single-view edge support may authorize
  bounded motion if other views do not contradict it. Audit is never a
  fitting or routing input.
* **P3 bounded conditional profile search.** For stalled weak dimensions,
  sample finite signed changes; reoptimize companion variables in the
  existing authorized linear subspace while holding the probed parameter
  fixed; re-evaluate actual B-Rep and raster after each trial. This is an
  approximate profile *loss*, not a calibrated statistical likelihood or
  a global minimization guarantee. Distinguish flat/ambiguous profiles,
  isolated minima and monotone direction-only evidence. Temporary wider
  log-dimensional probes never bypass B-Rep validity or topology signatures;
  only accepted bounded changes extend that field's source domain.
* **P4 adaptive convergence.** Default iterations are no longer fixed at
  three; bounded adaptive pass count, residual progress, field coverage,
  trust-radius feedback and round-robin weak-field exploration coordinate
  work under the cooperative time budget. Explicit iteration counts remain
  available in the Python test API. A CadQuery kernel operation or scoring
  call cannot be killed inside a cooperative budget. Record convergence,
  exhausted budget, trust ratios and profiled fields.
* **P5 safeguards.** Missing measured foreground depth is no longer
  silently zero-residual. Keep the original geometry as a fallback;
  large final rotations are reverified, strongly explained pixels on
  original visible faces are checked across independent fitting groups,
  and metric-depth contradictions are vetoed. The held-out image is
  consulted only at final acceptance; failure returns the original
  model rather than selecting another candidate with audit pixels.
  Fit-quality thresholds are engineering defaults, not deterministic
  guarantees of ground-truth 3D improvement.
* **P6 routing.** Separate incomplete optimization, unidentifiable local
  parameters, pose/camera ambiguity and localized residual beyond the
  observable continuous subspace. Convergence budget exhaustion is
  not proof of discrete structural error. Optional structural proposals
  remain evidence-gated and default off.
* **P7 execution repair.** Safe AST canonicalization repairs explicitly
  whitelisted CadQuery import conventions and an unambiguous final
  displayed output binding. It never infers missing geometry, imports
  arbitrary modules or invokes unrestricted exec. A frozen STEP remains
  authoritative (exact Boolean certification required). An extra AI
  execution/truncation retry is strictly opt-in via
  `--direct --execution-repair-ai`, maximum one additional generation
  call, and validated by the same safe interpreter; no retry solely for
  timeout/transport ambiguity. A valid repair is not proof of target
  geometry correctness. Usage distinguishes direct initialization/repair
  from CRAFT. Structural AI remains separate, optional
  `--structural-ai` (max one bounded local proposal).
  
## Evaluation contract

* Freeze supplied initial CAD and use identical fit views/settings for
  comparisons. Record initial validity, analysis, solving, candidate
  acceptance and actual commit as distinct outcomes. Keep failures and
  pending inputs separate. Do not compare valid-only seven seeds with
  full BenchCAD-106.
* Development observations for five previously tested parts were re-rendered
  with the archived official BenchCAD renderer from their reference STEP.
  Prior initial-fit loss parity differs by up to ~0.00384 across seven seeds;
  this is a **re-rendered development replay**, not pixel-identical SCNet
  observations or a new held-out benchmark. Use the existing SCNet dataset
  for actual re-evaluation.
* No paid API calls or real new-photo VGGT inference were performed in
  development. AI-repair calls are tested using mocks only. For the four-view
  orthographic BenchCAD dataset, no measured depth channel is available;
  do not infer hidden or weakly observed cavity depth as a known quantity.
* Useful tests include symmetry vs distinct geometry, calibrated single-view
  depth authority, finite profile bounded/flat/monotonic cases, missing-depth
  penalties, budget routing, code repair and no-audit/no-network guards.

References: BOP-Distrib arXiv:2408.17297; multi-hypothesis SLAM
arXiv:2108.01225; Raue et al. profile likelihood doi:10.1093/bioinformatics/btp358;
CADFit arXiv:2605.01171; VISTA-CAD arXiv:2612.02631v1; TraceCAD
arXiv:2608.03062. These are inspirations and established mathematical
tools, not claims of full code reuse or equivalence.

## Development validation (not a benchmark claim)

Phase 1: 40 tests passed; full P1–P7 pre-scheduler regression: 111 tests
passed. Latest scheduler revision: 20 focused tests passed. It limits
adaptive pose search to 43% of the budget, and reserves about 42% of
the remaining time for actual numerical update evaluation rather than
letting derivatives monopolize the budget.

On re-rendered frozen initial CAD, the waffle plate no longer underwent
the damaging large orientation flip; its IoU stayed 0.8389. The two
ring starts ended near 0.9914. The slot plate only improved from 0.1930
to 0.2066 at 120 s; convergence was budget-limited. The eye bolt initially
failed to commit at 120 s; with the revised scheduler and a 180 s budget,
10 of 14 parameters were probed and a numerical update passed held-out
audit. Its convergence remained budget-limited, and reference IoU fell
slightly from 0.4599 to 0.4581 despite the observed fit improvement.
This exposes remaining observation-vs-3D ambiguity, not an accuracy win. A retrospective depth
sweep illustrates the evidence limitation: waffle cavity depth 2 to
17 mm improved reference IoU from 0.8389 to 0.9542, but the fit loss
slightly worsened and the audit loss was unchanged; no reliable cavity
depth recovery is claimed. See GEAR14_DEV_RESULTS.json for detailed
numbers and protocol. No new paid API or supercomputer task was used.
