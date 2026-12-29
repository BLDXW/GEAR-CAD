# GEAR-CAD 1.4.1: complementary AI views, dense geometry evidence

Cumulative development preview on 1.4.0; no new refinement pipeline.
Default direct generation remains explicit `--direct`; CRAFT and extra AI
repair/structure calls remain off unless explicitly requested.

## Core input and output contract

1. A dedicated image folder can contain 4–64 distinct photos. Optional
   masks are `masks/<stem>.png`. The original four-view BenchCAD protocol
   remains three fitting views plus one audit view; do not compare a dense
   input experiment to VISTA as though it were the same four-view task.
2. For >=12 images reserve 4–8 audit images before geometry inference.
   Audit registration uses fitted camera anchors in a separate inference;
   these images, their pixels and depths do not enter fitting/selection
   or the direct AI request.
3. VGGT estimates the fitting cameras, relative depth and confidence.
   For larger sets, default maximum batch size is 16. A seed batch and
   shared fit anchors establish one coordinate gauge; additional batches
   are transformed with a similarity (rotation, scale, translation).
   Anchor residual and rotation checks must pass; no views are silently
   dropped. The checked VGGT model is reused for all batches in one run.
   This new batching path has mock-calibration tests but real GPU/SCNet
   memory and camera accuracy still require validation.
4. Select 4–8 complementary fitting images (all available if fewer than 4).
   Only these bytes and camera descriptions plus an aggregate fit geometry
   summary are sent to Kimi. The full set of fitting observations remains
   in the native CAD refinement, and all audit images remain in final
   geometric acceptance. Optional structural AI is capped at four fit
   photographs plus their four localized residual overlays. It still
   requires explicit authorization. The judge uses the whole fit set.
5. `view_selection.json` records chosen groups, marginal gains, fitting
   candidate count, evidence mode and coverage. The final
   `gear/report.json` records separate AI/fit/audit counts and numerical
   outcomes. No extra paid view-selection call.

## Selection mathematics

Depth samples are backprojected using the fitted K,R,t and registered
camera-Z gauge. Voxelize the observed surface at a bounded relative
resolution. Let c_ij be the best relative confidence for voxel j in
image i (zero if unobserved), and w_j in [1,3] a bounded weight derived
from valid local depth changes and interior image contours. Uniform
and feature-biased samples are both kept. Estimated confidence is
not a calibrated probability. The objective uses

  C(S) = sum_j w_j max_{i in S} c_ij / sum_j w_j max_{i in ALL} c_ij.

It is a saturating weighted coverage measure; duplicate observations do
not add coverage linearly. Camera-direction coverage is a similar max
kernel between observed directions, with a bounded image quality and
internal-edge cue. Select by greedy marginal benefit of about 72%
geometry and 28% angular complementarity, weighted by support; stop
after at least 4 and the coverage targets (0.95 observed proxy, 0.90
direction proxy), or at the user cap. Defaults are heuristic. The
underlying coverage objectives are monotone submodular, but dynamic
quality weighting and stopping rules are not a formal optimality theorem.

With absent/insufficient registered depth, use angular complementarity
and bounded 2-D interior-contour descriptors as an explicitly labeled
fallback. It does not pretend to recover actual CAD features or hidden
surfaces. Orthographic benchmark inputs remain RGB-only; synthetic
ground-truth depths are not substituted for inference.

## Dense-view changes inside the original 1.4 refinement

* A fixed 2.5% per-group modal energy threshold can reject an equally
  distributed signal when >40 groups contribute. Use
  min(0.025, 0.5 / N_independent_groups) instead, while retaining the
  singular-value threshold and independent support requirement.
* The same dense group threshold is used for weak-parameter profiling
  and routing. The dense local acceptance fallback requires positive
  global fit improvement above a scaled floor, two responsive independent
  groups, and a tighter per-view non-regression limit. This is not
  applied to sparse-view runs or major pose arbitration. Independent
  audit and protected feature vetoes remain.
* Each uncertain camera and estimated relative-depth offset affects
  one view only. Factor those orthogonal block-support nuisance spaces
  locally and project global pose/shape nuisance directions afterwards.
  This is algebraically the same span projection (up to numerical rank
  tolerance), while avoiding the enormous dense global nuisance matrix
  with roughly 7*N view columns. The original shared residual/Jacobian,
  solver, geometric gate and rollback are reused.
* A dense audit set with some near-duplicate directions is not wholly
  invalidated: at least one genuinely independent audit direction is
  required, and all audit images must still pass the non-regression
  gates. The original four-view audit behavior is retained.

## Single entry point

Offline diagnostic, no AI or CAD update:
```
python Main/gear10.py photos --select-views-only --ai-max-views 8 --out results/selection141
```

Use `--vggt-batch-size 8` for limited GPU memory (default 16). For
pre-calibrated orthographic JSON, `--select-views-only` uses available
registered RGB observations without invoking VGGT. A trusted orthographic
JSON may also be used with explicit `--direct` (paid, not run here).
Photo-folder `--direct` first performs fit-only geometry registration.
Offline `--cadquery initial.py` or `--initial-step` continues to use
all observations without a generation call.

Dense-view optimization renders all fitting views. The original
cooperative time limit stays configurable; larger sets may need a
larger `--refine-seconds` (e.g. 600–1200 for experimentation, not a
verified runtime guarantee). Adaptive derivative view subsampling is
not implemented in this release. No formal benchmark or paid API calls
were performed; use identical frozen starting CAD and held-out views
for future 4/8/16/32/49-view ablations. Synthetic controls and mock
camera tests establish interfaces and mathematical behavior only.

References: [CVPR 2021 Learning View Selection](https://openaccess.thecvf.com/content/CVPR2021/papers/Sun_Learning_View_Selection_for_3D_Scenes_CVPR_2021_paper.pdf);
[Coverage Optimization for Camera View Selection](https://arxiv.org/abs/2604.05259).

## Development checks

120 regression tests passed on the core integrated revision. The final
session-reuse/selection-only and robustness revision passed 9 focused
tests, including mock 49-view camera registration, fit-only capped
generation, dense relative authority, and algebraic equivalence of the
block projection with a dense projection. The registered entry also
ran a 49-view synthetic orthographic box: 42 fit, 7 audit; solver called
and commit accepted, fit loss 0.223966 → 0.001109, audit loss 0.218954 →
0.001039. Offline selection picked 8 of 42 fit images using the RGB-only
fallback; no AI calls. These are controls, not benchmark accuracy.
See GEAR141_DEV_RESULTS.json.
