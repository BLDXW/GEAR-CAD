# GEAR-CAD 1.4.2 native cleanup (cumulative on 1.4.1)

This is a small implementation/entry-point cleanup, not a new research
algorithm. The AI view cap, fit/audit partition, observation channels,
nuisance projection, CAD parameter authorization and refinement policy
are unchanged.

## Removed duplication

* Root GEAR10.bat invokes Main/gear10.py. CRAFT remains explicitly opt-in.
* Read and resolve registered scene paths through a single helper.
  Serialized legacy09/adaptive11 mode labels now map to native refinement
  by default, retaining the original label as provenance. Reproduce
  those old algorithms only by passing --legacy-refine or --adaptive11
  explicitly. Old feature locks/steps still enter the native mapping.
  --self-test now exercises the real native refinement rather than the
  legacy09 refiner. Historical modules themselves have not been deleted
  since the actual Windows checkout and existing benchmark scripts are
  not available here.
* A fixed candidate's pose-transformed triangle array is shared across
  views. Cache at most two immutable transforms per attributed mesh;
  mutable geometry does not enter this cache. Reuse the observed
  interior-edge distance transform and registration masks instead of
  recomputing/rereading them for every candidate.
* Compute face and independent-view energies with segmented sums instead
  of rescanning all residual rows for each face/group. Avoid retaining
  a second concatenated-label backing list and redundant shape build
  for the legacy-plan admission. These are equivalent arithmetic and
  bookkeeping changes; the residual model and gates are unchanged.
* Updated stale user-facing launcher documentation. Old research
  documents remain identified as historical, not current instructions.

## Scope and checks

Do not delete existing user weights, datasets, old results or source
folders during integration. The package is a scoped cumulative native
source update; merge with the user's actual checkout and verify
interfaces rather than blindly replacing newer local edits.

On the same 49-view synthetic box control (42 fit/7 audit), the 1.4.1
and 1.4.2 results were exactly equal in all stored fit/audit loss
vectors, rotation and log-parameters. Both committed the numeric
coherent correction; both rendered 4,760 observation states. Removing
unnecessary transforms/aggregation does not remove necessary distinct
camera renders. This is evidence of arithmetic parity on that control,
not evidence of a measured runtime speedup or real-part accuracy.
The native --self-test passed and committed a numerical update.
24 focused tests passed, including the 1.4.1 selection, calibration,
nuisance projection, observation tests and five cleanup checks.
No paid API or supercomputer run; no new formal experiments.

A further 18 native/legacy entry-point and adaptive refinement regression
tests passed (42 targeted tests total). Independent reopening of the
two 49-view result STEP files passed certified bidirectional geometry
equivalence; both volumes were 253.15546096018466 in the source gauge.
Windows launcher execution itself was not verified on the local system.

