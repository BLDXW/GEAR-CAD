# GEAR-CAD 1.1.0-preview / BenchCAD106

Run from GEAR-CAD in the existing compute image. Default checks only, without API calls.
 
    ../GEAR_bench_venv/bin/python -B Main/benchcad106.py --case manifold_block_010541_s20260505

Windows uses runtime/.venv/Scripts/python.exe and --data D:/BenchCAD/BenchCAD106.
The bundled BenchCAD scorer and MIT license are under Main/benchcad_core.
After approval, choose one option for one case only.

* --initial PATH reuses GEAR initial.json offline.
* --native-plan PATH converts a saved CRAFT plan offline. Axis-aligned cylinders support XYZ Euler angles in degrees. Oblique cutters remain unsupported.
* --approved-kimi sends view0 through view2 via the configured Kimi adapter. Keep credentials outside the project. View3 is reserved for audit. This differs from historical four-image initialization.

Each run creates a unique directory in ../GEAR_bench_results or --out. Scores are in gear/report.json.
Retain GEARBenchRunner for historical comparisons. No patch installer or external launch script is required.

Mixed-axis refinement supports rectangular stock with up to 32 separated axial
cylindrical cuts, including face-centered channels and blind bores. The adapter
fits stock dimensions and individual radii. Axes, blind depths and offsets from
the entry faces stay fixed. Cutter bounding boxes must be disjoint.
Check gear/report.json for adapter ChannelStock and the audit decision.
