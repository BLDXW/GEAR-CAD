"""BenchCAD106 single-case entry point. Default is offline preflight only."""
# Resolve the release before importing any version-specific modules.
if __name__ == "__main__":
    import os, sys
    from pathlib import Path
    release = os.environ.get("GEAR_VERSION", "ECHO")
    if release in ("1.4.2", "1.5.0"):
        script = Path(__file__).resolve().parents[1] / ("baseline142" if release == "1.4.2" else "baseline150") / Path(__file__).name
        os.execv(sys.executable, [sys.executable, "-X", "utf8", str(script), *sys.argv[1:]])
    if release == "1.6.0":
        script = Path(__file__).resolve().parents[2] / "GEAR-CAD" / "Main" / Path(__file__).name
        if not script.is_file() or script.resolve()==Path(__file__).resolve():
            raise SystemExit("Use the separate 1.6.0 checkout")
        os.execv(sys.executable, [sys.executable, "-X", "utf8", str(script), *sys.argv[1:]])
    if release != "ECHO":
        raise SystemExit("GEAR_VERSION must be ECHO, 1.6.0, 1.5.0 or 1.4.2")

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def preflight(data, source, case, *, standalone=True):
    import cadquery as cq
    from PIL import Image
    import gear10
    import direct12
    from craft091 import convert, fixture
    from solid09 import build
    rows = json.loads((data / "manifest.json").read_text(encoding="utf-8-sig"))
    stems = {r["stem"] for r in rows}
    if len(rows) != 106 or len(stems) != 106 or case not in stems:
        raise ValueError("Expected 106 distinct cases including the selected case")
    for stem in sorted(stems):
        folder = data / "cases" / stem
        if folder.resolve().parent != (data / "cases").resolve():
            raise ValueError("Invalid case path")
        if not (folder / "reference/truth.step").stat().st_size:
            raise ValueError(stem)
        for i in range(4):
            with Image.open(folder / "photos" / f"view{i}.png") as im:
                if im.size != (256, 256):
                    raise ValueError(stem)
                im.verify()
    src = data / "cases" / case
    if not standalone:
        return src
    score = gear10.verified_scorer(source / "benchcad_core/scoring/iou.py")
    ref = src / "reference/truth.step"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        gear10.prepare(src / "photos", path)
        step = path / "fixture.step"
        cq.exporters.export(build(convert(fixture())), str(step))
        for obj in (step, ref):
            if score(obj, obj) != 1:
                raise RuntimeError("STEP self-IoU failed")
    print("PREFLIGHT_OK", case, "106 cases, 424 images, STEP self-IoU 1", flush=True)
    return src


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT.parent / "BenchCAD" / "BenchCAD106")
    p.add_argument("--source", default=ROOT / "Main", type=Path)
    p.add_argument("--case", required=True)
    p.add_argument("--out", type=Path, default=ROOT.parent / "GEAR_bench_results")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--initial", type=Path, help="Reuse existing initial.json offline")
    mode.add_argument("--approved-kimi", action="store_true", help="Paid initialization for this case only")
    mode.add_argument("--native-plan", type=Path, help="Convert a saved CRAFT JSON offline")
    a = p.parse_args()
    src = preflight(a.data.resolve(), a.source.resolve(), a.case, standalone=not (a.initial or a.native_plan or a.approved_kimi))
    if not a.approved_kimi and not a.initial and not a.native_plan:
        return
    import gear10
    a.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=a.case + "_", dir=a.out.resolve()))
    print(out, flush=True)
    args=[str(src),'--benchcad','--benchcad-source',str(a.source.resolve()),'--out',str(out/'native')]
    if a.native_plan:args.extend(['--craft-plan',str(a.native_plan)])
    elif a.approved_kimi:args.extend(['--direct','--provider','kimi'])
    else:args.extend(['--initial',str(a.initial)])
    return gear10.main(args)


if __name__ == "__main__":
    main()
