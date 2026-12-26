"""BenchCAD106 single-case entry point. Default is offline preflight only."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def preflight(data, source, case):
    import cadquery as cq
    from PIL import Image
    import gear10
    import refine11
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
    for dep in ("openai", "flask", "jsonschema", "dotenv", "requests"):
        if not importlib.util.find_spec(dep):
            raise ImportError(dep)
    for name in ("app.py", "core/schema.py"):
        if not (ROOT / "CRAFT-main/pipeline" / name).is_file():
            raise FileNotFoundError(name)
    src = data / "cases" / case
    spec = importlib.util.spec_from_file_location("official_iou", source / "benchcad_core/scoring/iou.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ref = src / "reference/truth.step"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        gear10.prepare(src / "photos", path)
        step = path / "fixture.step"
        cq.exporters.export(build(convert(fixture())), str(step))
        for obj in (step, ref):
            if module.iou_step_vs_step(obj, obj) != 1:
                raise RuntimeError("STEP self-IoU failed")
    print("PREFLIGHT_OK", case, "106 cases, 424 images, STEP self-IoU 1", flush=True)
    return src


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT.parent / "BenchCAD106")
    p.add_argument("--source", default=ROOT / "Main", type=Path)
    p.add_argument("--case", required=True)
    p.add_argument("--out", type=Path, default=ROOT.parent / "GEAR_bench_results")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--initial", type=Path, help="Reuse existing initial.json offline")
    mode.add_argument("--approved-kimi", action="store_true", help="Paid initialization for this case only")
    mode.add_argument("--native-plan", type=Path, help="Convert a saved CRAFT JSON offline")
    a = p.parse_args()
    src = preflight(a.data.resolve(), a.source.resolve(), a.case)
    if not a.approved_kimi and not a.initial and not a.native_plan:
        return
    import gear10
    a.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=a.case + "_", dir=a.out.resolve()))
    print(out, flush=True)
    if a.native_plan:
        from craft091 import convert
        plan = json.loads(a.native_plan.read_text(encoding="utf-8-sig"))
        a.initial = out / "initial.json"
        gear10.flow.save(a.initial, convert(plan))
    if a.approved_kimi:
        os.environ["GEAR_PROVIDER"] = "kimi"
        os.environ["GEAR_MAX_CALLS"] = str(min(6, int(os.getenv("GEAR_MAX_CALLS", "6"))))
        os.environ["GEAR_USAGE_LOG"] = str(out / "api_usage.jsonl")
        gear10.ai_config()
        cfg = SimpleNamespace(craft=True, craft_root=ROOT / "CRAFT-main",
                              craft_python=sys.executable, width=None)
        fit = [{"image": str(src / "photos" / f"view{i}.png")} for i in range(3)]
        gear10.initialize(cfg, src, out, fit)
        a.initial = out / "initial.json"
    cfg = SimpleNamespace(initial=a.initial, benchcad_source=a.source.resolve(),
                          craft=False, live=False, width=None, legacy_refine=False)
    gear10.benchcad_scene(src, out, cfg)


if __name__ == "__main__":
    main()
