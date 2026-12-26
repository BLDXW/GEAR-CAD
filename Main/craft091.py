"""GEAR-CAD 0.9.1 CRAFT bridge. Run with the GEAR-CAD Python interpreter.
python craft091.py --self-test
python craft091.py scene.json output --plan plan.json
python craft091.py scene.json output --vision
python craft091.py scene.json output --text "..."
Only --vision and --text invoke CRAFT online. Supply calibrated fit/audit
views. CRAFT axes must match the scene. Optional --offset X Y Z is in mm.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent


def check(cond, message):
    if not cond:
        raise ValueError(message)


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def convert(plan, offset=(0, 0, 0)):
    """Expand CRAFT 1.0 CSG into a single ordered solid without executing code."""
    meta = plan["metadata"]
    check(meta["version"] == "1.0", "Unsupported IR version")
    unit = {"mm": 1, "cm": 10, "m": 1000, "in": 25.4, "ft": 304.8}[meta["units"]]
    params = plan["parameters"]

    def number(x):
        check(type(x) in (int, float) and abs(x) < 1e10, "Invalid scalar")
        return float(x)

    def expr(node):
        if isinstance(node, ast.Constant):
            return number(node.value)
        if isinstance(node, ast.Name):
            x = params[node.id]
            return number(x["value"] if isinstance(x, dict) else x)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return expr(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp):
            a, b = expr(node.left), expr(node.right)
            if isinstance(node.op, ast.Add):
                return number(a+b)
            if isinstance(node.op, ast.Sub):
                return number(a-b)
            if isinstance(node.op, ast.Mult):
                return number(a*b)
            if isinstance(node.op, ast.Div):
                return number(a/b)
        raise ValueError("Only numeric parameters and + - * / are supported")

    def mm(x):
        if isinstance(x, str):
            check(len(x) <= 160, "Expression too long")
            x = expr(ast.parse(x.strip(), mode="eval").body)
        return number(x)*unit

    g = plan["geometry"]
    nodes = {}
    for item in g["base_shapes"] + g["operations"]:
        key = item["id"]
        check(key not in nodes and key.isidentifier(), "Invalid or repeated ID: "+key)
        nodes[key] = item
    check(len(nodes) <= 150, "Too many nodes")
    output = []
    used = set()

    def visit(key, mode, shift):
        check(key not in used, "Repeated or cyclic operand: "+key)
        used.add(key)
        item = nodes[key]
        op = item["type"]
        if op == "translate":
            vec = list(map(mm, item["params"]["vector"]))
            check(len(vec) == 3, "Translation")
            return visit(item["target"], mode, [a+b for a,b in zip(shift, vec)])
        if op in ("union", "difference"):
            check(mode == "" or op == "union", "Nested difference cannot be flattened")
            visit(item["target"], mode, shift)
            refs = item["with"]
            if isinstance(refs, str):
                refs = [refs]
            check(refs, "Missing operand")
            for ref in refs:
                visit(ref, "cut_" if op == "difference" or mode == "cut_" else "add_", shift)
            return
        check("radius2" not in item, "Taper not supported")
        check(op in ("box", "cylinder"), "Unsupported primitive/operation: "+op)
        rot = item.get("rotation", [0]*3)
        check(len(rot) == 3, "Rotation")
        angles = [mm(v)/unit for v in rot]  # degrees, independent of length units
        axis, sign = 2, 1
        if any(angles):
            check(op == "cylinder", "Rotated feature: "+key)
            from scipy.spatial.transform import Rotation
            direction = Rotation.from_euler("xyz", angles, degrees=True).apply([0, 0, 1])
            axis = int(abs(direction).argmax())
            sign = 1 if direction[axis] > 0 else -1
            check(sum((v - (sign if i == axis else 0))**2 for i,v in enumerate(direction)) < 1e-18,
                  "Oblique cylinder: "+key)
        pos = list(map(mm, item.get("position", [0]*3)))
        check(len(pos) == 3, "Position")
        x,y,z = [a+b for a,b in zip(pos, shift)]
        center = item.get("center", False)
        check(type(center) is bool, "center must be boolean")
        if op == "box":
            w,l,h = map(mm, item["size"])
            if not center:
                x += w/2
                y += l/2
            p = dict(w=w,l=l)
        else:
            h = mm(item["height"])
            p = dict(r=mm(item["radius"]))
        origin = [x,y,z]
        if center:
            origin[axis] -= h/2
        elif sign < 0:
            origin[axis] -= h
        p.update(x=origin[0],y=origin[1],z=origin[2],h=h)
        feature = dict(id=key, op=mode+op, p=p)
        if axis != 2:
            feature["axis"] = "xy"[axis]
        output.append(feature)

    visit(plan["final_output"], "", offset)
    return output


def native_plan(native,cfg):
    """Stop at the native validated IR boundary, before OpenSCAD compilation."""
    class Ready(Exception):
        pass
    def capture(plan, **kwargs):
        raise Ready(plan)
    original=native.compiler.compile
    try:
        native.compiler.compile=capture
        if "text" in cfg:
            state=native.run_text(cfg["text"])
        else:
            state=native.run_vision(cfg["images"])
        check(state.plan_valid and state.plan, "CRAFT returned no valid JSON plan")
        return state.plan
    except Ready as result:
        return result.args[0]
    finally:
        native.compiler.compile=original


def worker(root, job, destination):
    # Separate interpreter prevents CRAFT's core and utils modules shadowing GEAR.
    os.chdir(root)
    sys.path.insert(0, str(root))
    from core.schema import validate_plan
    cfg = json.loads(read(job))
    if "plan" in cfg:
        plan = cfg["plan"]
    else:
        from astra10 import pipeline
        native = pipeline()
        plan = native_plan(native,cfg)
    ok, reason = validate_plan(plan)
    check(ok, str(reason))
    destination.write_text(json.dumps(plan, allow_nan=False), encoding="utf8")


def fixture():
    return dict(metadata=dict(version="1.0", units="cm", description="test plate"),
                parameters=dict(W=dict(value=4)),
                geometry=dict(base_shapes=[
                    dict(id="plate", type="box", size=["W",3,0.6]),
                    dict(id="hole", type="cylinder", position=["W/2",1.5,0.3],
                         center=True, radius=0.3, height=1)],
                    operations=[{"id":"body","type":"difference","target":"plate","with":["hole"]}]),
                final_output="body")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", nargs="?", type=Path)
    cli.add_argument("out", nargs="?", type=Path)
    cli.add_argument("--root", type=Path, default=ROOT/"CRAFT-main")
    cli.add_argument("--core", type=Path)
    cli.add_argument("--craft-python", default=sys.executable)
    cli.add_argument("--offset", type=float, nargs=3, default=[0]*3)
    cli.add_argument("--steps", type=Path, help="JSON mapping id.parameter to step in mm")
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--plan", type=Path)
    choice.add_argument("--text")
    choice.add_argument("--vision", action="store_true")
    choice.add_argument("--self-test", action="store_true")
    cli.add_argument("--example-dir",type=Path)
    a = cli.parse_args()
    core = a.core or next((p for p in [HERE,ROOT/"CORE09",ROOT/"Main"] if (p/"refine09.py").exists()), None)
    check(core is not None, "Provide --core pointing to the 0.9 CORE directory")
    sys.path.insert(0, str(core.resolve()))
    from refine09 import build, run, save, load_views, mesh, render, png
    root = (a.root/"pipeline").resolve()
    check((root/"core/schema.py").exists(), "Missing CRAFT pipeline/core/schema.py")
    if a.self_test:
        import tempfile
        from solid09 import camera
        if a.example_dir:
            sample=a.example_dir.resolve()
            sample.mkdir(parents=True,exist_ok=False)
        else:
            temp=tempfile.TemporaryDirectory()
            sample=Path(temp.name)
        a.out=sample/"out"
        a.scene=sample/"scene.json"
        save(sample/"plan.json",fixture())
        truth = convert(fixture())
        truth[1]["p"]["r"] = 4.
        tris = mesh(build(truth))
        views = []
        for i,eye in enumerate([[50,-30,90],[-10,42,90],[26,55,82]]):
            v = camera(eye,[20,15,3])
            im = render(tris,v)
            v.update(image=f"{i}.png",mask=f"m{i}.png",group=str(i),split="audit" if i==2 else "fit")
            (a.scene.parent/v["image"]).write_bytes(png(im))
            (a.scene.parent/v["mask"]).write_bytes(png((im>0).astype("uint8")*255))
            views.append(v)
        save(a.scene,dict(views=views,steps={"hole.r":1}))
    check(a.scene and a.out, "Provide scene.json and a new output directory")
    scene = json.loads(read(a.scene))
    for v in scene["views"]:
        for k in ("image","mask"):
            v[k] = str((a.scene.parent/v[k]).resolve())
    load_views(a.scene,scene)
    if a.self_test:
        request = dict(plan=fixture())
    elif a.plan:
        request = dict(plan=json.loads(read(a.plan)))
    elif a.text:
        request = dict(text=a.text)
    else:
        request = dict(images=[v["image"] for v in scene["views"] if v["split"]=="fit"])
    folder = a.out.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    job, dest = folder/"request.json",folder/"native_plan.json"
    save(job,request)
    subprocess.run([a.craft_python,str(Path(__file__).resolve()),"_worker",str(root),str(job),str(dest)],
                   check=True,timeout=1200)
    initial = convert(json.loads(read(dest)),a.offset)
    build(initial)
    scene["initial"] = initial
    if a.steps:
        scene["steps"] = json.loads(read(a.steps))
    keys = {f["id"]+"."+k for f in initial for k in f["p"]}
    check(set(scene.get("steps",{})) <= keys,"Steps reference unknown fields. See native_plan.json and use --steps")
    if not scene.get("steps"):
        print("No numeric steps: baseline export only")
    save(folder/"registered.json",scene)
    report = run(folder/"registered.json",folder/"gear")
    if a.self_test:
        check(initial[0]["p"]["x"]==20 and initial[1]["p"]["z"]==-2, "Coordinate mismatch")
        check(report["status"]=="accept", "Synthetic recovery failed")
        check(abs(report["features"][1]["p"]["r"]-4)<1e-7,"Wrong recovered radius")
        if a.example_dir: print(report["status"],folder/"gear/result.step")
        print("Offline native schema, CAD, verification and STEP passed")
    else:
        print(report["status"], folder/"gear/result.step")
        print("GEAR report excludes any CRAFT API calls.")


if __name__ == "__main__":
    if len(sys.argv)==5 and sys.argv[1]=="_worker":
        worker(*map(Path,sys.argv[2:]))
    else:
        main()


