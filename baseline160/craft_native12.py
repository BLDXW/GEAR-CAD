"""Optional CRAFT IR -> editable CadQuery; no old axis-aligned flattening.
Exact operations only; unsupported Minkowski is not approximated silently.
"""
import ast, keyword, math
from cadquery_safe import Unsupported

def to_cadquery(plan):
    meta=plan['metadata']
    if meta['version']!='1.0':raise Unsupported('IR version')
    unit={'mm':1,'cm':10,'m':1000,'in':25.4,'ft':304.8}[meta['units']]
    params=plan['parameters'];ren={k:f'param_{i}' for i,k in enumerate(params)}
    def scalar(v):
        if type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1e8:raise Unsupported('Invalid parameter')
        return repr(v)
    def expr(x):
        if not isinstance(x,str):return scalar(x)
        if len(x)>160:raise Unsupported('Expression limit')
        def parse(n):
            if isinstance(n,ast.Constant):return scalar(n.value)
            if isinstance(n,ast.Name) and n.id in ren:return ren[n.id]
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):return ('+' if isinstance(n.op,ast.UAdd) else '-')+'('+parse(n.operand)+')'
            if isinstance(n,ast.BinOp) and type(n.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div):return '('+parse(n.left)+{ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}[type(n.op)]+parse(n.right)+')'
            raise Unsupported('Unsupported IR expression')
        return parse(ast.parse(x,mode='eval').body)
    def length(x):return f'({expr(x)}*{unit})' if unit!=1 else expr(x)
    def vec(v,fn=expr):
        if not isinstance(v,list) or len(v)!=3:raise Unsupported('Expected 3-vector')
        return '('+','.join(fn(x) for x in v)+')'
    lines=['import cadquery as cq']+[f'{ren[k]} = {scalar(v["value"] if isinstance(v,dict) else v)}' for k,v in params.items()]
    items=plan['geometry']['base_shapes']+plan['geometry']['operations']
    if len(items)>150 or len({n['id'] for n in items})!=len(items):raise Unsupported('Invalid node list')
    nodes={}
    def ref(k):
        if k not in nodes:raise Unsupported('Undefined or forward/cyclic node: '+str(k))
        return nodes[k]
    def rotate_euler(code,angles):
        if not isinstance(angles,list) or len(angles)!=3:raise Unsupported('Expected XYZ angles')
        for a,axis in zip(angles,[(1,0,0),(0,1,0),(0,0,1)]):
            if a!=0:code+=f'.rotate((0,0,0),{axis!r},{expr(a)})'
        return code
    for i,n in enumerate(items):
        k=n['id'];op=n['type'];center=n.get('center',False)
        if type(center) is not bool:raise Unsupported('center must be boolean')
        if op=='box':
            a=n['size']
            if len(a)!=3:raise Unsupported('box size')
            code=f'cq.Workplane("XY").box({",".join(length(v) for v in a)},centered=({center},{center},{center}))'
        elif op=='cylinder':
            if 'radius2' in n:raise Unsupported('Tapered cylinder needs an exact cone convention')
            code=f'cq.Workplane("XY").cylinder({length(n["height"])},{length(n["radius"])},centered=(True,True,{center}))'
            # cylinder is centered transversely in OpenSCAD, even when center=False.
        elif op=='sphere':code=f'cq.Workplane("XY").sphere({length(n["radius"])})'
        elif op in ('union','difference','intersection','intersect'):
            code=ref(n['target']);refs=n['with'];refs=[refs] if isinstance(refs,str) else refs
            if not refs:raise Unsupported('Empty boolean operands')
            for r in refs:code+='.'+{'union':'union','difference':'cut','intersection':'intersect','intersect':'intersect'}[op]+'('+ref(r)+')'
        elif op=='translate':code=ref(n['target'])+'.translate('+vec(n['params']['vector'],length)+')'
        elif op=='rotate':
            code=ref(n['target']);p=n['params']
            if 'vector' in p:code=rotate_euler(code,p['vector'])
            elif 'axis' in p and 'angle' in p:code+=f'.rotate((0,0,0),{vec(p["axis"])},{expr(p["angle"])})'
            else:raise Unsupported('Unknown rotation convention')
        else:raise Unsupported(f'No certified exact CAD implementation for {op}; retain IR and route for explicit review')
        if op in ('box','cylinder','sphere'):
            code=rotate_euler(code,n.get('rotation',[0,0,0]))
            if 'position' in n:code+='.translate('+vec(n['position'],length)+')'
        var=f'node_{i}';lines.append(var+' = '+code);nodes[k]=var
    lines.append('result = '+ref(plan['final_output']))
    return '\n'.join(lines)+'\n'
