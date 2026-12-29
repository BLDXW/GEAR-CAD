"""Prepare a fixed BenchCAD manifest into a compact upload archive. No paid API.
Dataset CAD is interpreted through a geometry-only AST whitelist, never exec/eval.
Unsupported reference programs are recorded without changing the manifest.
"""
import ast,math,operator,re
from pathlib import Path

METHODS=set('''box cylinder sphere circle ellipse rect polygon extrude twistExtrude revolve sweep loft cutBlind cutThruAll cutEach hole cboreHole cskHole union cut intersect combine add translate rotate mirror mirrorX mirrorY transformed center faces edges vertices solids shells wires workplane workplaneFromTagged tag pushPoints rarray polarArray move moveTo line lineTo hLine vLine hLineTo vLineTo polarLine polarLineTo radiusArc sagittaArc threePointArc tangentArcPoint spline splineApprox polyline slot2D close wire offset2D fillet chamfer shell clean end first last item all val vals newObject toPending section consolidateWires sortWires combineSolids cutToFace extrudeUntil fuse located moved scale copy translate rotate Faces Edges Vertices Wires Solids Shells addVertex addEdge addWire assembleEdges fix makeSolid faceFromWire offset chamfer2D fillet2D assemble rectangle trapezoid regularPolygon segment arc finalize reset face hull select delete addFace pushPoints mirrorAboutPlane placeSketch'''.split())
CQ_CTORS={'Workplane','Vector','Plane','Location','Matrix','Sketch','Vertex','Color'}
CQ_FACTORY={'Solid':{'makeBox','makeCylinder','makeCone','makeSphere','makeTorus','makeLoft','sweep','extrudeLinear','revolve'},'Edge':{'makeLine','makeCircle','makeEllipse','makeThreePointArc','makeSpline'},'Wire':{'makePolygon','assembleEdges','makeCircle','makeEllipse','makeHelix'},'Face':{'makeFromWires','makePlane'},'Compound':{'makeCompound'},'Shell':{'makeShell'}}
SEL={'ParallelDirSelector','PerpendicularDirSelector','DirectionSelector','NearestToPointSelector','BoxSelector','DirectionMinMaxSelector','TypeSelector','StringSyntaxSelector','RadiusNthSelector','CenterNthSelector','LengthNthSelector','AreaNthSelector'}
MATH={'sin','cos','tan','asin','acos','atan','atan2','sqrt','radians','degrees','hypot','ceil','floor','fabs','exp','log','log10','copysign','isfinite'}
PURE={'abs':abs,'min':min,'max':max,'sum':sum,'round':round,'int':int,'float':float,'len':len,'range':range,'list':list,'tuple':tuple,'enumerate':enumerate,'zip':zip}
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Pow:operator.pow}
COMP={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge}

class Unsupported(ValueError):pass
class _Return(Exception):
    def __init__(self,value):self.value=value
class GeometryInterpreter:
    def __init__(self):
        import cadquery as cq
        self.cq=cq;self.vars={};self.functions={};self.depth=0;self.math_aliases={};self.limit=200000;self.alloc=120000;self.cad_calls=2500;self.geometry_types=tuple(x for x in (getattr(cq,k,None) for k in ('Workplane','Shape','Sketch','Vector','Plane','Location','Matrix')) if isinstance(x,type));self.alias='cq'
    def tick(self):
        self.limit-=1
        if self.limit<0:raise Unsupported('AST operation budget exceeded')
    def charge(self,n):
        self.alloc-=n
        if self.alloc<0:raise Unsupported('Collection allocation budget')
    def extend_data(self,dst,values):
        if type(dst)!=list or type(values) not in (tuple,list,range) or len(dst)+len(values)>30000:
            raise Unsupported('List mutation limit')
        # Refuse cyclic containers, including indirect aliases. Charge the walk.
        pending=list(values)
        while pending:
            self.tick()
            x=pending.pop()
            if x is dst:raise Unsupported('List cycle')
            if type(x) in (tuple,list,dict):
                self.charge(len(x))
                pending.extend(x.values() if type(x)==dict else x)
        self.charge(len(values))
        dst.extend(values)
    def filter_shapes(self,obj,node):
        # Interpret just a scalar predicate, never construct a Python callback.
        a=node.args
        if not isinstance(obj,self.cq.Workplane) or len(a.args)!=1 or a.defaults or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
            raise Unsupported('Invalid shape predicate')
        name=a.args[0].arg
        if name.startswith('_') or name in ('cq','math'):raise Unsupported('Predicate name')
        for n in ast.walk(node.body):
            if isinstance(n,ast.Call):
                f=n.func
                if isinstance(f,ast.Name) and f.id=='abs' and not n.keywords:continue
                if isinstance(f,ast.Attribute) and f.attr=='Center' and isinstance(f.value,ast.Name) and f.value.id==name and not n.args and not n.keywords:continue
                raise Unsupported('Non-scalar predicate')
        old=self.vars
        try:
            keep=[]
            for x in obj.vals():
                if not isinstance(x,self.cq.Shape):raise Unsupported('Expected shape')
                self.vars={k:v for k,v in old.items() if type(v) in (int,float,bool)}
                self.vars[name]=x
                ok=self.expr(node.body)
                if type(ok)!=bool:raise Unsupported('Boolean predicate required')
                if ok:keep.append(x)
            return obj.newObject(keep)
        finally:self.vars=old
    def checked(self,x):
        if type(x) in (int,float) and (not math.isfinite(x) or abs(x)>1e8):raise Unsupported('Numeric expression out of range')
        if isinstance(x,(list,tuple,range,str,dict)) and len(x)>30000:raise Unsupported('Expression collection too large')
        if type(x) in (list,tuple,dict):self.charge(len(x))
        return x
    def name(self,n):
        if not isinstance(n,ast.Name) or n.id.startswith('_') or n.id in ('cq','cadquery','math'):raise Unsupported('Invalid assignment target')
        return n.id
    def assign(self,n,value):
        if isinstance(n,(ast.List,ast.Tuple)):
            if len(n.elts)!=len(value):raise Unsupported('Unpack mismatch')
            for k,v in zip(n.elts,value):self.assign(k,v)
        else:self.vars[self.name(n)]=self.checked(value)
    def expr(self,n):
        self.tick()
        if isinstance(n,ast.Constant) and type(n.value) in (int,float,str,bool,type(None)):return self.checked(n.value)
        if isinstance(n,ast.Name) and n.id in self.vars:return self.vars[n.id]
        if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='math' and n.attr in ('pi','e','tau'):return getattr(math,n.attr)
        if isinstance(n,(ast.Tuple,ast.List)):
            a=[]
            for el in n.elts:
                if isinstance(el,ast.Starred):self.extend_data(a,self.expr(el.value))
                else:a.append(self.expr(el))
            return self.checked(tuple(a) if isinstance(n,ast.Tuple) else a)
        if isinstance(n,ast.Attribute) and n.attr in ('x','y','z'):
            obj=self.expr(n.value)
            if isinstance(obj,self.cq.Vector):return self.checked(getattr(obj,n.attr))
        if isinstance(n,ast.Dict):return {self.expr(k):self.expr(v) for k,v in zip(n.keys,n.values)}
        if isinstance(n,ast.UnaryOp) and type(n.op) in (ast.USub,ast.UAdd,ast.Not):
            x=self.expr(n.operand);return self.checked(-x if isinstance(n.op,ast.USub) else +x if isinstance(n.op,ast.UAdd) else not x)
        if isinstance(n,ast.BinOp) and type(n.op) in OPS:
            a,b=self.expr(n.left),self.expr(n.right)
            if type(a) not in (int,float) or type(b) not in (int,float):raise Unsupported('Only numeric arithmetic')
            if isinstance(n.op,ast.Pow) and abs(b)>12:raise Unsupported('Exponent limit')
            return self.checked(OPS[type(n.op)](a,b))
        if isinstance(n,ast.Compare):
            a=self.expr(n.left)
            left=n.left
            for op,right in zip(n.ops,n.comparators):
                check_none=any(isinstance(item,ast.Constant) and item.value is None for item in (left,right))
                left=right
                b=self.expr(right)
                if isinstance(op,(ast.Is,ast.IsNot)) and check_none:
                    if (a is b)!=isinstance(op,ast.Is):return False
                    a=b
                    continue
                if isinstance(op,(ast.In,ast.NotIn)) and type(b) in (tuple,list,range) and type(a) in (int,float,str,bool):
                    if not all(type(v) in (int,float,str,bool) for v in b):raise Unsupported('Scalar membership')
                    if (a in b)!=isinstance(op,ast.In):return False
                    a=b
                    continue
                if type(op) not in COMP:raise Unsupported('Comparison')
                if type(a) not in (int,float,str,bool,type(None)) or type(b) not in (int,float,str,bool,type(None)):
                    raise Unsupported('Scalar comparison required')
                if not COMP[type(op)](a,b):return False
                a=b
            return True
        if isinstance(n,ast.IfExp):return self.expr(n.body if self.expr(n.test) else n.orelse)
        if isinstance(n,ast.BoolOp):
            for item in n.values:
                val=self.expr(item)
                if bool(val)!=isinstance(n.op,ast.And):break
            return val
        if isinstance(n,ast.Subscript):
            obj=self.expr(n.value)
            if not isinstance(obj,(list,tuple,dict)):raise Unsupported('Subscript not a data collection')
            if isinstance(n.slice,ast.Slice):k=slice(*[self.expr(a) if a else None for a in (n.slice.lower,n.slice.upper,n.slice.step)])
            else:k=self.expr(n.slice)
            return self.checked(obj[k])
        if isinstance(n,ast.ListComp):
            if len(n.generators)>2:raise Unsupported('Too many comprehension loops')
            out=[];old=self.vars.copy()
            def loop(j):
                self.tick()
                if j==len(n.generators):out.append(self.expr(n.elt));return
                g=n.generators[j];it=self.expr(g.iter)
                if not isinstance(it,(list,tuple,range)) or len(it)>2000 or g.is_async:raise Unsupported('Comprehension limit')
                for x in it:
                    self.assign(g.target,x)
                    if all(self.expr(k) for k in g.ifs):loop(j+1)
                    if len(out)>30000:raise Unsupported('Comprehension size')
            try:loop(0);return out
            finally:self.vars=old
        if isinstance(n,ast.Call):
            f=n.func
            if any(k.arg is None or k.arg.startswith('_') for k in n.keywords):raise Unsupported('Call unpack/private keywords')
            if isinstance(f,ast.Attribute):
                self.cad_calls-=1
                if self.cad_calls<0:raise Unsupported('Method budget')
                if f.attr=='filter' and len(n.args)==1 and isinstance(n.args[0],ast.Lambda) and not n.keywords:
                    return self.filter_shapes(self.expr(f.value),n.args[0])
            a=[]
            for x in n.args:
                if isinstance(x,ast.Starred):
                    seq=self.expr(x.value)
                    if type(seq) not in (tuple,list) or len(seq)>16:raise Unsupported('Argument expansion')
                    a.extend(seq)
                else:a.append(self.expr(x))
            if len(a)+len(n.keywords)>64:raise Unsupported('Argument limit')
            kw={k.arg:self.expr(k.value) for k in n.keywords}
            if len(kw)!=len(n.keywords):raise Unsupported('Duplicate keyword')
            if isinstance(f,ast.Name):
                if f.id in self.math_aliases:return self.checked(getattr(math,self.math_aliases[f.id])(*a,**kw))
                if f.id in self.functions:
                    return self.safe_function(f.id,a,kw)
                if f.id in PURE:
                    if f.id=='range':
                        result=range(*a,**kw)
                        if len(result)>2000:raise Unsupported('Range limit')
                        return result
                    if f.id in ('sum','min','max','zip','enumerate','list','tuple'):
                        for arg in a:
                            if type(arg) in (list,tuple,range,str,dict):self.charge(len(arg))
                    result=PURE[f.id](*a,**kw)
                    if f.id in ('zip','enumerate'):result=list(result)
                    return self.checked(result)
                if f.id=='show_object':return None
            elif isinstance(f,ast.Attribute):
                if f.attr.startswith('_'):raise Unsupported('Private method')
                if isinstance(f.value,ast.Name):
                    if f.value.id==self.alias and f.attr in CQ_CTORS:return getattr(self.cq,f.attr)(*a,**kw)
                    if f.value.id=='math' and f.attr in MATH:return self.checked(getattr(math,f.attr)(*a,**kw))
                if isinstance(f.value,ast.Attribute) and isinstance(f.value.value,ast.Name) and f.value.value.id==self.alias:
                    c=f.value.attr
                    if c in CQ_FACTORY and f.attr in CQ_FACTORY[c]:return getattr(getattr(self.cq,c),f.attr)(*a,**kw)
                    if c=='selectors' and f.attr in SEL:return getattr(self.cq.selectors,f.attr)(*a,**kw)
                if f.attr in ('append','extend') and len(a)==1 and not kw:
                    self.extend_data(self.expr(f.value),a if f.attr=='append' else a[0])
                    return None
                if f.attr=='Center' and not a and not kw:
                    obj=self.expr(f.value)
                    if isinstance(obj,self.cq.Shape):return obj.Center()
                if f.attr in ('rarray','polarArray','polygon','regularPolygon'):
                    counts={'rarray':((2,'xCount'),(3,'yCount')),'polarArray':((3,'count'),),'polygon':((0,'nSides'),),'regularPolygon':((1,'n'),)}
                    size=1
                    for i,k in counts[f.attr]:
                        v=a[i] if i<len(a) else kw.get(k,1)
                        if type(v)!=int or not 1<=v<=2000:raise Unsupported('Array size')
                        size*=v
                    if size>2000:raise Unsupported('Array size')
                if f.attr in METHODS:
                    obj=self.expr(f.value)
                    if isinstance(obj,self.geometry_types):return self.checked(getattr(obj,f.attr)(*a,**kw))
            raise Unsupported('Non-whitelisted call: '+ast.unparse(f)[:120])
        raise Unsupported('Non-whitelisted expression: '+type(n).__name__)
    def safe_function(self,name,args,kwargs):
        if self.depth>=12:raise Unsupported('Function call depth limit')
        f,closure,functions,defaults=self.functions[name]
        params=[x.arg for x in f.args.args];old=self.vars;scope=dict(closure)
        previous=self.functions
        if len(args)>len(params) or any(k not in params or k in params[:len(args)] for k in kwargs):raise Unsupported('Invalid function arguments')
        bound=dict(zip(params,args));bound.update(kwargs)
        for k,value in defaults.items():bound.setdefault(k,value)
        if set(bound)!=set(params):raise Unsupported('Missing function argument')
        scope.update(bound);self.depth+=1;self.vars=scope;self.functions=dict(functions)
        try:
            for stmt in f.body:self.stmt(stmt)
        except _Return as r:return r.value
        finally:self.depth-=1;self.vars=old;self.functions=previous
        return None
    def stmt(self,s):
        self.tick()
        if isinstance(s,ast.FunctionDef):
            if s.decorator_list or s.args.posonlyargs or s.args.vararg or s.args.kwarg or s.args.kwonlyargs or s.name.startswith('_') or s.name in PURE or s.name in ('cq','math','show_object') or s.name in self.functions:raise Unsupported('Unsupported function declaration')
            if any(a.arg.startswith('_') or a.arg in ('cq','math') for a in s.args.args):raise Unsupported('Invalid function argument')
            params=[a.arg for a in s.args.args]
            if len(set(params))!=len(params):raise Unsupported('Duplicate argument')
            defaults={k:self.expr(v) for k,v in zip(params[len(params)-len(s.args.defaults):],s.args.defaults)}
            self.functions[s.name]=(s,self.vars,self.functions,defaults)
            return
        if isinstance(s,ast.Return):
            if not self.depth:raise Unsupported('Return outside function')
            raise _Return(self.expr(s.value) if s.value else None)
        if isinstance(s,ast.AnnAssign):
            if s.value is None:raise Unsupported('Missing annotated value')
            self.assign(s.target,self.expr(s.value));return
        if self.depth and isinstance(s,(ast.Import,ast.ImportFrom)):raise Unsupported('Function imports')
        if isinstance(s,ast.Import):
            for a in s.names:
                if a.name=='cadquery' and a.asname=='cq':continue
                if a.name=='math' and not a.asname:continue
                raise Unsupported('Non-whitelisted import '+a.name)
            return
        if isinstance(s,ast.ImportFrom) and s.module=='math' and s.level==0:
            for a in s.names:
                if a.name not in MATH|{'pi','e','tau'}:raise Unsupported('Non-whitelisted math symbol')
                if a.name in MATH:self.math_aliases[a.asname or a.name]=a.name
                else:self.vars[a.asname or a.name]=getattr(math,a.name)
            return
        if isinstance(s,ast.Assign):
            v=self.expr(s.value)
            for t in s.targets:self.assign(t,v)
            return
        if isinstance(s,ast.Expr):self.expr(s.value);return
        if isinstance(s,ast.AugAssign) and isinstance(s.target,ast.Name):
            self.assign(s.target,self.expr(ast.BinOp(left=s.target,op=s.op,right=s.value)));return
        if isinstance(s,ast.For) and not s.orelse:
            it=self.expr(s.iter)
            if not isinstance(it,(list,tuple,range)) or len(it)>1000:raise Unsupported('Loop limit')
            for i,v in enumerate(it):
                if i>=1000:raise Unsupported('Growing loop')
                self.assign(s.target,v)
                for b in s.body:self.stmt(b)
            return
        if isinstance(s,ast.If):
            for b in s.body if self.expr(s.test) else s.orelse:self.stmt(b)
            return
        raise Unsupported('Non-whitelisted statement: '+type(s).__name__)
    def run(self,code):
        if len(code)>200_000:raise Unsupported('Reference code too large')
        tree=ast.parse(code)
        if sum(1 for _ in ast.walk(tree))>30000:raise Unsupported('AST size')
        for s in tree.body:self.stmt(s)
        if 'result' not in self.vars:raise Unsupported('No result variable')
        obj=self.vars['result'];obj=obj.val() if isinstance(obj,self.cq.Workplane) else obj
        if not isinstance(obj,self.cq.Shape) or not obj.Solids():raise Unsupported('Reference result not valid solid geometry')
        return obj


def deterministic_execution_repair(code):
    """Repair syntax conventions only, never invent missing geometry.
    No general exec, file access, arbitrary imports, or guessed operations.
    Returns canonical code and a small explicit change log, or raises.
    """
    text=code.strip();changes=[]
    fence=re.fullmatch(r'```(?:python|py)?\s*\n(.*?)```',text,re.S)
    if fence:text=fence.group(1).strip();changes.append('remove_complete_code_fence')
    tree=ast.parse(text);mapping={};seen_import=False;body=[]
    allowed_direct=CQ_CTORS|set(CQ_FACTORY)|{'selectors'}
    for stmt in tree.body:
        if isinstance(stmt,ast.Import):
            remaining=[]
            for a in stmt.names:
                if a.name=='cadquery':
                    alias=a.asname or 'cadquery';seen_import=True
                    if alias!='cq':mapping[alias]=ast.Name(id='cq',ctx=ast.Load());changes.append('normalize_cadquery_alias')
                else:remaining.append(a)
            if remaining:body.append(ast.Import(names=remaining))
            if any(a.name=='cadquery' for a in stmt.names):body.append(ast.Import(names=[ast.alias(name='cadquery',asname='cq')]))
        elif isinstance(stmt,ast.ImportFrom) and stmt.module=='cadquery' and stmt.level==0:
            if any(a.name not in allowed_direct for a in stmt.names):raise Unsupported('Unapproved CAD import')
            seen_import=True
            for a in stmt.names:
                name=a.asname or a.name
                if name in mapping:raise Unsupported('Ambiguous CAD alias')
                mapping[name]=ast.Attribute(value=ast.Name(id='cq',ctx=ast.Load()),attr=a.name,ctx=ast.Load())
            body.append(ast.Import(names=[ast.alias(name='cadquery',asname='cq')]))
            changes.append('normalize_whitelisted_cadquery_imports')
        else:body.append(stmt)
    # Refuse if alias has been rebound or scoped; don't reinterpret a
    # geometry variable/argument as a constructor or module.
    stores={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del))}
    stores|={n.arg for n in ast.walk(tree) if isinstance(n,ast.arg)}
    stores|={n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    if set(mapping)&stores:raise Unsupported('Shadowed CAD import cannot be deterministically repaired')
    tree.body=body
    import copy
    class Alias(ast.NodeTransformer):
        def visit_Name(self,n):
            return ast.copy_location(copy.deepcopy(mapping[n.id]),n) if isinstance(n.ctx,ast.Load) and n.id in mapping else n
    tree=Alias().visit(tree)
    if 'result' not in stores and tree.body:
        last=tree.body[-1]
        # Only explicit FINAL show_object(name) establishes output intent.
        if isinstance(last,ast.Expr) and isinstance(last.value,ast.Call) and isinstance(last.value.func,ast.Name) and last.value.func.id=='show_object' and len(last.value.args)==1 and isinstance(last.value.args[0],ast.Name):
            name=last.value.args[0].id
            if name not in stores:raise Unsupported('Displayed result is not an assigned solid')
            tree.body.insert(-1,ast.Assign(targets=[ast.Name(id='result',ctx=ast.Store())],value=ast.Name(id=name,ctx=ast.Load())))
            changes.append('bind_explicit_displayed_output')
    if not changes:raise Unsupported('No deterministic syntax-convention repair available')
    result=ast.unparse(ast.fix_missing_locations(tree))
    # Full restricted interpreter validates the canonicalized program.
    shape=GeometryInterpreter().run(result)
    return result,dict(changes=changes,valid_solid=True,geometry_invented=False)
