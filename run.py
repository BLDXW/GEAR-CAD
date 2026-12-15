from pipeline import process,View,Node
from history import Versions
from eac import dump
from pathlib import Path
import sys,numpy as np,json

stock=(Node('plate','box',(('width',40.),('length',30.),('height',8.))),)
def case(name,wrong=False):
    x=10 if name=='A' else 30
    views=[]
    y,u=np.indices((300,400))/10
    for i in range(3):
        z=np.random.default_rng(i+x+int(wrong)*100).normal(0,.006,u.shape)
        mask=np.hypot(u-x,y-15)<=2
        z[mask]+=12 if name=='A' or (wrong and i==2) else 4
        views.append(View(str(i),z,10))
    return (x,15,6),views[:2],views[2:]

def main(folder):
    folder=Path(folder);folder.mkdir(exist_ok=False)
    db=Versions(folder/'history.sqlite',stock)
    try:
        reports=[]
        for name,bad in [('A',False),('B',True),('B',False)]:
            r=process(db,name,*case(name,bad))
            reports.append(r)
            print(name,r)
            db.export(folder/(str(len(reports))+'.step'))
        (folder/'part.json').write_text(dump(db.current()))
        (folder/'report.json').write_text(json.dumps(reports,indent=2))
    finally: db.db.close()
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else 'run44')
