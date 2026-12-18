"""Versioned SQLite store. STEP and program are authoritative together."""
import hashlib,json,os,tempfile
from pathlib import Path
from eac import Ledger,Node,dump,rev,encode
from kernel import artifact,require,read_step

def load(body):
    return tuple(Node(n['name'],n['op'],tuple(map(tuple,n['args'])),tuple(n['parents'])) for n in json.loads(body))

class Versions(Ledger):
    @classmethod
    def from_ai(cls,path,host,proposed):
        """Only trusted host measurements authorize a new AI baseline."""
        from visibility import initial_program
        from copy import copy
        claims,p=initial_program(host,proposed)
        if p is None: return claims,None
        for k in ('source','group','view','key'):
            if {getattr(a,k) for a in host.fit_rows} & {getattr(a,k) for a in host.audit_rows}:
                return claims,None
        other=copy(host)
        other.fit_rows=host.audit_rows
        if initial_program(other,proposed)[1]!=p: return claims,None
        if str(path)!=':memory:' and Path(path).exists():
            raise ValueError('new baseline requires a new file')
        return claims,cls(path,p)

    def __init__(self,path,initial):
        data,report=artifact(initial)
        super().__init__(path,initial)
        self.db.execute('CREATE TABLE IF NOT EXISTS versions(seq INTEGER PRIMARY KEY,rev TEXT,body TEXT,step BLOB,sha TEXT,report TEXT)')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            if self.latest() is None:
                require(rev(self.current())==rev(initial),'different baseline')
                self.save(initial,data,report)
            require(self.latest()[1]==rev(self.current()),'head mismatch')
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.epoch=self.latest()[0]

    def latest(self):
        return self.db.execute('SELECT seq,rev FROM versions ORDER BY seq DESC LIMIT 1').fetchone()

    def save(self,p,data,report):
        self.db.execute('INSERT INTO versions(rev,body,step,sha,report) VALUES(?,?,?,?,?)',
                        (rev(p),dump(p),data,hashlib.sha256(data).hexdigest(),encode(report)))

    def snapshot(self,seq=None):
        if seq is None:
            seq=self.latest()[0]
        row=self.db.execute('SELECT rev,body,step,sha FROM versions WHERE seq=?',(seq,)).fetchone()
        require(row is not None,'unknown version')
        key,body,data,sha=row
        p=load(body)
        require(key==rev(p) and hashlib.sha256(data).hexdigest()==sha,'snapshot corrupt')
        return p,data,read_step(data,p)

    def commit(self,old,p,**event):
        data,report=artifact(p)
        return self.publish(old,p,data,report,'accept',event)

    def publish(self,old,p,data,report,action,event):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            ok=self.latest()==(self.epoch,old) and self.db.execute(
                'UPDATE head SET rev=?,body=? WHERE id=1 AND rev=?',(rev(p),dump(p),old)).rowcount==1
            if ok:
                self.save(p,data,report)
            self.log(**event,result=action if ok else 'stale',version=self.latest()[0])
            self.db.commit()
            if ok:
                self.epoch+=1
            return ok
        except BaseException:
            self.db.rollback()
            raise

    def restore(self,seq):
        old=rev(self.current())
        p,data,report=self.snapshot(seq)
        return self.publish(old,p,data,report,'restore',dict(source=seq,previous=old))

    def export(self,path,seq=None):
        _,data,report=self.snapshot(seq)
        with tempfile.NamedTemporaryFile(dir=Path(path).parent,delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.replace(f.name,path)
        finally:
            Path(f.name).unlink(missing_ok=True)
        return report
