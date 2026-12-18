import tempfile,os,unittest
from pathlib import Path
def workdir(suffix=None,prefix=None,dir=None):
    import uuid
    path=Path(dir or os.getcwd())/((prefix or 'case')+uuid.uuid4().hex+(suffix or ''))
    path.mkdir(mode=0o755)
    return str(path.resolve())
tempfile.mkdtemp=workdir
unittest.main(module=None,argv=['tests','discover'])
