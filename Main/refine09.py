"""Former 1.0 API. Only the native 1.5.0-dev pipeline is loaded."""
from gear_api import run_scene
from gear10 import save
from solid09 import build, mesh, render, png

def run(path, out, provider=None, **options):
    return run_scene(path, out, provider, **options)
