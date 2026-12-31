"""GEAR-CAD public Python interface. Inputs and outputs use pathlib paths."""
from gear10 import main
from observation13 import rank_observations, recommend_orthographic
from direct12 import run, ParametricCAD
from analysis13 import admit, analyze

from echo_preview import VERSION as __version__
__all__ = ["recommend_orthographic", "rank_observations", "run_scene", "main", "run", "admit", "analyze", "ParametricCAD", "__version__"]

def run_scene(scene_path, out, provider=None, **options):
    """Registered feature-plan adapter. Never invoke a legacy delta provider."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from gear10 import finish
    import warnings
    if provider is not None:
        warnings.warn("Legacy AI delta provider disabled. Use structural_ai explicitly.", RuntimeWarning)
    destination = Path(out).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as scratch:
        return finish(Path(scene_path).resolve(), Path(scratch), SimpleNamespace(**options),
                      destination=destination)
