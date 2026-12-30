"""topocorr: terrain illumination correction and illumination-artefact tests.

topocorr works on Landsat 5-9 Collection 2 Level 2 and Sentinel-2 L2A collections in
Google Earth Engine. It computes the local solar illumination of every acquisition from
the DEM and the image's sun angles, flags shadowed and steep pixels, and applies the
standard terrain corrections.

>>> import topocorr
>>> topocorr.flags.decode(6)
['self_shadow', 'steep']
"""

from . import flags, status
from .artefact import diagnose
from .comparison import compare, load_tables
from .comparison_export import compare_export
from .correction import correct, normalized_difference
from .interval import block_interval, block_sd
from .masking import masks
from .model import fit
from .sensors import collection
from .stack import StackModel, load_model

__version__ = "0.4.0.dev0"

__all__ = [
    "StackModel",
    "__version__",
    "block_interval",
    "block_sd",
    "collection",
    "compare",
    "compare_export",
    "correct",
    "diagnose",
    "fit",
    "flags",
    "load_model",
    "load_tables",
    "masks",
    "normalized_difference",
    "status",
]
