from numpy.typing import ArrayLike
from array_api_compat import array_namespace, device
from ambr import System

__all__ = []

def apply_scatter_correction(sinogram: ArrayLike, blank: ArrayLike, system: System) -> ArrayLike:
    """Estimate scatter and apply correction for given input.

    Anticipated use: call NN inference specific to the defined system to estimate scatter,
    then subtract those values from the input sinogram.
    """
    return sinogram
