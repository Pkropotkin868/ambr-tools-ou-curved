from numpy.typing import ArrayLike
from array_api_compat import array_namespace, device
from array_api_compat import numpy as np
import ambr

def _xp_list() -> list:
    """Create a list containing all installed array libraries."""
    import numpy
    #import array_api_strict as xp
    array_api_list = [numpy]
    if ambr.HAS_CUPY:
        import cupy as xp # pyright: ignore[reportMissingImports]
        array_api_list.append(xp)
    if ambr.HAS_DPCTL:
        from dpctl import tensor as xp # pyright: ignore[reportMissingImports]
        array_api_list.append(xp)
    if ambr.HAS_TORCH:
        import torch as xp # pyright: ignore[reportMissingImports]
        array_api_list.append(xp)
    return array_api_list

def _to_numpy(input: ArrayLike, xp = None) -> np.ndarray:
    """Convert input array to numpy array."""
    if xp is None: xp = array_namespace(input)
    if xp.__name__ in {"torch", "array_api_compat.torch"}:
        output = input.numpy(force=True)
    elif xp.__name__ in {"cupy", "array_api_compat.cupy", "dpctl.tensor"}:
        output = xp.asnumpy(input)
    else:
        output = np.asarray(input)

    return output

class RNG:
    """Class wrapping random number generators in Array API compatible libraries

    Methods: 
        integer(x: ArrayLike, min_val: int, max_val: int): Uniform integer values in [min_val,max_val)
        normal(x: ArrayLike): Normally distributed values with mean=0 and std=1
        uniform(x: ArrayLike): Uniform values in [0,1)
    """

    def __init__(self, array_library: any):
        self._xp = array_library

        self._rng    = None
        self.integer = None
        self.normal  = None
        self.uniform = None

        if self._xp.__name__ in {"torch", "array_api_compat.torch"}:
            self._rng    = self._xp.Generator(self._xp.get_default_device())
            self.integer = self._torch_integer
            self.normal  = self._torch_normal
            self.uniform = self._torch_uniform
        elif self._xp.__name__ in {"cupy", "array_api_compat.cupy", "numpy", "array_api_compat.numpy"}:
            self._rng    = self._xp.random.default_rng()
            self.integer = self._numpy_integer
            self.normal  = self._numpy_normal
            self.uniform = self._numpy_uniform
        else: # fallback: numpy + conversion
            self._rng    = np.random.default_rng()
            self.integer = self._xp_integer
            self.normal  = self._xp_normal
            self.uniform = self._xp_uniform

    # Interface for numpy and cupy is identical
    def _numpy_integer(self, x: ArrayLike, min_val, max_val) -> ArrayLike:
        return self._rng.integers(min_val, max_val, size=x.shape, dtype=self._xp.int32)

    def _numpy_normal(self, x: ArrayLike) -> ArrayLike:
        return self._rng.standard_normal(size=x.shape, dtype=self._xp.float32, out=x)

    def _numpy_uniform(self, x: ArrayLike) -> ArrayLike:
        return self._rng.random(size=x.shape, dtype=self._xp.float32, out=x)

    # Interface for torch 
    def _torch_integer(self, x: ArrayLike, min_val, max_val) -> ArrayLike:
        return self._xp.randint(min_val, max_val, x.shape, generator=self._rng, out=x)

    def _torch_normal(self, x: ArrayLike) -> ArrayLike:
        return x.normal_(generator=self._rng)

    def _torch_uniform(self, x: ArrayLike) -> ArrayLike:
        return x.uniform_(generator=self._rng)

    # Fallback methods add conversion to numpy generator
    def _xp_integer(self, x: ArrayLike, min_val, max_val) -> ArrayLike:
        tmp = self._rng.integers(min_val, max_val, size=x.shape, dtype=np.int32)
        return self._xp.asarray(tmp, device=device(x))

    def _xp_normal(self, x: ArrayLike) -> ArrayLike:
        tmp = self._rng.standard_normal(size=x.shape, dtype=np.float32)
        return self._xp.asarray(tmp, device=device(x))

    def _xp_uniform(self, x: ArrayLike) -> ArrayLike:
        tmp = self._rng.random(size=x.shape, dtype=np.float32)
        return self._xp.asarray(tmp, device=device(x))

__all__ = ['_to_numpy', 'RNG']
