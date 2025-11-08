import numpy as np
from numpy.typing import ArrayLike
from array_api_compat import array_namespace, device

def _gaussian_function(f: ArrayLike, c: ArrayLike):
    """Gaussian function for fitting NPS: A*exp(-(f/B)^2) + C*exp(-(f/D)^2).

    Args:
        f (ArrayLike): Frequency.
        c (ArrayLike): Gaussian fit parameters.

    Returns:
        ArrayLike: Fitted NPS.
    """
    xp = array_namespace(f)
    return c[0] * xp.exp(- (f/c[1]) ** 2) + c[2] * xp.exp(- (f/c[3]) ** 2)

def _lorentzian_function(f: ArrayLike, c: ArrayLike):
    """Lorentzian function for fitting MTF: A/(1+(f/B)^2) + (1-A)/(1+(f/C)^2).

    Args:
        f (ArrayLike): Frequency.
        c (int): Lorentzian fit parameters.

    Returns:
        ArrayLike: Fitted MTF.
    """
    return c[0] / (1 + (f/c[1])**2) + (1-c[0]) / (1 + (f/c[2])**2)

def _pad_array(arr, pad_u, pad_v):
    """Perform padding on the sinogram slice based on the library used.

    Args:
        arr: input 2D slice of the sinogram.
        pad_u (int): padding length in u-direction.
        pad_v (int): padding length in v-direction.

    Returns:
        Padded sinogram slice.
    """
    xp = array_namespace(arr)

    # Reflective padding for u direction (top/bottom) and v direction (left/right)
    top_u, bottom_u = xp.flip(arr[1:pad_u + 1], axis=0), xp.flip(arr[-pad_u - 1:-1], axis=0)
    padded_arr_u = xp.concat([top_u, arr, bottom_u], axis=0)

    left_v, right_v = xp.flip(padded_arr_u[:, 1:pad_v + 1], axis=1), xp.flip(padded_arr_u[:, -pad_v - 1:-1], axis=1)
    padded_arr = xp.concat([left_v, padded_arr_u, right_v], axis=1)

    return padded_arr
