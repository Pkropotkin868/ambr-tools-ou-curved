from numpy.typing import ArrayLike
from array_api_compat import array_namespace, device
from ambr import Geometry

__all__ = []

def estimate_blank(sinogram: ArrayLike, geometry: Geometry, 
                   threshold: float = None, flatfield: ArrayLike = None) -> ArrayLike:
    """Estimate blank scan for input with requested properties.

    TODO: apply flatfield correction to sinogram so blank is constant per angle
    """

    xp = array_namespace(sinogram)
    na = geometry.number_of_angles

    if threshold is None:
        threshold_xp = _otsu_threshold(sinogram)
    else:
        threshold_xp = xp.asarray(threshold, dtype=xp.float32, device=device(sinogram))

    if flatfield is None:
        blank_estimate = xp.ones((na,1,1), device=device(sinogram), dtype=xp.float32)
    else:
        blank_estimate = flatfield

    for a in range(na):
        proj = sinogram[a,...]
        flat = blank_estimate[a,...]

        proj /= flat
        scale = xp.median(proj[proj > threshold_xp])

        blank_estimate[a,...] = scale * flat

    return blank_estimate

def _otsu_threshold(sinogram: ArrayLike) -> ArrayLike:
    """N. Otsu, "A Threshold Selection Method from Gray-Level Histograms," 
    in IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62-66, Jan. 1979
    doi: 10.1109/TSMC.1979.4310076
    """

    NBINS = 32

    xp = array_namespace(sinogram)

    sin_stack = xp.mean(sinogram, axis=0)
    sin_mean  = xp.mean(sin_stack)
    sin_stdev = xp.std(sin_stack)

    histogram_start = sin_mean - sin_stdev
    histogram_stop  = sin_mean + sin_stdev
    histogram_step  = 2*sin_stdev/NBINS

    icv = xp.zeros(NBINS, dtype=xp.float32)

    for n in range(NBINS):
        threshold = histogram_start + (n+1)*histogram_step

        batch0 = sin_stack[sin_stack <  threshold]
        batch1 = sin_stack[sin_stack >= threshold]

        if xp.any(batch0) and xp.any(batch1):
            m0 = xp.mean(batch0)
            v0 = xp.std(batch0)**2
            m1 = xp.mean(batch1)
            v1 = xp.std(batch1)**2
            icv[n] = m0*v0+m1*v1
        else:
            icv[n] = xp.inf

    return histogram_start + (xp.argmin(icv)+1) * histogram_step
