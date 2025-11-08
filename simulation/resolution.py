from numpy.typing import ArrayLike
from array_api_compat import array_namespace
from .utils import _lorentzian_function, _pad_array

def apply_mtf(sinogram: ArrayLike, sinogram_pixel_spacing: ArrayLike, mtf_u: ArrayLike, mtf_v: ArrayLike = None, 
              detector_pixel_spacing: ArrayLike = None, pad_u: int = 0, pad_v: int = 0) -> ArrayLike:
    """Apply the provided MTF to the input sinogram.

    Saunders and Samei (2003), A method for modifying the image quality parameters of digital radiographic images. 
    Med. Phys., 30: 3006-3017. https://doi.org/10.1118/1.1621870

    Lorentzian fit of the MTF is determined by 3 parameters: MTF(f) = A/(1+(f/B)^2) + (1-A)/(1+(f/C)^2)
    Pixel spacing and frequency should have compatible units, e.g. cm and 1/cm.

    Args:
        sinogram (ArrayLike): Intensity domain sinogram to which the MTF will be applied.
        sinogram_pixel_spacing (ArrayLike): Pixel spacing of the input sinogram.
        mtf_u (ArrayLike): Fit parameters for the MTF in the u-direction.
        mtf_v (ArrayLike, optional): Fit parameters for the MTF in the v-direction. Uses mtf_u if not provided.
        detector_pixel_spacing (ArrayLike, optional): Detector pixel spacing applied as sinc to input MTF. Defaults to None.
        pad_u (int, optional): padding length in u-direction. Default to zero.
        pad_v (int, optional): padding length in v-direction. Default to zero.

    Returns:
        ArrayLike: Sinogram after blurring by MTF.
    """
    xp = array_namespace(sinogram)
    na, nu, nv = sinogram.shape
    if mtf_v is None: mtf_v = mtf_u
    if detector_pixel_spacing is None: detector_pixel_spacing = sinogram_pixel_spacing

    # Computation of the 2D frequency map (only last index needs 'rfftfreq', cfr. Array API standard))
    fu = xp.fft.fftfreq(nu  + 2*pad_u, d=sinogram_pixel_spacing[0])[:,None]
    fv = xp.fft.rfftfreq(nv + 2*pad_v, d=sinogram_pixel_spacing[1])[None,:]

    # Computation of the Lorentzian MTF in u and v directions
    fittedMTF_u = _lorentzian_function(fu, mtf_u)
    fittedMTF_v = _lorentzian_function(fv, mtf_v)
    fittedMTF = (fittedMTF_u * fittedMTF_v)
    assert xp.min(fittedMTF) >= 0.0
    assert xp.max(fittedMTF) <= 1.0

    # Sinc function to compensate for detector sampling
    s = xp.abs(xp.sinc(fu * detector_pixel_spacing[0]) * xp.sinc(fv * detector_pixel_spacing[1]))
    # Works, but 'sinc' is not in Array API specifications

    # Combine u and v MTFs and adjust with the sinc function
    fittedMTF /= s
    assert xp.min(fittedMTF) >= 0.0
    assert xp.max(fittedMTF) <= 1.1

    # Apply MTF in width in frequency domain and translate back to spatial domain
    for a in range(na):
        tmp = sinogram[a,...]

        # Reflection pad
        if pad_u or pad_v: tmp = _pad_array(tmp, pad_u, pad_v)

        # Apply the MTF and perform inverse FFT
        tmp = xp.fft.irfftn(xp.fft.rfftn(tmp) * fittedMTF)

        # Replace the original sinogram slice with the processed one
        sinogram[a,...] = tmp[pad_u : nu + pad_u, pad_v : nv + pad_v]

    return sinogram

__all__ = ['apply_mtf']
