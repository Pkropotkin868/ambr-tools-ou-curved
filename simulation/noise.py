from numpy.typing import ArrayLike
from array_api_compat import array_namespace, device
from ambr import RNG
from .utils import _gaussian_function, _pad_array

def add_noise(sinogram: ArrayLike, pixel_spacing: ArrayLike, mean_var: ArrayLike, nps_u: ArrayLike, nps_v: ArrayLike = None) -> ArrayLike:
    """Add noise colored by input NPS to the provided sinogram, with magnitude set by mean-variance relationship.

    Saunders and Samei (2003), A method for modifying the image quality parameters of digital radiographic images. 
    Med. Phys., 30: 3006-3017. https://doi.org/10.1118/1.1621870

    Linear fit of the mean-variance is determined by 2 parameters: [offset, slope]
    Guassian fit of the NPS is determined by 4 parameters: NPS(f) = A*exp(-(f/B)^2) + C*exp(-(f/D)^2)
    Pixel spacing and frequency should have compatible units, e.g. cm and 1/cm.

    Args:
        sinogram (ArrayLike): Intensity domain sinogram to which the MTF will be applied.
        pixel_spacing (ArrayLike): Pixel spacing of the input sinogram.
        mean_var (ArrayLike): Mean-variance relationship used to set the noise magnitude.
        nps_u (ArrayLike): Fit parameters for the NPS in the u-direction.
        nps_v (ArrayLike, optional): Fit parameters for the NPS in the v-direction. Uses nps_u if not provided.

    Returns:
        ArrayLike: Sinogram with added noise.
    """
    xp = array_namespace(sinogram)
    na, nu, nv = sinogram.shape
    if nps_v is None: nps_v = nps_u

    # Computation of the 2D frequency map (only last index needs 'rfftfreq', cfr. Array API standard)
    fu = xp.fft.fftfreq(nu, d=pixel_spacing[0])[:,None]
    fv = xp.fft.rfftfreq(nv,d=pixel_spacing[1])[None,:]

    # Computation of the fitted NPS in u and v directions
    fittedNPS_u = _gaussian_function(fu, nps_u)
    fittedNPS_v = _gaussian_function(fv, nps_v)

    # Combine u and v NPSs and apply sqrt (instead of when multiplying by frequency domain noise)
    fittedNPS = xp.sqrt(fittedNPS_u * fittedNPS_v)

    # Apply NPS per angle
    noise_generator = RNG(xp)
    white_noise = xp.zeros_like(sinogram[0,...])
    for a in range(na):
        # Generate white noise in image domain
        white_noise = noise_generator.normal(white_noise)

        # Apply sqrt(NPS) to noise in frequency domain
        color_noise = xp.fft.irfftn(xp.fft.rfftn(white_noise) * fittedNPS)

        # Apply smoothing to sinogram
        temp_sino = _pad_array(sinogram[a, ...], 1, 1)
        smoothed_sino  = xp.asarray(temp_sino, copy=True)
        smoothed_sino += xp.roll(temp_sino, shift=-1, axis=0)
        smoothed_sino += xp.roll(temp_sino, shift= 1, axis=0)
        smoothed_sino += xp.roll(temp_sino, shift=-1, axis=1)
        smoothed_sino += xp.roll(temp_sino, shift= 1, axis=1)
        smoothed_sino *= xp.asarray(0.2, dtype=xp.float32, device=device(sinogram))
        smoothed_sino  = smoothed_sino[1:-1,1:-1]

        # Scale noise by mean-variance relation
        color_noise /= xp.std(color_noise)
        color_noise *= xp.sqrt(mean_var[0] + mean_var[1] * smoothed_sino)

        # Add noise to sinogram
        sinogram[a,...] += color_noise

    return sinogram

__all__ = ['add_noise']
