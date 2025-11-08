from numpy.typing import ArrayLike
from .phantom import Phantom
from ambr import Projector, ScanSpectrum

def generate(phantom:      Phantom, 
             projector:    Projector, 
             scanspectrum: ScanSpectrum,
            ) -> ArrayLike:
    """Simulate primary x-ray projection data for a digital phantom.

    Args:
        phantom (Phantom): Input phantom object containing volume and material labels.
        projector (Projector): Any projector from the ambr.projector module.
        scanspectrum (ScanSpectrum): Spectral information of the x-rays to be simulated.

    Raises:
        ValueError: Caused by mismatch in 'phantom' and 'labels' inputs.

    Returns:
        ArrayLike: Sinogram containing simulated measurement of primary x-rays.
    """

    # 1. Initialize array library
    if not phantom.isvalid:
        raise ValueError("Phantom object is not set correctly.")
    xp = phantom.array_namespace
    if projector._xp is None:
        projector.set_namespace(phantom.volume)
    projector.prepare_proj()

    # 2. Generate a thickness maps for all materials
    materials = []

    tm_dim = [len(phantom)]
    tm_dim.extend(projector.projection_size)
    thickness_maps = xp.zeros(tm_dim,dtype=xp.float32)
    temporary_sino = xp.zeros(projector.projection_size, dtype=xp.float32)

    for index, material, volume in phantom:
        materials.append(material)
        projector.proj(volume, temporary_sino)
        thickness_maps[index,...] = temporary_sino
    temporary_sino *= 0

    # 3. Combine thickness maps for the given spectrum
    en_bins = scanspectrum.en_bins # Energy of photons in each bin
    sp_bins = scanspectrum.sp_bins # Number of photons in each bin
    dw_bins = scanspectrum.dw_bins # Signal contribution of photons in each bin

    attenuation = xp.zeros((len(en_bins),len(materials)),dtype=xp.float32)
    for index, material in enumerate(materials):
        attenuation[:,index] = xp.asarray(material.mu(en_bins), dtype=xp.float32)

    for spectrum_idx in range(scanspectrum.n_spectra):
        angles = scanspectrum.angles_of_spectrum(spectrum_idx)

        temporary_sino_idx = temporary_sino[angles,...]
        thickness_maps_idx = thickness_maps[:,angles,...]

        for energy_idx in range(len(en_bins)):
            if sp_bins[spectrum_idx,energy_idx] == 0.0: continue
            if dw_bins[spectrum_idx,energy_idx] == 0.0: continue

            sino_one_energy = xp.tensordot(attenuation[energy_idx,:], thickness_maps_idx, axes=1)
            sino_one_energy = xp.exp(-sino_one_energy) * sp_bins[spectrum_idx,energy_idx]
            temporary_sino_idx += sino_one_energy * dw_bins[spectrum_idx,energy_idx]

        temporary_sino[angles,...] = temporary_sino_idx

    return temporary_sino

__all__ = ['generate']
