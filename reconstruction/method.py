from array_api_compat import array_namespace, device
from numpy.typing import ArrayLike
from ambr import Geometry, Projector, PriorSequence

class ReconMethod:
    """Base class for reconstruction methods.
    """

    def __init__(self, projector: Projector, sinogram: ArrayLike, /, blank: ArrayLike = None, *,
                 recon_dim: tuple = None, prior: PriorSequence = None, number_of_subsets: int = None):
        self._xp   = array_namespace(sinogram)
        self._fp32 = self._xp.float32
        self._SMALL = self._xp.sqrt(self._xp.asarray(self._xp.finfo(self._fp32).smallest_normal)) # 1e-19
        self._ZERO  = self._xp.asarray(0.0, device=device(sinogram), dtype=self._fp32)
        self._ONE   = self._xp.asarray(1.0, device=device(sinogram), dtype=self._fp32)
        self._nsub  = number_of_subsets

        # Check if input sinogram is compatible with projection geometry
        s1 = self._xp.asarray(sinogram.shape)
        s2 = self._xp.asarray(projector.projection_size)
        if self._xp.sum((s1-s2)**2): raise ValueError("Sinogram is not compatible with projection geometry.")

        self._sinogram = sinogram
        if blank is None:
            if sinogram.ndim == 2:
                blank_shape = (projector.geometry.number_of_angles,1)
            if sinogram.ndim == 3:
                blank_shape = (projector.geometry.number_of_angles,1,1)
            blank = self._xp.ones(blank_shape, dtype=self._fp32)
        self._blank = blank

        self._geometry = projector.geometry
        self._geometry.create_subsets(number_of_subsets)
        if projector._xp is None:
            projector.set_namespace(sinogram)
        self._projector = projector

        if recon_dim is None: 
            recon_dim = projector.volume_size
        self._recon = self._xp.zeros(recon_dim, dtype=self._fp32)

        self._prior = prior
        if prior is not None:
            self._prior.set_volume(self._recon)

    def generate_fov_sinogram(self, volume: ArrayLike) -> ArrayLike:
        """Generate field-of-view sinogram weights"""
        if volume is None: volume = self._xp.ones(self._projector.volume_size, dtype=self._fp32)
        fov_sino = self._xp.zeros_like(self._sinogram)
        # Explicit loop over subsets
        si, sj, sk = self.geometry.subset0_ijk
        tempsino = self._xp.zeros_like(fov_sino[si:sj:sk,...])
        for subset in self.geometry.subsets:
            si = subset["offset"]
            na = subset["len"]
            self._projector.proj(volume, tempsino, subset=subset)
            fov_sino[si:sj:sk,...] = tempsino[:na:,...]
        return fov_sino

    @property
    def recon(self) -> ArrayLike:
        return self._recon

    @property
    def geometry(self) -> Geometry:
        return self._geometry

    def virtual_monochromatic(self, energy: int) -> ArrayLike:
        return NotImplementedError

    def spectral_model(self, sino_thickness: ArrayLike, attenuation: ArrayLike, weights: ArrayLike,
                       slice_na: slice, slice_ijk: slice, calctrans: ArrayLike, psi_a: ArrayLike, 
                       psi_b: ArrayLike = None) -> tuple[ArrayLike]:
        """Apply the spectral forward model common to polychromatic reconstruction algorithms.

        This model is currently used in both IMPACT and MLMADE and should be reused in any future polychromatic algorithm.
        The main goal of this common implementation is to allow future optimizations to be easily shared.

        Args:
            sino_thickness (ArrayLike): Array containing projected thickness maps for each (virtual) material.
            attenuation (ArrayLike): Linear attenuation values for each material at each energy bin.
            weights (ArrayLike): Combined spectral weights for each view and energy bin.
            slice_na (slice): Slice that sets the size of the current subset.
            slice_ijk (slice): Slice that sets the indices of the current subset.
            calctrans (ArrayLike): Output array for the current sinogram estimate.
            psi_a (ArrayLike): Output array for the stack of material weighted sinogram estimates.
            psi_b (ArrayLike, optional): Output array for the material sum weighted sinogram estimate. Defaults to None.

        Returns:
            tuple[ArrayLike]: Returns the current estimated measurement together with material weighted copies.
        """
        b = False if psi_b is None else True

        if slice_na  is None: slice_na  = slice(self.geometry.number_of_angles)
        if slice_ijk is None: slice_ijk = slice(self.geometry.number_of_angles)

        calctrans   *= 0.0
        psi_a       *= 0.0
        if b: psi_b *= 0.0

        for energy_idx in range(len(attenuation[:,0])):
            tempsino = self._xp.tensordot(attenuation[energy_idx,:], sino_thickness, axes=1)
            tempsino = self._xp.exp(-tempsino)
            tempsino[slice_na,...] *= weights[slice_ijk,energy_idx,...]

            for material_idx in range(len(attenuation[0,:])):
                psi_a[material_idx,...] += attenuation[energy_idx,material_idx] * tempsino
            if b: psi_b += tempsino * self._xp.sum(attenuation[energy_idx,...])
            calctrans += tempsino

        calctrans[slice_na,...]   *= self._blank[slice_ijk,...]
        psi_a[:,slice_na,...]     *= self._blank[slice_ijk,...]
        if b: psi_b[slice_na,...] *= self._blank[slice_ijk,...]

        return calctrans, psi_a, psi_b

__all__ = ['ReconMethod']
