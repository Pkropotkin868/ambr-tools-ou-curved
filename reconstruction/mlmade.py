from numpy.typing import ArrayLike
from .method import ReconMethod
from ambr import Projector, ScanSpectrum, Material, PriorSequence

class MLMADE(ReconMethod):
    """Implementation of Maximum Likelihood with MAterial DEcomposition (ML-MADE).
  
    Attributes
    -------------------
    recon: ArrayLike
        Current value of the reconstruction volume.
    
    Methods
    -----------------
    iterate(n_iter: int = 10, initial_estimate: ArrayLike = None)
        Run the MLMADE reconstruction for a specific number of iterations.
    virtual_monochromatic(self, energy: np.float32)
        Return the virtual monochromatic reconstruction at the selected energy (keV).
    """

    def __init__(self, projector: Projector, sinogram: ArrayLike, 
                 spectrum: ScanSpectrum, base_materials: list[Material], 
                 blank: ArrayLike = None, mask: ArrayLike = None, 
                 prior: PriorSequence = None):
        """Implementation of Maximum Likelihood with MAterial DEcomposition (ML-MADE).

        Args:
            projector (Projector): Any projector from the ambr.projector module.
            sinogram (ArrayLike): Sinogram in intensity domain.
            spectrum (ScanSpectrum): Spectral information for input sinogram.
            base_materials (list[Material]): Material basis used for the decomposition.
            blank (ArrayLike, optional): Blank scan (i.e. sinogram without object). Defaults to 1.
            mask (ArrayLike, optional): Mask indicating which voxels will be updated.
        """
        recon_dim = [len(base_materials)]
        recon_dim.extend(projector.volume_size)
        super().__init__(projector, sinogram, blank, recon_dim=recon_dim, prior=prior)
        self._spectrum = spectrum
        self._base_mat = base_materials

        # Create field-of-view sinogram weights
        self._mask = mask

        self._projector.prepare_proj()
        self._projector.prepare_back()
        self._fov = self.generate_fov_sinogram(self._mask)

        # Generate array with attenuation values
        self._attenuation = self._xp.zeros((len(self._spectrum.en_bins), len(self._base_mat)), dtype=self._fp32)
        for idx, material in enumerate(self._base_mat):
            self._attenuation[:,idx] = self._xp.asarray(material.mu(self._spectrum.en_bins), dtype=self._fp32)
        self._total_attenuation = self._xp.sum(self._attenuation, axis=1, dtype=self._fp32)

        # Generate combined photon count + detector sensitivity for all angles
        dwsp_dim = (self._projector.geometry.number_of_angles, len(self._spectrum.en_bins))
        self._dwsp_bins = self._xp.zeros(dwsp_dim, dtype=self._fp32)
        temp_dwsp = self._xp.asarray(self._spectrum.sp_bins * self._spectrum.dw_bins, dtype=self._fp32)
        for spectrum_idx in range(self._spectrum.n_spectra):
            idx_angles = self._spectrum.angles_of_spectrum(spectrum_idx)
            self._dwsp_bins[idx_angles,:] = temp_dwsp[spectrum_idx,:]
        if len(recon_dim) == 3:     # 2d reconstruction
            newshape = dwsp_dim+(1, )
        elif len(recon_dim) == 4:   # 3d reconstruction
            newshape = dwsp_dim+(1,1)
        else:
            raise NotImplementedError("Invalid number of dimensions for MLMADE.")
        self._dwsp_bins = self._xp.reshape(self._dwsp_bins, newshape)

    def virtual_monochromatic(self, energy: ArrayLike) -> ArrayLike:
        """Return the virtual monochromatic reconstruction at the selected energy (keV). """        
        base_attenuation = self._xp.zeros(len(self._base_mat), dtype=self._fp32)
        for idx, material in enumerate(self._base_mat):
            base_attenuation[idx] = self._xp.asarray(material.mu(energy), dtype=self._fp32)
        return self._xp.tensordot(base_attenuation, self._recon, axes=1)

    def iterate(self, n_iter: int = 10, initial_estimate: ArrayLike = None) -> ArrayLike:
        """Run the MLMADE reconstruction for a specific number of iterations.

        Args:
            n_iter (int, optional): Number of iterations. Defaults to 10.
            initial_estimate (ArrayLike, optional): Initialization of the reconstruction volume. Defaults to None.

        Returns:
            ArrayLike: Reconstructed volume.
        """
        if initial_estimate is not None:
            self._recon = initial_estimate
        
        calctrans = self._xp.zeros_like(self._sinogram)
        tempsino  = self._xp.zeros_like(self._sinogram)
        update    = self._xp.zeros_like(self._recon)
        stepsize  = self._xp.zeros_like(self._recon)

        material_sinogram_dim = [len(self._base_mat)]
        material_sinogram_dim.extend(self._projector.projection_size)
        psi_t = self._xp.zeros(material_sinogram_dim, dtype=self._fp32)
        psi_a = self._xp.zeros(material_sinogram_dim, dtype=self._fp32)
        psi_b = self._xp.zeros(material_sinogram_dim, dtype=self._fp32)

        for n in range(n_iter):

            # 1. Apply forward model
            for material_idx, material in enumerate(self._base_mat):
                self._projector.proj(self._recon[material_idx,...], psi_t[material_idx,...])

            calctrans, psi_a, psi_b = self.spectral_model(psi_t, self._attenuation, self._dwsp_bins,
                                                          None, None, calctrans, psi_a, psi_b)

            psi_b *=      psi_a * self._fov       / calctrans
            psi_a *= (calctrans - self._sinogram) / calctrans

            # 2. Backproject gradient, calculate stepsize
            for material_idx, material in enumerate(self._base_mat):
                self._projector.back(update[material_idx,...], psi_a[material_idx,...])
                self._projector.back(stepsize[material_idx,...], psi_b[material_idx,...])

            # 3. Modify image update based on prior information
            if self._prior is not None:
                self._prior.compute(self._recon)
                update   += self._prior.update
                stepsize += self._prior.stepsize

            # 4. Apply update
            stepsize = self._xp.maximum(stepsize, self._SMALL)
            stepsize = self._ONE / stepsize
            if self._mask is not None: update *= self._mask

            self._recon += update * stepsize

            # 5. Apply joint update from prior
            if self._prior is not None:
                self._recon = self._prior.apply(self._recon, stepsize)

        del calctrans
        del tempsino
        del update
        del stepsize
        del psi_t
        del psi_a
        del psi_b
        
        return self._recon

__all__ = ['MLMADE']
