from numpy.typing import ArrayLike
from array_api_compat import device
from .method import ReconMethod
from ambr import Projector, ScanSpectrum, Material, PriorSequence, PseudoMaterial

class IMPACT(ReconMethod):
    """Implementation of the Iterative Maximum-likelihood Polychromatic Algorithm for CT (IMPACT).

    De Man et al., “An Iterative Maximum-Likelihood Polychromatic Algorithm for CT,” 
    IEEE TMI, vol. 20, no. 10, pp. 999-1008, 2001, doi: 10.1109/42.959297.

    Attributes
    -------------------
    recon: ArrayLike
        Current value of the reconstruction volume.

    Methods
    -----------------
    iterate(n_iter: int = 10, initial_estimate: ArrayLike = None)
        Run the IMPACT reconstruction for a specific number of iterations.
    """

    def __init__(self, projector: Projector, sinogram: ArrayLike, spectrum: ScanSpectrum, base_materials: list[Material], 
                 blank: ArrayLike = None, mask: ArrayLike = None, prior: PriorSequence = None, 
                 reference_energy: float = None, number_of_subsets: int = None, convex_weights: bool = False):
        """Implementation of the Iterative Maximum-likelihood Polychromatic Algorithm for CT (IMPACT).

        Args:
            projector (Projector): Any projector from the ambr.projector module.
            sinogram (ArrayLike): Sinogram in intensity domain.
            spectrum (ScanSpectrum): Spectral information for input sinogram.
            base_materials (list[Material]): Material basis used for the attenuation LUT.
            blank (ArrayLike, optional): Blank scan (i.e. sinogram without object). Defaults to 1.
            mask (ArrayLike, optional): Mask indicating which voxels will be updated.
            prior (PriorSequence, optional): Sequence of priors used for regularization.
            reference_energy (float, optional): Reference energy in keV for the material decomposition.
            number_of_subsets (int, optional): Projections are split in subsets when applying image updates. 
            convex_weights (bool, optional): Use convex update weights [https://doi.org/10.1109/83.465107]
        """
        super().__init__(projector, sinogram, blank, prior=prior, number_of_subsets=number_of_subsets)
        self._update_mask(mask)
        self._spectrum = spectrum
        self._base_mat = base_materials
        self._ref_kev  = spectrum.reference_energy if reference_energy is None else reference_energy
        self._convex_weights = convex_weights

        # Set decomposition basis
        self._kn_mat = PseudoMaterial('KLEIN_NISHINA')
        self._pe_mat = PseudoMaterial('EMIN3')
        self._kn_mat.set_scale(1/self._kn_mat.mu(self._ref_kev))
        self._pe_mat.set_scale(1/self._pe_mat.mu(self._ref_kev))
        self._kn = self._xp.asarray(self._kn_mat.mu(spectrum.en_bins), device=device(sinogram), dtype=self._fp32)
        self._pe = self._xp.asarray(self._pe_mat.mu(spectrum.en_bins), device=device(sinogram), dtype=self._fp32)
        self._attenuation = self._xp.stack((self._kn,self._pe), axis=1)

        # Prepare attenuation parameterization
        self._lut_xs_attenuation    = [self._ZERO]
        self._lut_a                 = None
        self._lut_b                 = None
        self._lut_photo_attenuation = [self._ZERO]
        self._lut_photo_gradient    = []
        self._lut_photo_offset      = []
        self._lut_klein_attenuation = [self._ZERO]
        self._lut_klein_gradient    = []
        self._lut_klein_offset      = []
        self._generate_attenuation_lut()

        # Initialize projector / backprojector
        self._projector.prepare_proj()
        self._projector.prepare_back()

        # Generate combined photon count + detector sensitivity for all angles
        dwsp_dim = (self._projector.geometry.number_of_angles, len(self._spectrum.en_bins))
        self._dwsp_bins = self._xp.zeros(dwsp_dim, dtype=self._fp32)
        temp_dwsp = self._xp.asarray(self._spectrum.sp_bins * self._spectrum.dw_bins, dtype=self._fp32)
        for spectrum_idx in range(self._spectrum.n_spectra):
            idx_angles = self._spectrum.angles_of_spectrum(spectrum_idx)
            self._dwsp_bins[idx_angles,:] = temp_dwsp[spectrum_idx,:]
        if self._recon.ndim == 2:     # 2d reconstruction
            newshape = dwsp_dim+(1, )
        elif self._recon.ndim == 3:   # 3d reconstruction
            newshape = dwsp_dim+(1,1)
        else:
            raise NotImplementedError("Invalid number of dimensions for MLMADE.")
        self._dwsp_bins = self._xp.reshape(self._dwsp_bins, newshape)

    def _update_mask(self, mask: ArrayLike = None) -> None:
        self._mask = mask

    def _generate_attenuation_lut(self) -> None:
        # 1. Check if materials are sorted
        for material in self._base_mat:
            mu = material.mu(self._ref_kev)
            assert mu > self._lut_xs_attenuation[-1]
            self._lut_xs_attenuation.append(self._xp.asarray(mu, device=device(self._recon), dtype=self._fp32))

        # 2. Decompose materials in photo-electric and compton components
        basis = [self._kn_mat, self._pe_mat]
        for material in self._base_mat:
            kn_weight, pe_weight = material.decomposition(basis, self._spectrum.en_bins, self._spectrum.weights)
            self._lut_klein_attenuation.append(self._xp.asarray(kn_weight, device=device(self._recon), dtype=self._fp32))
            self._lut_photo_attenuation.append(self._xp.asarray(pe_weight, device=device(self._recon), dtype=self._fp32))

        # 3. Generate piecewise gradients
        for idx in range(len(self._lut_xs_attenuation)-1):
            dx  = self._lut_xs_attenuation[idx+1]    - self._lut_xs_attenuation[idx]
            gkn = self._lut_klein_attenuation[idx+1] - self._lut_klein_attenuation[idx]
            gpe = self._lut_photo_attenuation[idx+1] - self._lut_photo_attenuation[idx]
            self._lut_klein_gradient.append(gkn/dx)
            self._lut_photo_gradient.append(gpe/dx)
        self._lut_klein_gradient = self._xp.asarray(self._lut_klein_gradient)
        self._lut_photo_gradient = self._xp.asarray(self._lut_photo_gradient)

        # 4. Generate piecewise offsets
        for idx in range(len(self._lut_xs_attenuation)-1):
            off_kn = self._lut_klein_attenuation[idx] - self._lut_klein_gradient[idx] * self._lut_xs_attenuation[idx]
            off_pe = self._lut_photo_attenuation[idx] - self._lut_photo_gradient[idx] * self._lut_xs_attenuation[idx]
            self._lut_klein_offset.append(off_kn)
            self._lut_photo_offset.append(off_pe)
        self._lut_klein_offset = self._xp.asarray(self._lut_klein_offset)
        self._lut_photo_offset = self._xp.asarray(self._lut_photo_offset)

        # 5. Generate attenuation bin thresholds such that difference with attenuation falls in correct bin
        bin_start = []
        bin_stop  = []

        bin_start.append(self._xp.asarray(-1.0, device=device(self._sinogram), dtype=self._fp32))
        for idx in range(len(self._lut_xs_attenuation)-2):
            bin_start.append(self._lut_xs_attenuation[idx+1])
            bin_stop.append( self._lut_xs_attenuation[idx+1])
        bin_stop.append(self._xp.asarray(1e3, device=device(self._sinogram), dtype=self._fp32))

        new_shape = (len(self._lut_xs_attenuation)-1,) + tuple([1 for i in range(self.recon.ndim)])
        self._lut_a = self._xp.reshape(self._xp.asarray(bin_start, dtype=self._xp.float32), new_shape)
        self._lut_b = self._xp.reshape(self._xp.asarray(bin_stop,  dtype=self._xp.float32), new_shape)
        self._lut_b = self._xp.nextafter(self._lut_b, self._lut_a)

        return None

    def iterate(self, n_iter: int = 10, initial_estimate: ArrayLike = None) -> ArrayLike:
        """Run the IMPACT reconstruction for a specific number of iterations.

        Args:
            n_iter (int, optional): Number of iterations. Defaults to 10.
            initial_estimate (ArrayLike, optional): Initialization of the reconstruction volume. Defaults to None.

        Returns:
            ArrayLike: Reconstructed volume.
        """
        if initial_estimate is not None:
            self._recon = initial_estimate

        # Set subset slices, si will vary for each subset
        si, sj, sk = self.geometry.subset0_ijk

        prior_scale = self._ONE * self.geometry.number_of_angles

        # Assign memory
        calctrans  = self._xp.zeros_like(self._sinogram[si:sj:sk,...])
        tempsino   = self._xp.zeros_like(self._sinogram[si:sj:sk,...])
        psi_photo  = self._xp.zeros_like(self._sinogram[si:sj:sk,...])
        psi_klein  = self._xp.zeros_like(self._sinogram[si:sj:sk,...])
        sino_photo = self._xp.zeros_like(self._sinogram[si:sj:sk,...])
        sino_klein = self._xp.zeros_like(self._sinogram[si:sj:sk,...])

        psi_t = self._xp.stack((sino_klein, sino_photo))
        psi_a = self._xp.zeros_like(psi_t)

        update    = self._xp.zeros_like(self._recon)
        stepsize  = self._xp.zeros_like(self._recon)
        tmp_photo = self._xp.zeros_like(self._recon)
        tmp_klein = self._xp.zeros_like(self._recon)

        for n in range(n_iter):

            for subset in self.geometry.subsets:

                # Subset parameters
                si = subset["offset"]
                na = subset["len"]

                # 1. Apply forward model
                tmp = (self.recon[None,...] - self._lut_a) * (self.recon[None,...] - self._lut_b)
                bin = self._xp.where(tmp <= self._ZERO, self._ONE, self._ZERO)

                tmp_klein = self._xp.tensordot(self._lut_klein_gradient, bin, axes=1) * self.recon \
                          + self._xp.tensordot(self._lut_klein_offset,   bin, axes=1)
                tmp_photo = self._xp.tensordot(self._lut_photo_gradient, bin, axes=1) * self.recon \
                          + self._xp.tensordot(self._lut_photo_offset,   bin, axes=1)

                self._projector.proj(tmp_klein, sino_klein, subset=subset)
                self._projector.proj(tmp_photo, sino_photo, subset=subset)

                psi_t = self._xp.stack((sino_klein, sino_photo))
                calctrans, psi_a, _ = self.spectral_model(psi_t, self._attenuation, self._dwsp_bins,
                                                          slice(na), slice(si,sj,sk), calctrans, psi_a)
                psi_klein = psi_a[0,...]
                psi_photo = psi_a[1,...]

                # 2. Reduce for later use
                calctrans = self._xp.maximum(calctrans, self._SMALL)
                tempsino[:na:,...] = self._ONE/calctrans[:na:,...]
                psi_klein *= tempsino # always occurs as Y_phi   / hat{y}
                psi_photo *= tempsino # always occurs as Y_theta / hat{y}

                # 3. Calculate update
                tempsino[:na:,...] = (calctrans[:na:,...] - self._sinogram[si:sj:sk,...])
                sino_klein = tempsino * psi_klein
                sino_photo = tempsino * psi_photo

                tmp_klein = self._xp.tensordot(self._lut_klein_gradient, bin, axes=1)
                tmp_photo = self._xp.tensordot(self._lut_photo_gradient, bin, axes=1)

                if self._mask is not None:
                    tmp_klein *= self._mask
                    tmp_photo *= self._mask

                self._projector.back(update, sino_klein, subset=subset)
                update *= tmp_klein
                self._projector.back(stepsize, sino_photo, subset=subset)
                update += tmp_photo * stepsize

                # 4. Calculate stepsize (ignoring 2nd order terms)
                self._projector.proj(tmp_klein, sino_klein, subset=subset)
                self._projector.proj(tmp_photo, sino_photo, subset=subset)

                sino_klein[:na:,...] *= self._sinogram[si:sj:sk,...]
                sino_photo[:na:,...] *= self._sinogram[si:sj:sk,...]
                tempsino = sino_klein * psi_klein + sino_photo * psi_photo

                #  a) calculate M-term
                psi_klein *= tempsino
                self._projector.back(stepsize, psi_klein, subset=subset)
                stepsize *= tmp_klein

                #  b) calculate N-term
                psi_photo *= tempsino
                self._projector.back(tmp_klein, psi_photo, subset=subset)
                stepsize += tmp_photo * tmp_klein

                # 5. Modify image update based on prior information
                if self._prior is not None:
                    update   *= prior_scale / na
                    stepsize *= prior_scale / na
                    self._prior.compute(self._recon)
                    update   += self._prior.update
                    stepsize += self._prior.stepsize

                # 6. Apply update
                stepsize = self._xp.maximum(stepsize, self._SMALL)
                stepsize = self._ONE / stepsize

                if self._mask is not None: update *= self._mask
                self._recon += update * stepsize
                self._recon  = self._xp.maximum(self._recon, -self._ONE)

                # 7. Apply joint update from prior
                if self._prior is not None:
                    self._recon = self._prior.apply(self._recon, stepsize)

                # 8. Set update weights
                if self._convex_weights:
                    self._mask = self._xp.maximum(self._recon, self._ZERO)

        return self._recon

__all__ = ['IMPACT']
