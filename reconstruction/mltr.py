from numpy.typing import ArrayLike
from .method import ReconMethod
from ambr import Projector, PriorSequence

class MLTR(ReconMethod):
    """Maximum Likelihood for TRansmission

    Implementation of the Maximum Likelihood for TRansmission algorithm,
    based on work of Nuyts et al. https://doi.org/10.1007/978-1-4612-1996-5_14

    Attributes
    -------------------
    recon: ArrayLike
        Current value of the reconstruction volume.
    
    Methods
    -----------------
    iterate(self, n_iter: int = 10, initial_estimate: ArrayLike = None)
        Run the MLTR reconstruction for a specific number of iterations.
    """

    def __init__(self, projector: Projector, sinogram: ArrayLike, 
                 blank: ArrayLike = None, mask: ArrayLike = None,
                 prior: PriorSequence = None, number_of_subsets: int = None):
        """Implementation of the Maximum Likelihood for TRansmission algorithm

        Args:
            projector (Projector): Any projector from the ambr.projector module.
            sinogram (ArrayLike): Sinogram in intensity domain.
            blank (ArrayLike, optional): Blank scan (i.e. sinogram without object). Defaults to 1.
            mask (ArrayLike, optional): Mask indicating which voxels will be updated.
            prior (PriorSequence, optional): Sequence of priors used for regularization.
            number_of_subsets (int, optional): Projections are split in subsets when applying image updates. 
        """
        super().__init__(projector, sinogram, blank, prior=prior, number_of_subsets=number_of_subsets)

        # Create field-of-view sinogram weights
        self._mask = mask

        self._projector.prepare_proj()
        self._projector.prepare_back()
        self._fov = self.generate_fov_sinogram(self._mask)

    def iterate(self, n_iter: int = 10, initial_estimate: ArrayLike = None) -> ArrayLike:
        """Run the MLTR reconstruction for a specific number of iterations.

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
        tmp = self._sinogram[si:sj:sk,...]
        calctrans = self._xp.zeros_like(tmp)
        tempsino  = self._xp.zeros_like(tmp)
        update    = self._xp.zeros_like(self._recon)
        stepsize  = self._xp.zeros_like(self._recon)

        for n in range(n_iter):

            for subset in self.geometry.subsets:

                # Subset parameters
                si = subset["offset"]
                na = subset["len"]

                # 1. Apply forward model
                self._projector.proj(self._recon, calctrans, subset=subset, expmin=True)
                calctrans[:na:,...] *= self._blank[si:sj:sk,...]

                # 2. Backproject gradient
                tempsino[:na:,...] = calctrans[:na:,...] - self._sinogram[si:sj:sk,...]
                self._projector.back(update, tempsino, subset=subset)

                # 3. Calculate stepsize
                tempsino[:na:,...] = calctrans[:na:,...] * self._fov[si:sj:sk,...]
                self._projector.back(stepsize, tempsino, subset=subset)

                # x. Modify image update based on prior information
                if self._prior is not None:
                    update   *= prior_scale / na
                    stepsize *= prior_scale / na
                    self._prior.compute(self._recon)
                    update   += self._prior.update
                    stepsize += self._prior.stepsize

                stepsize = self._xp.maximum(stepsize, self._SMALL)
                stepsize = self._ONE / stepsize

                # 4. Apply update
                if self._mask is not None: update *= self._mask
                self._recon += update * stepsize
                self._recon  = self._xp.maximum(self._recon, -self._ONE)

                # 5. Apply joint update from prior
                if self._prior is not None:
                    self._recon = self._prior.apply(self._recon, stepsize)

        del calctrans
        del tempsino
        del update
        del stepsize

        return self._recon

__all__ = ['MLTR']
