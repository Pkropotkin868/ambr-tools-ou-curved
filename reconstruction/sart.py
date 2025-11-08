from numpy.typing import ArrayLike
from .method import ReconMethod
from ambr import Projector

class SART(ReconMethod):
    """Simultaneous Algebraic Reconstruction Technique
  
    Implementation of the Simultaneous Algebraic Reconstruction Technique,
    based on work of Andersen and Kak https://doi.org/10.1016/0161-7346(84)90008-7

    Attributes
    -------------------
    recon: ArrayLike
        Current value of the reconstruction volume.

    Methods
    -----------------
    iterate(self, n_iter: int = 10, initial_estimate: ArrayLike = None)
        Run the SART reconstruction for a specific number of iterations.
    """

    def __init__(self, projector: Projector, sinogram: ArrayLike, mask: ArrayLike = None):
        """Implementation of the Simultaneous Algebraic Reconstruction Technique

        Args:
            projector (Projector): Any projector from the ambr.projector module.
            sinogram (ArrayLike): Sinogram in log-converted domain.
            mask (ArrayLike, optional): Mask indicating which voxels will be updated.
        """
        super().__init__(projector, sinogram)

        # Create field-of-view sinogram / volume weights
        self._projector.prepare_proj()
        self._projector.prepare_back()

        self._fov = self.generate_fov_sinogram(mask)
        self._fov = self._xp.maximum(self._fov, self._SMALL)
        self._fov = self._xp.negative(self._fov)
        self._fov = self._ONE / self._fov

        tmp_sin = self._xp.ones_like(sinogram)
        tmp_vol = self._xp.zeros(projector.volume_size, dtype=self._fp32)
        self._projector.back(tmp_vol, tmp_sin)
        tmp_vol = self._xp.maximum(tmp_vol, self._SMALL)
        tmp_vol = self._ONE / tmp_vol
        self._mask = tmp_vol if mask is None else tmp_vol * mask

    def iterate(self, n_iter: int = 10, initial_estimate: ArrayLike = None) -> ArrayLike:
        """Run the SART reconstruction for a specific number of iterations.

        Args:
            n_iter (int, optional): Number of iterations. Defaults to 10.
            initial_estimate (ArrayLike, optional): Initialization of the reconstruction volume. Defaults to None.

        Returns:
            ArrayLike: Reconstructed volume.
        """
        if initial_estimate is not None:
            self._recon = initial_estimate

        calctrans = self._xp.zeros_like(self._sinogram)
        update    = self._xp.zeros_like(self._recon)

        for n in range(n_iter):
            # 1. Apply forward model
            self._projector.proj(self._recon, calctrans)

            # 2. Backproject gradient
            calctrans -= self._sinogram
            calctrans *= self._fov
            self._projector.back(update, calctrans)

            # 3. Apply update
            self._recon += update * self._mask
            self._recon  = self._xp.maximum(self._recon, -self._ONE)

        del calctrans
        del update

        return self._recon

__all__ = ['SART']
