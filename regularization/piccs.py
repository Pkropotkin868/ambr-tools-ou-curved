from array_api_compat import device
from numpy.typing import ArrayLike
from .prior import PriorMethod
from ambr import _to_numpy

class PICCS(PriorMethod):
    """Implementation of prior image constrained compressed sensing.

    Chen, Tang, and Leng, “Prior image constrained compressed sensing (PICCS): 
    A method to accurately reconstruct dynamic CT images from highly undersampled projection data sets,” 
    Med Phys, vol. 35, no. 2, pp. 660-663, 2008, https://dx.doi.org/10.1118/1.2836423.
    """

    def __init__(self, prior_weight: float, *, prior_image: ArrayLike, sparsification: PriorMethod, alpha: float = 0.9):
        super().__init__(prior_weight)
        self._prior_image = prior_image
        self._sparsify = sparsification
        self._alpha = alpha

    def set_volume(self, image: ArrayLike):
        """Initialize prior parameters that depend on input image properties other than pixel values.

        Args:
            image (ArrayLike): Input image with all properties matching the reconstruction volume for which the prior will be used.

        Returns:
            None: Nothing returned after initialization of all priors in list.
        """
        super().set_volume(image)
        self._sparsify.set_volume(image)
        if image.ndim != self._prior_image.ndim: raise ValueError
        self._prior_image = self._xp.asarray(_to_numpy(self._prior_image), device=device(image))
        return None

    def add_update(self, image: ArrayLike, update: ArrayLike) -> None:
        return None

    def apply_update(self, image: ArrayLike, stepsize_bound: ArrayLike) -> ArrayLike:

        # 1. Prior image constraint update
        delta = image - self._prior_image
        delta = self._sparsify.apply_update(delta, stepsize_bound, _alpha=self._alpha) - delta

        # 2. Compressed sensing update
        image = self._sparsify.apply_update(image, stepsize_bound, _alpha=(1-self._alpha))

        # 3. Return image after joint update
        return image + delta

    @property
    def stepsize(self) -> ArrayLike:
        return self._ZERO

__all__ = ['PICCS']
