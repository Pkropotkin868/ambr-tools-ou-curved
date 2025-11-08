from array_api_compat import device
from numpy.typing import ArrayLike
from .prior import PriorMethod

class AnatomicalPrior(PriorMethod):
    """Basic implementation of an anatomical prior.
    
    This prior is essentially a Markov prior with quadratic penalty with a better selection of neighbors.
    These are found by sorting the input image according to the reference image pixel values and then
    applying a 1d smoothing filter with specified width. The result is then rearranged in the original order 
    so that the penalty can be applied to the difference between the original and smoothed pixel values.
    """

    def __init__(self, prior_weight: float, reference: ArrayLike, filter_width: int = 15):
        super().__init__(prior_weight)
        self._ref = reference
        self._width = filter_width

        self._sort = None
        self._flat = None
        self._full = None
        self._filter = None

    def set_volume(self, image: ArrayLike) -> None:
        """Initialize prior parameters that depend on input image properties other than pixel values.

        Args:
            image (ArrayLike): Input image with all properties matching the reconstruction volume for which the prior will be used.

        Returns:
            None: Nothing returned after initialization of all priors in list.
        """
        super().set_volume(image)
        self._step = 2 * self.prior_weight * image.ndim
        self._ref  = self._xp.asarray(self._ref, device=device(image))
        self._sort = self._xp.argsort(self._xp.reshape(self._ref, (-1,)))
        self._full = self._xp.zeros_like(self._ref)
        self._flat = self._xp.zeros(self._sort.shape, dtype=self._xp.float32)

        if self._xp.__name__ not in {'numpy', 'array_api_compat.numpy', 'cupy', 'array_api_compat.cupy'}:
            raise TypeError("Only numpy and cupy arrays are supported in AnatomicalPrior.")
        else:
            if self._xp.__name__ in {'numpy', 'array_api_compat.numpy'}:
                from scipy.ndimage import median_filter
            elif self._xp.__name__ in {'cupy', 'array_api_compat.cupy'}:
                from cupyx.scipy.ndimage import median_filter
            else:
                raise ValueError("This error should be impossible to trigger.")
            self._filter = median_filter

        return None

    def apply_update(self, image: ArrayLike, recip_stepsize: ArrayLike) -> ArrayLike:
        return image

    def add_update(self, image: ArrayLike, update: ArrayLike) -> None:
        """Compute update for a Markov prior with quadratic penalty.

        Args:
            image (ArrayLike): Image for which to compute the prior update.
            update (ArrayLike): Output, accumulated update for all priors.

        Returns:
            None: Nothing returned, use 'update' method to retrieve output.
        """
        img_sorted = self._xp.reshape(image, (-1,))[self._sort]
        img_sorted = self._filter(img_sorted, self._width)
        self._flat[self._sort] = img_sorted
        self._full = self._xp.reshape(self._flat, image.shape)
        update += (self._full - image) * self._beta
        return None

    @property
    def stepsize(self) -> ArrayLike:
        return self._step

__all__ = ['AnatomicalPrior']
