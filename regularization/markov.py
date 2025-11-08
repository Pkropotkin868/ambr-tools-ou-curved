from numpy.typing import ArrayLike
from .prior import PriorMethod

class MarkovPrior(PriorMethod):
    """Base class for Markov smoothing priors.

    More information on Markov random field priors:
    Mumcuoglu et al, "Bayesian reconstruction of PET images: methodology and performance analysis." 
    Phys Med Biol 1996; 41: 1777-1807 https://dx.doi.org/10.1088/0031-9155/41/9/015
    """

    def __init__(self, prior_weight: float, delta: float):
        super().__init__(prior_weight)
        self._delta = delta

    def set_volume(self, image: ArrayLike) -> None:
        """Initialize prior parameters that depend on input image properties other than pixel values.

        Args:
            image (ArrayLike): Input image with all properties matching the reconstruction volume for which the prior will be used.

        Returns:
            None: Nothing returned after initialization of all priors in list.
        """
        super().set_volume(image)
        self._step = 2 * self.prior_weight * image.ndim
        return None

    def _zero_slice(self, image: ArrayLike, dimension: int, idx: int) -> ArrayLike:
        """Helper function to zero out specific slices after application of xp.roll()
        """
        if dimension == 0: image[idx,...] *= 0
        if dimension == 1: image[:,idx,...] *= 0
        if dimension == 2: image[:,:,idx,...] *= 0
        if dimension == 3: image[:,:,:,idx,...] *= 0
        if dimension >= 4: raise NotImplementedError
        return image

    def apply_update(self, image: ArrayLike, recip_stepsize: ArrayLike) -> ArrayLike:
        return image

    @property
    def stepsize(self) -> ArrayLike:
        return self._step


class QuadraticPrior(MarkovPrior):
    """Markov smoothing prior with quadratic penalty.

    Mumcuoglu et al, Phys Med Biol 1996; 41: 1777-1807

    Penalty function:
        ln P(x) = - 0.25 beta \\sum_jk w_jk (x_j - x_k)^2
    Update step:
        -> beta \\sum_k w_jk (x_k - x_j)
    Stepsize:
        -> 2 beta \\sum_k w_jk
    """

    def __init__(self, prior_weight: float):
        super().__init__(prior_weight, 1.0)

    def add_update(self, image: ArrayLike, update: ArrayLike) -> None:
        """Compute update for a Markov prior with quadratic penalty.

        Args:
            image (ArrayLike): Image for which to compute the prior update.
            update (ArrayLike): Output, accumulated update for all priors.

        Returns:
            None: Nothing returned, use 'update' method to retrieve output.
        """
        for d in range(image.ndim):
            tmp = self._xp.roll(image, shift=-1, axis=d) - image
            update += self.prior_weight * self._zero_slice(tmp, d, -1)
            tmp = self._xp.roll(image, shift= 1, axis=d) - image
            update += self.prior_weight * self._zero_slice(tmp, d, 0)
        return None

    def cost(self, image: ArrayLike) -> float:
        """Calculate prior cost for the input image.

        Args:
            image (ArrayLike): Image for which to compute the cost function.

        Returns:
            float: Cost function value for the input image.
        """
        cost = self._xp.zeros_like(image)
        for d in range(image.ndim):
            tmp   = self._xp.roll(image, shift=-1, axis=d) - image
            tmp  *= tmp
            cost += self.prior_weight * self._zero_slice(tmp, d, -1)
            tmp   = self._xp.roll(image, shift= 1, axis=d) - image
            tmp  *= tmp
            cost += self.prior_weight * self._zero_slice(tmp, d, 0)
        return -0.25 * self._xp.sum(cost)


class HuberPrior(MarkovPrior):
    """Markov smoothing prior with Huber penalty.

    Mumcuoglu et al, Phys Med Biol 1996; 41: 1777-1807

    Penalty function:
        ln P(x) = - 0.25 beta ( \\sum_jk w_jk (x_j - x_k)^2 / (2 * delta) ) for |x_j - x_k| < delta
        ln P(x) = - 0.25 beta ( \\sum_jk w_jk |x_j - x_k|   - (delta / 2) ) for |x_j - x_k| > delta
    Update step:
        ->
    Stepsize:
        ->
    """

    def __init__(self, prior_weight: float, delta: float):
        super().__init__(prior_weight, delta)


class GemanMcClurePrior(MarkovPrior):
    """Markov smoothing prior with Geman-McClure penalty.

    Mumcuoglu et al, IEEE Trans Med Imaging 1994; 13: 687-701

    Penalty function:
        ln P(x) = - 0.25 beta \\sum_jk w_jk (x_j - x_k)^2 / ( delta^2 + (x_j - x_k)^2 )
    Update step:
        ->
    Stepsize:
        ->
    """

    def __init__(self, prior_weight: float, delta: float):
        super().__init__(prior_weight, delta)

__all__ = ['QuadraticPrior']
