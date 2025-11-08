from array_api_compat import array_namespace, device
from numpy.typing import ArrayLike

class PriorMethod:
    """Base class for reconstruction prior methods.
    """

    def __init__(self, prior_weight: float):
        self._beta = prior_weight
        self._step = None
        self._xp = None

    def set_volume(self, image: ArrayLike) -> None:
        """Initialize prior parameters that depend on input image properties other than pixel values.

        Args:
            image (ArrayLike): Input image with all properties matching the reconstruction volume for which the prior will be used.

        Returns:
            None: Nothing returned after initialization of all priors in list.
        """
        self._xp = array_namespace(image)
        self._ZERO = self._xp.asarray(0.0, device=device(image), dtype=self._xp.float32)
        self._ONE  = self._xp.asarray(1.0, device=device(image), dtype=self._xp.float32)
        return None

    def add_update(self, image: ArrayLike, update: ArrayLike) -> None:
        """Method prototype for calculating the prior update for the input image.

        Args:
            image (ArrayLike): Image for which to compute the prior update.
            update (ArrayLike): Output, accumulated update for all priors.

        Raises:
            NotImplementedError: Method prototype should be overwritten in each prior class.
        """
        raise NotImplementedError
    
    def apply_update(self, image: ArrayLike, recip_stepsize: ArrayLike) -> ArrayLike:
        """Method prototype for applying the joint prior update on the input image.

        Args:
            image (ArrayLike): Image to update with the joint prior optimization.
            recip_stepsize (ArrayLike): Reciprocal stepsize used for reconstruction update.

        Returns:
            (ArrayLike): Image after prior update has been applied.

        Raises:
            NotImplementedError: Method prototype should be overwritten in each prior class.
        """
        raise NotImplementedError

    def cost(self, image: ArrayLike) -> float:
        """Method prototype for evaluating the prior cost function for the input image.

        Args:
            image (ArrayLike): Image for which to compute the cost function.

        Returns:
            float: Cost function value for the input image.

        Raises:
            NotImplementedError: Method prototype should be overwritten in each prior class.
        """
        raise NotImplementedError

    @property
    def prior_weight(self) -> float:
        """Returns weight factor (float) assinged to this prior.
        """        
        return self._beta


class PriorSequence:
    """Base class for sequence of reconstruction priors.
    """

    def __init__(self, prior_list: list[PriorMethod]):
        self._update = None
        self._stepsize = None
        self._prior_list = prior_list

    def set_volume(self, image: ArrayLike) -> None:
        """Initialize prior parameters that depend on input image properties other than pixel values.

        Args:
            image (ArrayLike): Input image with all properties matching the reconstruction volume for which the prior will be used.

        Returns:
            None: Nothing returned after initialization of all priors in list.
        """
        xp = array_namespace(image)
        self._update = xp.zeros_like(image)
        self._stepsize = xp.asarray(0.0, dtype=xp.float32, device=device(image))
        for prior in self._prior_list:
            prior.set_volume(image)
            self._stepsize += prior.stepsize
        return None

    def compute(self, image: ArrayLike) -> None:
        """Compute cummulative update and stepsize for all priors in list.

        Args:
            image (ArrayLike): Image for which to compute the prior update.

        Returns:
            None: Nothing returned, use 'update' method to retrieve output.
        """
        self._update *= 0
        for prior in self._prior_list:
            prior.add_update(image, self._update)
        return None

    def apply(self, image: ArrayLike, recip_stepsize: ArrayLike) -> ArrayLike:
        """Apply cummulative joint updates for all priors in list.

        Args:
            image (ArrayLike): Image to update with the joint prior optimization.
            recip_stepsize (ArrayLike): Reciprocal stepsize used for reconstruction update.

        Returns:
            (ArrayLike): Image after prior update has been applied.
        """
        for prior in self._prior_list:
            image = prior.apply_update(image, recip_stepsize)
        return image

    def cost(self, image: ArrayLike) -> float:
        """Calculate sum of costs for all priors in list for the input image.

        Args:
            image (ArrayLike): Image for which to compute the cost function.

        Returns:
            float: Summed cost of input image for all priors.
        """
        cost = 0.0
        for prior in self._prior_list:
            cost += prior.cost(image)
        return cost

    @property
    def update(self) -> ArrayLike:
        """Returns update step calculated in 'compute' method.
        """
        return self._update

    @property
    def stepsize(self) -> ArrayLike:
        """Returns stepsize calculated in 'compute' method.
        """
        return self._stepsize

__all__ = ['PriorMethod', 'PriorSequence']
