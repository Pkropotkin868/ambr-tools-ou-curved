from array_api_compat import device
from numpy.typing import ArrayLike
from .prior import PriorMethod
from ambr import _to_numpy

class PostSmooth(PriorMethod):
    """Base class for post-smoothing prior update.

    """

    def __init__(self, prior_weight: float, *, update_span: int = 1, axis: tuple[int] = None):
        """Create post-smooting prior.

        Args:
            prior_weight (float): Prior update weight.
            update_span (int, optional): Skip updates. Defaults to 1.
        """
        super().__init__(prior_weight)
        self._axis = axis
        self._kernels = None
        self._convolve = None
        self._counter_iter = None

        # Set update schedule based on update_span
        # - positive span -> skip [span-1] calls between updates
        # - negative span -> [span] updates per function call
        self._iter = abs(update_span) if update_span < 0 else 1
        self._span = abs(update_span) if update_span > 0 else 1

    def set_volume(self, image: ArrayLike) -> None:
        """Initialize prior parameters that depend on input image properties other than pixel values."""
        super().set_volume(image)
        self._counter_iter = 0

        # Validate selected axis
        if self._axis is None:
            self._axis = range(image.ndim)
        if image.ndim < max(self._axis): 
            raise ValueError("Selected axis {} not compatible with image dimension of {}.".format(self._axis, image.ndim))

        # Generate convolution kernels
        # TODO: allow custom input
        kernel = self._xp.asarray([0.1,0.8,0.1], device=device(image), dtype=self._xp.float32)
        if image.ndim == 2:
            self._kernels = (kernel[:,None], kernel[None,:])
        elif image.ndim == 3:
            self._kernels = (kernel[:,None,None], kernel[None,:,None], kernel[None,None,:])
        elif image.ndim == 4:
            self._kernels = (kernel[:,None,None,None], kernel[None,:,None,None], kernel[None,None,:,None], kernel[None,None,None,:])
        else:
            raise UserWarning("Images with {} dimensions are not supported.".format(image.ndim))

        # Select convolution method depending on input type
        if self._xp.__name__.replace("array_api_compat.", "") in {"torch"}:
            if image.is_cuda:
                try:
                    from cupyx.scipy.ndimage import convolve
                    self._xp_conv = convolve
                    self._convolve = self._conv_torch_cuda
                except:
                    from scipy.ndimage import convolve
                    self._xp_conv = convolve
                    self._convolve = self._conv_scipy_to_numpy
            elif image.is_mps:
                from scipy.ndimage import convolve
                self._xp_conv = convolve
                self._convolve = self._conv_torch_mps
            else:
                from scipy.ndimage import convolve
                self._xp_conv = convolve
                self._convolve = self._conv_scipy
        elif self._xp.__name__.replace("array_api_compat.", "") in {"cupy"}:
            from cupyx.scipy.ndimage import convolve
            self._xp_conv = convolve
            self._convolve = self._conv_scipy
        elif self._xp.__name__.replace("array_api_compat.", "") in {"numpy"}:
            from scipy.ndimage import convolve
            self._xp_conv = convolve
            self._convolve = self._conv_scipy
        else:
            from scipy.ndimage import convolve
            self._xp_conv = convolve
            self._convolve = self._conv_scipy_to_numpy

        return None

    def _conv_scipy(self, image: ArrayLike, kernel: ArrayLike) -> ArrayLike:
        return self._xp_conv(image, kernel, mode='nearest')

    def _conv_scipy_to_numpy(self, image: ArrayLike, kernel: ArrayLike) -> ArrayLike:
        return self._xp.asarray(self._xp_conv(_to_numpy(image), _to_numpy(kernel), mode='nearest'), device=device(image))

    def _conv_torch_cuda(self, image: ArrayLike, kernel: ArrayLike) -> ArrayLike:
        from array_api_compat import cupy
        return self._xp.asarray(self._xp_conv(cupy.asarray(image), cupy.asarray(kernel), mode='nearest'))

    def _conv_torch_mps(self, image: ArrayLike, kernel: ArrayLike) -> ArrayLike:
        return self._xp.asarray(self._xp_conv(image.cpu(), kernel.cpu(), mode='nearest'), device=device(image))

    def add_update(self, image: ArrayLike, update: ArrayLike) -> None:
        return None

    @property
    def stepsize(self) -> ArrayLike:
        return self._ZERO

    def apply_update(self, image: ArrayLike, recip_stepsize: ArrayLike) -> ArrayLike:

        # Check if any updates need to be applied this iteration
        if self._counter_iter % self._span == 0:
            self._counter_iter += 1
        else:
            self._counter_iter += 1
            return image

        for n in range(self._iter):
            for a in self._axis:
                image = self._convolve(image, self._kernels[a])

        return image

__all__ = ['PostSmooth']
