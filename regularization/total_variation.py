import os, math
from array_api_compat import array_namespace
from numpy.typing import ArrayLike
from ambr import _compute_path, _to_numpy
from .prior import PriorMethod

class TotalVariationPrior(PriorMethod):
    """Base class for total variation smoothing priors.

    This class implements the GP and FGP algorithms by Beck & Teboulle, 
    Fast Gradient-Based Algorithms for Constrained Total Variation Image Denoising and Deblurring Problems. 
    IEEE Trans Image Process 18, 2419-2434 (2009). https://ieeexplore.ieee.org/document/5173518
    """

    def __init__(self, prior_weight: float, momentum: bool, iterations: int):
        super().__init__(prior_weight)
        self._fast = momentum
        self._iter = iterations
        self._momentum = None

        # Variables for GPU call
        self._dedicated_cuda = False

        self._cu_fgp_step1 = None
        self._cu_fgp_step2 = None

        self._cu_block = None
        self._cu_grid  = None

        self._a0 = None
        self._b0 = None
        self._c0 = None
        self._a1 = None
        self._b1 = None
        self._c1 = None
        self._p0 = None
        self._q0 = None
        self._r0 = None
        self._p1 = None
        self._q1 = None
        self._r1 = None

        self._w = None
        self._x = None
        self._y = None
        self._z = None

    def set_volume(self, image: ArrayLike):
        """Initialize prior parameters that depend on input image properties other than pixel values.

        Args:
            image (ArrayLike): Input image with all properties matching the reconstruction volume for which the prior will be used.

        Returns:
            None: Nothing returned after initialization of all priors in list.
        """
        super().set_volume(image)
        if image.ndim != 3: raise ValueError
        if self._fast:
            # Precalculate momentum
            t = [self._ONE]
            self._momentum = [self._ZERO]
            for n in range(self._iter):
                t.append((self._ONE + self._xp.sqrt(4*t[n]*t[n] + 1))/2)
            for n in range(self._iter-1):
                self._momentum.append(self._xp.asarray((t[n+1]-self._ONE)/t[n+2]))
        return None

    def add_update(self, image: ArrayLike, update: ArrayLike) -> None:
        return None

    def apply_update(self, image: ArrayLike, stepsize_bound: ArrayLike, *, _alpha: float = 1) -> ArrayLike:
        # Precalculate stepsize & inverse
        stepsize_bound  = self._xp.minimum(stepsize_bound, self._ONE)
        inverse_step    = self._ONE / stepsize_bound
        inverse_step   *= self.prior_weight * _alpha/(4*image.ndim)
        stepsize_bound *= self.prior_weight * _alpha
        # Pass optimization to GP or FGP algorithm
        if self._fast:
            if self._dedicated_cuda:
                return self._fgp_cuda(image, stepsize_bound, inverse_step)
            else:
                return self._fgp(image, stepsize_bound, inverse_step)
        else:
            # factor 1.95 from Chambolle (2005)  https://doi.org/10.1007/11585978_10
            inverse_step *= self._xp.asarray(1.95, dtype=self._xp.float32)
            return self._gp(image, stepsize_bound, inverse_step)

    def _gp(self, image: ArrayLike, stepsize_bound: ArrayLike, inv_step: ArrayLike) -> ArrayLike:
        """Implementation of the GP algorithm by Beck & Teboulle.
        """
        # Iteration 1:
        # (avoiding null-operations)
        a = self._xp.zeros_like(image)
        b = self._xp.zeros_like(image)
        c = self._xp.zeros_like(image)
        a[:-1,:,:] = inv_step[:-1,:,:] * (image[:-1,:,:] - image[1:,:,:])
        b[:,:-1,:] = inv_step[:,:-1,:] * (image[:,:-1,:] - image[:,1:,:])
        c[:,:,:-1] = inv_step[:,:,:-1] * (image[:,:,:-1] - image[:,:,1:])

        a, b, c = self._Pp(a, b, c)

        # Iteration 2+:
        for i in range(self._iter-1):
            x = image - stepsize_bound * self._L(a,b,c)

            a[:-1,:,:] += inv_step[:-1,:,:] * (x[:-1,:,:] - x[1:,:,:])
            b[:,:-1,:] += inv_step[:,:-1,:] * (x[:,:-1,:] - x[:,1:,:])
            c[:,:,:-1] += inv_step[:,:,:-1] * (x[:,:,:-1] - x[:,:,1:])

            a, b, c = self._Pp(a, b, c)

        return image - stepsize_bound * self._L(a,b,c)

    def _fgp(self, image: ArrayLike, stepsize_bound: ArrayLike, inv_step: ArrayLike) -> ArrayLike:
        """Implementation of the FGP algorithm by Beck & Teboulle.
        """
        # Iteration 1a:
        # (avoiding null-operations)
        a1 = self._xp.zeros_like(image)
        b1 = self._xp.zeros_like(image)
        c1 = self._xp.zeros_like(image)
        a1[:-1,:,:] = inv_step[:-1,:,:] * (image[:-1,:,:] - image[1:,:,:])
        b1[:,:-1,:] = inv_step[:,:-1,:] * (image[:,:-1,:] - image[:,1:,:])
        c1[:,:,:-1] = inv_step[:,:,:-1] * (image[:,:,:-1] - image[:,:,1:])

        a1, b1, c1 = self._Pp(a1, b1, c1)
        a0, b0, c0 = self._ZERO, self._ZERO, self._ZERO

        # Iteration 2+:
        for i in range(self._iter-1):

            # Momentum from previous step
            r = a1 + self._momentum[i] * (a1 - a0)
            s = b1 + self._momentum[i] * (b1 - b0)
            t = c1 + self._momentum[i] * (c1 - c0)

            # Gradient projection
            x = image - stepsize_bound * self._L(r,s,t)

            r[:-1,:,:] += inv_step[:-1,:,:] * (x[:-1,:,:] - x[1:,:,:])
            s[:,:-1,:] += inv_step[:,:-1,:] * (x[:,:-1,:] - x[:,1:,:])
            t[:,:,:-1] += inv_step[:,:,:-1] * (x[:,:,:-1] - x[:,:,1:])

            a0, b0, c0 = a1, b1, c1
            a1, b1, c1 = self._Pp(r, s, t)

        return image - stepsize_bound * self._L(a1,b1,c1)

    def _L(self, a: ArrayLike, b: ArrayLike, c: ArrayLike) -> ArrayLike:
        x = self._xp.zeros_like(a)
        x[1:,:,:] += a[1:,:,:] - a[:-1,:,:]
        x[:,1:,:] += b[:,1:,:] - b[:,:-1,:]
        x[:,:,1:] += c[:,:,1:] - c[:,:,:-1]
        return x

    def _fgp_cuda(self, image: ArrayLike, stepsize_bound: ArrayLike, inv_step: ArrayLike) -> ArrayLike:
        """Implementation of the FGP algorithm by Beck & Teboulle.
        """
        arg0 = (image, inv_step, self._p0, self._q0, self._r0, self._a0, self._b0, self._c0, self._x, self._y, self._z)
        arg1 = (image, stepsize_bound, inv_step, self._p0, self._q0, self._r0, self._p1, self._q1, self._r1,
                self._a0, self._b0, self._c0, self._a1, self._b1, self._c1, self._x, self._y, self._z)
        arg2 = (image, stepsize_bound, inv_step, self._p1, self._q1, self._r1, self._p0, self._q0, self._r0,
                self._a1, self._b1, self._c1, self._a0, self._b0, self._c0, self._x, self._y, self._z)

        self._cu_fgp_initialize(self._cu_grid, self._cu_block, arg0)
        for i in range(round(0.5*(self._iter-2))):
            self._cu_fgp_iterate(self._cu_grid, self._cu_block, (_to_numpy(self._momentum[2*i+1]),) + arg1)
            self._cu_fgp_iterate(self._cu_grid, self._cu_block, (_to_numpy(self._momentum[2*i+2]),) + arg2)
        self._cu_fgp_iterate(self._cu_grid, self._cu_block, (_to_numpy(self._momentum[self._iter-1]),) + arg1)

        return image - stepsize_bound * self._L(self._a1, self._b1, self._c1)

    @property
    def stepsize(self) -> ArrayLike:
        return self._ZERO


class TVL1Prior(TotalVariationPrior):
    """Total variation smoothing prior with L1 penalty.

    See base class for more information.
    """

    def __init__(self, prior_weight: float, *, momentum: bool = False, iterations: int = 10):
        super().__init__(prior_weight, momentum, iterations)

    def set_volume(self, image: ArrayLike):
        """Initialize prior parameters that depend on input image properties other than pixel values.

        Args:
            image (ArrayLike): Input image with all properties matching the reconstruction volume for which the prior will be used.

        Returns:
            None: Nothing returned after initialization of all priors in list.
        """
        super().set_volume(image)
        if self._fast and array_namespace(image).__name__ in {"cupy", "array_api_compat.cupy"}:
            import cupy

            # Compile CUDA kernels
            with open(os.path.join(_compute_path, "prior_tvl1.cu"), 'r', encoding='utf-8') as kernel_source:
                module = cupy.RawModule(code = kernel_source.read(), options=("-I"+_compute_path,))

            self._cu_fgp_initialize = module.get_function('fgp_initialize')
            self._cu_fgp_iterate    = module.get_function('fgp_iterate')

            # Initialize variables
            self._a0 = cupy.zeros_like(image)
            self._b0 = cupy.zeros_like(image)
            self._c0 = cupy.zeros_like(image)
            self._a1 = cupy.zeros_like(image)
            self._b1 = cupy.zeros_like(image)
            self._c1 = cupy.zeros_like(image)
            self._p0 = cupy.zeros_like(image)
            self._q0 = cupy.zeros_like(image)
            self._r0 = cupy.zeros_like(image)
            self._p1 = cupy.zeros_like(image)
            self._q1 = cupy.zeros_like(image)
            self._r1 = cupy.zeros_like(image)
            self._w  = cupy.zeros_like(image)

            # Set block / grid sizes
            self._x = cupy.int32(image.shape[0])
            self._y = cupy.int32(image.shape[1])
            self._z = cupy.int32(image.shape[2])

            blockx =  8
            blocky =  8
            blockz =  8
            ngridx = math.ceil(image.shape[0] / blockx)
            ngridy = math.ceil(image.shape[1] / blocky)
            ngridz = math.ceil(image.shape[2] / blockz)
            self._cu_block = (blockz, blocky, blockx)
            self._cu_grid  = (ngridz, ngridy, ngridx)

            # Set on/off switch for kernel call
            self._dedicated_cuda = True
        else:
            self._dedicated_cuda = False

    def _Pp(self, a: ArrayLike, b: ArrayLike, c: ArrayLike) -> tuple[ArrayLike]:
        """Gradient projection for the L1 dual problem.

        This step is the only difference between the L1 and L2 regularization methods.
        More information: https://ieeexplore.ieee.org/document/5173518

        Args:
            a, b, c (ArrayLike): Gradients in x, y, z directions.

        Returns:
            a, b, c (ArrayLike): Projected gradients.
        """
        a /= self._xp.maximum(self._xp.abs(a), self._ONE)
        b /= self._xp.maximum(self._xp.abs(b), self._ONE)
        c /= self._xp.maximum(self._xp.abs(c), self._ONE)
        return a, b, c

    def cost(self, image: ArrayLike) -> float:
        """Calculate prior cost for the input image.

        Args:
            image (ArrayLike): Image for which to compute the cost function.

        Returns:
            float: Cost function value for the input image.
        """
        cost = self._xp.zeros_like(image)
        for d in range(image.ndim):
            cost += self._xp.abs(self._xp.roll(image, shift=-1, axis=d) - image)
        return self._xp.sum(cost)


class TVL2Prior(TotalVariationPrior):
    """Total variation smoothing prior with L2 penalty.

    See base class for more information.
    """

    def __init__(self, prior_weight: float, *, momentum: bool = False, iterations: int = 10):
        super().__init__(prior_weight, momentum, iterations)

    def _Pp(self, a: ArrayLike, b: ArrayLike, c: ArrayLike) -> tuple[ArrayLike]:
        """Gradient projection for the L2 dual problem.

        This step is the only difference between the L1 and L2 regularization methods.
        More information: https://ieeexplore.ieee.org/document/5173518

        WARNING: this implementation does not process image edges correctly

        Args:
            a, b, c (ArrayLike): Gradients in x, y, z directions.

        Returns:
            a, b, c (ArrayLike): Projected gradients.
        """
        n = self._xp.sqrt(self._xp.square(a) + self._xp.square(b) + self._xp.square(c))
        n = self._xp.maximum(n, self._ONE)
        n = self._ONE / n
        a *= n
        b *= n
        c *= n
        return a, b, c

    def cost(self, image: ArrayLike) -> float:
        """Calculate prior cost for the input image.

        Args:
            image (ArrayLike): Image for which to compute the cost function.

        Returns:
            float: Cost function value for the input image.
        """
        cost = self._xp.zeros_like(image)
        for d in range(image.ndim):
            cost += self._xp.square(self._xp.roll(image, shift=-1, axis=d) - image)
        return self._xp.sum(self._xp.sqrt(cost))

__all__ = ['TVL1Prior', 'TVL2Prior']
