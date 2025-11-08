from array_api_compat import array_namespace, device, size
from numpy.typing import ArrayLike
from typing import Union
from .prior import PriorMethod
from ambr import Geometry3D, _to_numpy
import numpy as np

class Accretion(PriorMethod):
    """Base class for accretion update.

    Choose a number of iterations that is a multiple of the number of voxels in the breast.

    Specification on how the breast and sources are thought to be postioned:
    """

    def __init__(self, prior_weight: float, geometry: Geometry3D, batches: Union[int, ArrayLike], /, 
                 accretion_range: float = 1.0, update_span: int = 1, force: str = "constant"):
        """Create accretion prior.

        Needs either number of batches, or a batch array as input. When an array is given, 
        it should either assing consecutive integer values to all voxels to indicate which 
        batch they belong to, with voxels in batch 0 never receiving updates, or it should 
        contain only two values (0,N) with which to create N batches in the non-zero area.

        Args:
            prior_weight (float): Prior update weight.
            geometry (Geometry3D): Scan geometry, used to set accretion direction.
            batches (int | ArrayLike): Number of batches or array of batches. 
            accretion_range (float, optional): Accretion range in cm. Defaults to 1.0.
            update_span (int, optional): Skip or apply multiple updates. Defaults to 1.
            force (str, optional): Accretion force. Defaults to "constant".
        """
        super().__init__(prior_weight)
        self._geometry = geometry
        self._batches = batches
        self._range = accretion_range
        self._counter_iter = None
        self._batch_index = None
        self._batch_max = None
        self._source = None

        # Set update schedule based on update_span
        # - positive span -> skip [span-1] calls between updates
        # - negative span -> [span] updates per function call
        self._iter = abs(update_span) if update_span < 0 else 1
        self._span = abs(update_span) if update_span > 0 else 1

        # Input sanity check for number of voxels in geometry and number of batches
        self._nvox = geometry.volume_size[0] * geometry.volume_size[1] * geometry.volume_size[2]
        if type(batches) == int:
            assert batches < self._nvox
            self._batch_max = batches + 0
        else:
            xp = array_namespace(batches)
            assert xp.size(batches) == self._nvox
            self._batch_max = xp.max(batches)
            assert self._batch_max  <  self._nvox

    def set_volume(self, image: ArrayLike) -> None:
        """Initialize prior parameters that depend on input image properties other than pixel values."""
        super().set_volume(image)
        # Set counters
        self._counter_iter = 0
        self._batch_index = 0
        self._SMALL = self._xp.asarray(self._xp.finfo(self._xp.float32).eps, device=device(image), dtype=self._xp.float32)

        # Create array with source positions
        sources = np.zeros((3,self._geometry.number_of_angles), dtype=np.float32)
        for idx, pm in enumerate(self._geometry._projm):
            sources[:,idx] = pm["source"]

        # Move geometric data to correct device
        self._source  = self._xp.asarray(sources, dtype=self._xp.float32, device=device(image))
        self._voxsize = self._xp.asarray(self._geometry._voxsize[:,None], dtype=self._xp.float32, device=device(image))
        self._vox_off = self._xp.asarray(self._geometry._vox_off[:,None], dtype=self._xp.float32, device=device(image))
        self._volsize = self._xp.asarray(self._geometry.volume_size, dtype=self._xp.int64, device=device(image))[:,None]

        # Generate batch index array
        if type(self._batches) == int:
            self._batches = self._xp.ones(self._geometry.volume_size, dtype=self._xp.int16, device=device(image))
            self._generate_batches(self._batches, self._batch_max)
        else:
            self._batches = self._xp.asarray(_to_numpy(self._batches).__array__(), device=device(image))
            values = self._xp.sort(self._xp.unique_values(self._batches))

            if size(values) == 1:
                # Neither mask nor valid index array
                raise ValueError("Batch index array only contains a single batch")

            if size(values) == 2:
                # Should be mask with values[0] = 0 and values[1] = N
                if values[0] != 0:
                    raise ValueError("Mask array has no zero-valued voxels.")
                if values[1] != self._batch_max:
                    raise ValueError("Mask array non-zero values not valid.")
                self._batches //= self._batch_max
                self._generate_batches(self._batches, self._batch_max)

            if size(values) > 2:
                if values[0] < 0:
                    raise ValueError("Batch index array cannot have negative values.")
                if values[0] > 1:
                    raise ValueError("Batch index array must start at 0 or 1.")
                if values[0] == 0 and size(values) != self._batch_max+1:
                    raise ValueError("Batch index array must contain all indices up to self._batch_max.")
                if values[0] == 1 and size(values) != self._batch_max:
                    raise ValueError("Batch index array must contain all indices up to self._batch_max.")
                # self._batches is valid, so no modifications necessary

        return None

    def _generate_batches(self, batches: ArrayLike, number_of_batches: int) -> None:
        tmp = self._rng_int(self._geometry.volume_size, 1, number_of_batches+1)
        batches *= self._xp.asarray(tmp, device=device(batches))
        return None

    def _rng_int(self, shape: tuple, min_val: np.int16, max_val: np.int16) -> ArrayLike:
        rng = np.random.default_rng()
        return self._xp.asarray(rng.integers(min_val, max_val, shape, dtype=np.int32))

    def _rng_step(self, shape: tuple) -> ArrayLike:
        rng = np.random.default_rng()
        return rng.uniform(size=shape)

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
            # 1. Set voxel batch to update
            if self._batch_index % self._batch_max == 0:
                self._batch_index = 1
            else:
                self._batch_index += 1

            # 2. Get start locations for current voxel batch
            idx, idy, idz = self._xp.nonzero(self._batches == self._batch_index)
            batch_id0 = self._xp.stack((idx,idy,idz))
            batch_cor = (self._xp.astype(batch_id0, self._xp.float32) + 0.5) * self._voxsize + self._vox_off

            # 3. Get random step direction
            source_rng = self._rng_int((batch_cor.shape[1],), 0, self._geometry.number_of_angles)
            step = self._source[:,source_rng] - batch_cor
            norm = self._xp.sqrt(self._xp.sum(step*step, axis=0, dtype=self._xp.float32))
            step /= norm
            step = self._xp.where(step < self._SMALL, self._SMALL, step)

            # 4. Get step limits range (limited by volume, accretion_range)

            # TODO: find stepsize limits in each direction:
            # geometry: distance to intersection between plane and line along that line -> 6 checks, 2 per dimension
            # -> calculate 6 intersections in form of p0 + t0*direction -> 
            # select smallest t0 in positive and negative directions, or accretion_range, whichever is smaller
            # endpoint = min_pos + t * (max_pos-min_pos) with t uniform in [0,1)

            # find all the parameters s:
            s_planes1 = (self._vox_off - batch_cor) / step
            s_planes2 = ((self._volsize - 0.1) * self._voxsize + self._vox_off - batch_cor) / step

            stack_s = self._xp.sort(self._xp.stack((-self._range * self._xp.ones_like(s_planes1[0]), self._range * self._xp.ones_like(s_planes1[0]),
                                                     s_planes1[0], s_planes1[1], s_planes1[2], s_planes2[0], s_planes2[1], s_planes2[2]), axis=0), axis=0)

            min_pos = batch_cor + self._xp.max(stack_s[0:4], axis=0) * step
            max_pos = batch_cor + self._xp.min(stack_s[4:8], axis=0) * step

            t = self._xp.asarray(self._rng_step(source_rng.shape), dtype=self._xp.float32, device=device(image))
            batch_cor = min_pos + t * (max_pos - min_pos)

            # 5. Find index of interacting point

            batch_cor -= self._vox_off
            batch_cor /= self._voxsize
            batch_id1  = self._xp.astype(self._xp.floor(batch_cor), self._xp.int64)

            # 6. Calculate update based on voxel values
            image = self._xp.reshape(image, (2,self._nvox))
            batch_id0_flat = batch_id0[0] * (self._volsize[1] * self._volsize[2]) + batch_id0[1] * self._volsize[2] + batch_id0[2]
            batch_id1_flat = batch_id1[0] * (self._volsize[1] * self._volsize[2]) + batch_id1[1] * self._volsize[2] + batch_id1[2]

            idx_high = self._xp.where(image[1, batch_id0_flat] >= image[1, batch_id1_flat], batch_id0_flat, batch_id1_flat)
            idx_low = self._xp.where(idx_high == batch_id1_flat, batch_id0_flat, batch_id1_flat)

            val0_high = image[0,idx_low]
            val0_low  = image[0,idx_high]
            val1_high = image[1,idx_high]
            val1_low  = image[1,idx_low]

            delta0 = (val0_high - 1) * val0_low * self.prior_weight
            delta1 = (1 - val1_high) * val1_low * self.prior_weight

            # 7. Set invalid updates to 0 (<0, >1, outside mask)
            delta0 = self._xp.where(val0_low  < self._ZERO, self._ZERO, delta0)
            delta0 = self._xp.where(val0_low  > self._ONE,  self._ZERO, delta0)
            delta0 = self._xp.where(val0_high < self._ZERO, self._ZERO, delta0)
            delta0 = self._xp.where(val0_high > self._ONE,  self._ZERO, delta0)
            delta1 = self._xp.where(delta1    < self._ZERO, self._ZERO, delta1)
            delta1 = self._xp.where(val1_high > self._ONE,  self._ZERO, delta1)

            # 8. check mask for secondaries
            self._batches = self._xp.reshape(self._batches, (self._nvox,))
            delta0 = self._xp.where(self._batches[idx_low]  < self._ONE, self._ZERO, delta0)
            delta0 = self._xp.where(self._batches[idx_high] < self._ONE, self._ZERO, delta0)
            delta1 = self._xp.where(self._batches[idx_low]  < self._ONE, self._ZERO, delta1)
            delta1 = self._xp.where(self._batches[idx_high] < self._ONE, self._ZERO, delta1)
            self._batches = self._xp.reshape(self._batches, recip_stepsize[0].shape)

            # 9. Apply updates to input image
            deltas = self._xp.stack((delta0, delta1))
            reshape_recip_stepsize = self._xp.reshape(recip_stepsize, (2,self._nvox))

            image[:, idx_high] += deltas * reshape_recip_stepsize[:,idx_high]
            image[:, idx_low]  -= deltas * reshape_recip_stepsize[:,idx_low]
            image = self._xp.reshape(image, recip_stepsize.shape)

        return image

__all__ = ['Accretion']
