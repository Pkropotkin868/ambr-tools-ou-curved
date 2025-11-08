from numpy.typing import ArrayLike
from array_api_compat import array_namespace, numpy as np
from einops import reduce
from .geometry_3d import Geometry3D
from ambr import _to_numpy

class MotionVectorField:
    """Base system motion description for simulation and reconstruction.

    Fixed image: projections based on corrected reconstruction
    Moved image: original projections of moving object

    Forward motion: vector from moved position to fixed position, used for projection
    Inverse motion: vector from fixed position to moved position, used for backprojection
    """

    def __init__(self, geometry: Geometry3D, grid_step: float, time_step: float,
                 grid_interpolation: str = "linear", time_interpolation: str = None):
        self._geometry = geometry
        self._grid_interp = grid_interpolation
        self._time_interp = time_interpolation
        self._xp = None

        if grid_interpolation == "spline" or time_interpolation == "spline":
            from ambr import HAS_CUPY
            if not HAS_CUPY: raise ValueError("Spline interpolation requires cupy array library")

        # Generate spline field parameters based on input geometry
        vol_dx = np.asarray(geometry.volume_size) * np.asarray(geometry.voxel_size)
        vol_x0 = np.asarray(geometry.volume_offset)
        nodes = np.ceil(vol_dx / grid_step) + 3
        extra = (nodes-1) * grid_step - vol_dx
        start = vol_x0 - extra / 2

        self._grid_size = np.asarray(nodes, dtype=np.int32)
        self._grid_step = np.repeat(np.float32(grid_step), 3)
        self._grid_off  = np.asarray(start,dtype=np.float32)

        # Generate coordinate grid of control points
        ax = self.grid_start[0] + self.grid_step[0] * np.arange(self.grid_size[0])
        ay = self.grid_start[1] + self.grid_step[1] * np.arange(self.grid_size[1])
        az = self.grid_start[2] + self.grid_step[2] * np.arange(self.grid_size[2])
        self._mvf_axis = (ax,ay,az)

        self._mvf_nodes  = np.mgrid[0:nodes[0], 0:nodes[1], 0:nodes[2]]
        self._mvf_nodes *= grid_step
        self._mvf_nodes += start[:,None,None,None]
        self._mvf_nodes  = np.transpose(self._mvf_nodes, (1,2,3,0)) # (3,nx,ny,nz), needs (nx,ny,nz,3)

        if time_step is None:
            self._time_size = geometry.number_of_angles
        else:
            raise NotImplementedError

        # Generate empty field
        self._grid_dim = np.array([nodes[0],nodes[1],self._time_size,nodes[2],4], dtype=np.int32)
        self._forward = np.zeros(self._grid_dim, dtype=np.float32)
        self._inverse = np.zeros(self._grid_dim, dtype=np.float32)

        # Precalculate geometric parameters for sparsification
        self._gaussian_fwhm = None
        self._voxel_centers = None
        self._voxel_pooling = None
        self._update_geometry(geometry)

    def _update_geometry(self, geometry: Geometry3D) -> None:
        """Precalculate geometric parameters for sparsification"""

        # Set pooling to approximately ~3 voxels per grid node
        sampling_density = self.grid_step / geometry.voxel_size
        px = self._pow2_gt(sampling_density[0]/2)
        py = self._pow2_gt(sampling_density[1]/2)
        pz = self._pow2_gt(sampling_density[2]/2)
        self._voxel_pooling = (px,py,pz)

        # List of voxel center coordinates after pooling
        cx = geometry.volume_offset[0] + px * geometry.voxel_size[0] * (0.5 + np.arange(geometry.volume_size[0]/px))
        cy = geometry.volume_offset[1] + py * geometry.voxel_size[1] * (0.5 + np.arange(geometry.volume_size[1]/py))
        cz = geometry.volume_offset[2] + pz * geometry.voxel_size[2] * (0.5 + np.arange(geometry.volume_size[2]/pz))
        self._voxel_centers = (cx,cy,cz)

        # Set FWHM of Gaussian smoothing to grid step size
        dx, dy, dz = geometry.voxel_size
        wx = self.grid_step[0] / (dx * px)
        wy = self.grid_step[1] / (dy * py)
        wz = self.grid_step[2] / (dz * pz)
        self._gaussian_fwhm = (wx,wy,wz)

        return None

    def _pow2_gt(self, x: float) -> int:
        """Return smallest power of 2 greater than the input."""
        base = 2
        for n in range(1,32):
            if base > x: return n
            base *= 2
        return ValueError

    def set_namespace(self, image: ArrayLike) -> None:
        self._xp = array_namespace(image)
        self._forward = self._xp.asarray(_to_numpy(self._forward))
        self._inverse = self._xp.asarray(_to_numpy(self._inverse))

        if self._xp.__name__ in {"cupy", "array_api_compat.cupy"}:
            from cupy import asarray as convert_array
            from cupyx.scipy.ndimage import gaussian_filter
            from cupyx.scipy.interpolate import RegularGridInterpolator
        elif self._xp.__name__ in {"torch", "array_api_compat.torch"} and image.is_cuda:
            from cupy import asarray as convert_array
            from cupyx.scipy.ndimage import gaussian_filter
            from cupyx.scipy.interpolate import RegularGridInterpolator
        else:
            from ambr import _to_numpy as convert_array
            from scipy.ndimage import gaussian_filter
            from scipy.interpolate import RegularGridInterpolator
        self.convert_array = convert_array
        self.gaussian_filter = gaussian_filter
        self.RegularGridInterpolator = RegularGridInterpolator

        return None

    def update(self, u: list[ArrayLike], geometry: Geometry3D, batch: slice) -> list[int]:
        """Update the motion vector field with the given update at the given timepoint

        Vercauteren et al., "Diffeomorphic demons: Efficient non-parametric image registration,"
        NeuroImage 45, S61-S72 (2009), https://doi.org/10.1016/j.neuroimage.2008.10.040

        > In Arsigny et al. (2006) the authors proposed a practical approximation of such a Lie group structure on 
        > diffeomorphisms by using stationary speed vector fields only. This has the significant advantage of yielding 
        > very fast computations of exponentials. It becomes indeed possible to use the scaling and squaring method 
        > and compute the exponential with just a few compositions of spatial transformations.

        Arsigny et al., "A log-Euclidean framework for statistics on diffeomorphisms", https://doi.org/10.1007/11866565_113

        Args:
            u (list[ArrayLike]): Update step in (x,y,z) directions.
            geometry (Geometry3D): Description of the acquisition geometry.
            batch (slice): Slice listing the projection where to apply the update.

        Returns:
            list[int]: List of views affected by applying the update. (Use subsets instead?)
        """
        # 1. Sparsify update step
        dx, dy, dz = self._sparsify(u)

        # 2. Apply composite update
        # --> sample MVF @ (dx,dy,dz), add dx, dy, dz
        fwd = self.convert_array(self._forward[:,:,batch,:,:])
        xfwd = self.RegularGridInterpolator(self._mvf_axis, fwd[:,:,0,:,0], bounds_error=False, fill_value=0)
        yfwd = self.RegularGridInterpolator(self._mvf_axis, fwd[:,:,0,:,1], bounds_error=False, fill_value=0)
        zfwd = self.RegularGridInterpolator(self._mvf_axis, fwd[:,:,0,:,2], bounds_error=False, fill_value=0)

        inv = self.convert_array(self._inverse[:,:,batch,:,:])
        xinv = self.RegularGridInterpolator(self._mvf_axis, inv[:,:,0,:,0], bounds_error=False, fill_value=0)
        yinv = self.RegularGridInterpolator(self._mvf_axis, inv[:,:,0,:,1], bounds_error=False, fill_value=0)
        zinv = self.RegularGridInterpolator(self._mvf_axis, inv[:,:,0,:,2], bounds_error=False, fill_value=0)

        sample = self.convert_array(self._mvf_nodes)
        sample[...,0] += dx
        sample[...,1] += dy
        sample[...,2] += dz

        self._forward[:,:,batch,:,0] = self._xp.asarray(xfwd(sample) + dx)[...,None,:]
        self._forward[:,:,batch,:,1] = self._xp.asarray(yfwd(sample) + dy)[...,None,:]
        self._forward[:,:,batch,:,2] = self._xp.asarray(zfwd(sample) + dz)[...,None,:]

        sample = self.convert_array(self._mvf_nodes)
        sample[...,0] -= dx
        sample[...,1] -= dy
        sample[...,2] -= dz

        self._inverse[:,:,batch,:,0] = self._xp.asarray(xinv(sample) - dx)[...,None,:]
        self._inverse[:,:,batch,:,1] = self._xp.asarray(yinv(sample) - dy)[...,None,:]
        self._inverse[:,:,batch,:,2] = self._xp.asarray(zinv(sample) - dz)[...,None,:]

        # 3. Generate list of affected views 
        # (for current implementation withough temporal interpolation this is always only the input batch)
        return (batch,)

    def _sparsify(self, x: list[ArrayLike]) -> list[ArrayLike]:
        """Reduce dense update field to updates at MVF nodes"""

        # 1. Perform mean pooling to accelerate resampling
        px, py, pz = self._voxel_pooling
        ux = reduce(x[0], '(x1 x2) (y1 y2) (z1 z2) -> x1 y1 z1', 'mean', x2=px, y2=py, z2=pz)
        uy = reduce(x[1], '(x1 x2) (y1 y2) (z1 z2) -> x1 y1 z1', 'mean', x2=px, y2=py, z2=pz)
        uz = reduce(x[2], '(x1 x2) (y1 y2) (z1 z2) -> x1 y1 z1', 'mean', x2=px, y2=py, z2=pz)

        # 2. Apply Gaussian smoothing with FWHM = grid_step
        ux = self.gaussian_filter(ux, self._gaussian_fwhm)
        uy = self.gaussian_filter(uy, self._gaussian_fwhm)
        uz = self.gaussian_filter(uz, self._gaussian_fwhm)

        # 3. Sample reduced dense update at MVF grid node coordinates
        rgix = self.RegularGridInterpolator(self._voxel_centers, ux, bounds_error=False, fill_value=0)
        rgiy = self.RegularGridInterpolator(self._voxel_centers, uy, bounds_error=False, fill_value=0)
        rgiz = self.RegularGridInterpolator(self._voxel_centers, uz, bounds_error=False, fill_value=0)

        sampled_x = self.convert_array(rgix(self._mvf_nodes))
        sampled_y = self.convert_array(rgiy(self._mvf_nodes))
        sampled_z = self.convert_array(rgiz(self._mvf_nodes))

        return sampled_x, sampled_y, sampled_z

    @property
    def compile_options(self) -> str:
        match self._grid_interp:
            case "linear": out = "-DINTERP_LINEAR"
            case "spline": out = "-DINTERP_BSPLINE"
            case _: raise ValueError("Invalid interpolation method")
        return out

    @property
    def motion_forward(self):
        return self._forward
  
    @property
    def motion_inverse(self):
        return self._inverse

    @property
    def grid_start(self):
        return self._grid_off

    @property
    def grid_step(self):
        return self._grid_step

    @property
    def grid_size(self):
        return self._grid_size

__all__ = ['MotionVectorField']
