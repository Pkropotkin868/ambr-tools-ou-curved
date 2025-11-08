import os, warnings
import numpy as np
import pyopencl as cl
from numpy.typing import ArrayLike
from array_api_compat import device
from .projector import Projector
from ambr import Geometry, Modality, _to_numpy, _compute_path

class Distd3dClLegacy(Projector):

    def __init__(self, geometry: Geometry, proj_dict: dict = {}):
        super().__init__(geometry)
        self._force_cpu = proj_dict.get("force_cpu", False)
        self._fast_math = proj_dict.get("fast_math", False)
        self._bool_init = False

        self._ctx = cl.create_some_context(interactive=False)
        self._clq = cl.CommandQueue(self._ctx)

        self._b_vol = None
        self._b_sin = None
        self._b_det = None
        self._b_src = None

        self._cl_size_subset = None

        with open(os.path.join(_compute_path, "proj_distd_sinogram.cl"), 'r', encoding='utf-8') as kernel_source:
            src = kernel_source.read()

        if self.geometry.systype == Modality.CT:
            build_options = "-D CT"
        else: # CBCT & DBT
            build_options = "-D CBCT"
        if self._force_cpu: build_options += " -D FORCE_CPU"
        if self._fast_math: build_options += " -D FAST_MATH"

        bo_proj = build_options
        bo_prex = build_options + " -D EXPMIN"
        bo_back = build_options + " -D BACK_PROJECT"

        pr_proj = cl.Program(self._ctx,src).build(options=bo_proj)
        pr_prex = cl.Program(self._ctx,src).build(options=bo_prex)
        pr_back = cl.Program(self._ctx,src).build(options=bo_back)

        self._kl_proj = pr_proj.main_kernel
        self._kl_prex = pr_prex.main_kernel
        self._kl_back = pr_back.main_kernel

    def reset_geometry(self) -> None:
        if self._bool_init: self._prepare_all()
        if self._sino is not None: self.prepare_proj()
        return None

    def set_namespace(self, image: ArrayLike) -> None:
        super().set_namespace(image)
        if self._do_copy:
            warnings.warn(self._warning)

    def prepare_back(self) -> None:
        if not self._bool_init: self._prepare_all()
        if self._sk != len(self._geometry._subsets): self._prepare_all()
        return None

    def prepare_proj(self) -> None:
        if not self._bool_init: self._prepare_all()
        if self._sk != len(self._geometry._subsets): self._prepare_all()
        if self._do_copy: 
            self._sino = np.zeros(self.subset_size, dtype=np.float32)
            self._sino = np.asfortranarray(self._sino.transpose([1,2,0]))
        return None

    def _prepare_all(self) -> None:
        nbytes_prj = 4*self.subset_size[0]*self.subset_size[1]*self.subset_size[2]
        nbytes_vol = 4*self.volume_size[0]*self.volume_size[1]*self.volume_size[2]

        self._b_vol = cl.Buffer(self._ctx, cl.mem_flags.READ_WRITE, nbytes_vol)
        self._b_sin = cl.Buffer(self._ctx, cl.mem_flags.READ_WRITE, nbytes_prj)
        self._cl_size_subset = self._geometry._cl_size_sino

        nbytes_det = 4*4*8*self.subset_size[0]
        nbytes_src = 4*4*1*self.subset_size[0]
        self._b_det = cl.Buffer(self._ctx, cl.mem_flags.READ_WRITE, nbytes_det)
        self._b_src = cl.Buffer(self._ctx, cl.mem_flags.READ_WRITE, nbytes_src)

        self._sj = self.geometry.number_of_angles
        self._sk = len(self._geometry._subsets)

        self._bool_init = True

        return None

    def proj(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, expmin: bool = False) -> float:
        kl_proj = self._kl_prex if expmin else self._kl_proj

        f_vol = np.asfortranarray(_to_numpy(volume, self._xp))

        si = 0 if subset is None else subset["offset"]
        if subset is not None:
            self._cl_size_subset[2] = subset["len"]

        f_subset_det = np.copy(self.geometry._cl_det_f[:,:,si:self._sj:self._sk])
        f_subset_src = np.copy(self.geometry._cl_src_f[:,  si:self._sj:self._sk])

        cl.enqueue_copy(self._clq, self._b_det, f_subset_det)
        cl.enqueue_copy(self._clq, self._b_src, f_subset_src)
        cl.enqueue_copy(self._clq, self._b_vol, f_vol)

        kl_proj.set_arg(0, self._b_vol)
        kl_proj.set_arg(1, self._b_sin)
        kl_proj.set_arg(2, self._b_det)
        kl_proj.set_arg(3, self._b_src)

        kl_proj.set_arg(4, self._geometry._cl_size_img)
        kl_proj.set_arg(5, self._cl_size_subset)
        kl_proj.set_arg(6, self._geometry._cl_img_offset)
        kl_proj.set_arg(7, self._geometry._cl_vox_size)

        cl.enqueue_nd_range_kernel(self._clq, kl_proj, self._sino.shape, None)
        cl.enqueue_copy(self._clq, self._sino, self._b_sin)

        sinogram *= 0
        sinogram += self._xp.permute_dims(self._xp.asarray(self._sino, device=device(sinogram)), (2,0,1))
        return 1.0

    def back(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, method: str = 'set') -> float:
        f_sin = _to_numpy(sinogram, self._xp).__array__()
        f_sin = np.asfortranarray(f_sin.transpose([1,2,0]))
        f_vol = np.zeros(volume.shape, order='F', dtype=np.float32)

        si = 0 if subset is None else subset["offset"]
        if subset is not None:
            self._cl_size_subset[2] = subset["len"]

        f_subset_det = np.copy(self.geometry._cl_det_f[:,:,si:self._sj:self._sk])
        f_subset_src = np.copy(self.geometry._cl_src_f[:,  si:self._sj:self._sk])

        cl.enqueue_copy(self._clq, self._b_det, f_subset_det)
        cl.enqueue_copy(self._clq, self._b_src, f_subset_src)
        cl.enqueue_copy(self._clq, self._b_sin, f_sin)
        cl.enqueue_copy(self._clq, self._b_vol, f_vol)

        self._kl_back.set_arg(0, self._b_vol)
        self._kl_back.set_arg(1, self._b_sin)
        self._kl_back.set_arg(2, self._b_det)
        self._kl_back.set_arg(3, self._b_src)

        self._kl_back.set_arg(4, self._geometry._cl_size_img)
        self._kl_back.set_arg(5, self._cl_size_subset)
        self._kl_back.set_arg(6, self._geometry._cl_img_offset)
        self._kl_back.set_arg(7, self._geometry._cl_vox_size)

        cl.enqueue_nd_range_kernel(self._clq, self._kl_back, f_sin.shape, None)
        cl.enqueue_copy(self._clq, f_vol, self._b_vol)

        if method in {'set'}:
            volume *= 0
        else:
            volume *= 1
        if method in {'sub'}:
            volume -= self._xp.asarray(f_vol, device=device(volume))
        else:
            volume += self._xp.asarray(f_vol, device=device(volume))
        return 1.0

class Distd3dCl(Projector):

    def __init__(self, geometry: Geometry):
        super().__init__(geometry)
        self._bool_init = False

        self._context = cl.create_some_context(interactive=False)
        self._queue = cl.CommandQueue(self._context)

        self._buffer_vol = None
        self._buffer_sin = None
        self._buffer_fwd = None
        self._buffer_inv = None
        self._buffer_ray = None

        self._setsize4 = np.zeros(4,dtype=np.int32)
        self._volsize4 = np.zeros(4,dtype=np.int32)
        self._voxsize4 = np.zeros(4,dtype=np.float32)
        self._vox_off4 = np.zeros(4,dtype=np.float32)

        self._camera  = np.zeros((self.geometry.number_of_angles,4,4), dtype=np.float32)
        self._inverse = np.zeros((self.geometry.number_of_angles,3,4), dtype=np.float32)
        self._raydir  = np.zeros((self.geometry.number_of_angles,3),   dtype=np.int32)

        with open(os.path.join(_compute_path, "proj_distd_pm.cl"), 'r', encoding='utf-8') as kernel_source:
            src = kernel_source.read()
        program_reg = cl.Program(self._context,src).build(options="")
        program_alt = cl.Program(self._context,src).build(options="-D ALTERNATE")

        self._kernel_proj_lin = program_reg.proj_distd
        self._kernel_proj_exp = program_alt.proj_distd
        self._kernel_back_set = program_reg.back_distd
        self._kernel_back_add = program_alt.back_distd

    def reset_geometry(self) -> None:
        if self._bool_init: self._prepare_all()
        if self._sin is not None: self.prepare_proj()
        if self._vol is not None: self.prepare_back()
        return None

    def set_namespace(self, image: ArrayLike) -> None:
        super().set_namespace(image)
        if self._do_copy:
            warnings.warn(self._warning)

    def prepare_back(self) -> None:
        if not self._bool_init: self._prepare_all()
        if self._sk != len(self.geometry.subsets): self._prepare_all()
        if self._do_copy: 
            self._vol = np.zeros(self.volume_size, dtype=np.float32)
        return None

    def prepare_proj(self) -> None:
        if not self._bool_init: self._prepare_all()
        if self._sk != len(self.geometry.subsets): self._prepare_all()
        if self._do_copy: 
            self._sin = np.zeros(self.subset_size, dtype=np.float32)
        return None

    def _prepare_all(self) -> None:
        nbytes_prj = 4*self.subset_size[0]*self.subset_size[1]*self.subset_size[2]
        nbytes_vol = 4*self.volume_size[0]*self.volume_size[1]*self.volume_size[2]
        self._buffer_vol = cl.Buffer(self._context, cl.mem_flags.READ_WRITE, nbytes_vol)
        self._buffer_sin = cl.Buffer(self._context, cl.mem_flags.READ_WRITE, nbytes_prj)

        self._setsize4[0:3] = self.geometry.subset_size
        self._volsize4[0:3] = self.geometry.volume_size
        self._voxsize4[0:3] = self.geometry.voxel_size
        self._vox_off4[0:3] = self.geometry.volume_offset

        for idx, pm in enumerate(self.geometry._projm):
            self._camera[idx,:,:]  = np.asarray(pm['camera'],  dtype=np.float32)
            self._inverse[idx,:,:] = np.asarray(pm['inverse'], dtype=np.float32)
            self._raydir[idx,:]    = np.asarray(pm['ray'],     dtype=np.int32)

        nbytes_fwd = 4*4*4*self.subset_size[0]
        nbytes_inv = 3*4*4*self.subset_size[0]
        nbytes_ray = 3*1*4*self.subset_size[0]
        self._buffer_fwd = cl.Buffer(self._context, cl.mem_flags.READ_WRITE, nbytes_fwd)
        self._buffer_inv = cl.Buffer(self._context, cl.mem_flags.READ_WRITE, nbytes_inv)
        self._buffer_ray = cl.Buffer(self._context, cl.mem_flags.READ_WRITE, nbytes_ray)

        self._sj = self.geometry.number_of_angles
        self._sk = len(self.geometry.subsets)

        self._bool_init = True

        return None

    def proj(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, expmin: bool = False) -> float:
        kernel = self._kernel_proj_exp if expmin else self._kernel_proj_lin

        f_vol = _to_numpy(volume, self._xp)

        si = 0 if subset is None else subset["offset"]
        if subset is not None:
            self._setsize4[0] = subset["len"]

        f_inverse = np.copy(self._inverse[si:self._sj:self._sk,...])
        f_raydir = np.copy(self._raydir[si:self._sj:self._sk,...])

        cl.enqueue_copy(self._queue, self._buffer_inv, f_inverse)
        cl.enqueue_copy(self._queue, self._buffer_ray, f_raydir)
        cl.enqueue_copy(self._queue, self._buffer_vol, f_vol)

        kernel.set_arg(0, self._buffer_vol)
        kernel.set_arg(1, self._buffer_sin)
        kernel.set_arg(2, self._buffer_inv)
        kernel.set_arg(3, self._buffer_ray)

        kernel.set_arg(4, self._setsize4)
        kernel.set_arg(5, self._volsize4)
        kernel.set_arg(6, self._voxsize4)

        cl.enqueue_nd_range_kernel(self._queue, kernel, self._sin.shape, None)
        cl.enqueue_copy(self._queue, self._sin, self._buffer_sin)

        sinogram *= 0
        sinogram += self._xp.asarray(self._sin, device=device(sinogram))
        return 1.0

    def back(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, method: str = 'set') -> float:
        kernel = self._kernel_back_set

        f_sin = _to_numpy(sinogram, self._xp).__array__()

        si = 0 if subset is None else subset["offset"]
        if subset is not None:
            self._setsize4[0] = subset["len"]

        f_camera = np.copy(self._camera[si:self._sj:self._sk,...])
        f_raydir = np.copy(self._raydir[si:self._sj:self._sk,...])

        cl.enqueue_copy(self._queue, self._buffer_fwd, f_camera)
        cl.enqueue_copy(self._queue, self._buffer_ray, f_raydir)
        cl.enqueue_copy(self._queue, self._buffer_sin, f_sin)

        kernel.set_arg(0, self._buffer_vol)
        kernel.set_arg(1, self._buffer_sin)
        kernel.set_arg(2, self._buffer_fwd)
        kernel.set_arg(3, self._buffer_ray)

        kernel.set_arg(4, self._setsize4)
        kernel.set_arg(5, self._volsize4)
        kernel.set_arg(6, self._voxsize4)
        kernel.set_arg(7, self._vox_off4)

        cl.enqueue_nd_range_kernel(self._queue, kernel, volume.shape, None)
        cl.enqueue_copy(self._queue, self._vol, self._buffer_vol)

        if method in {'set'}:
            volume *= 0
        else:
            volume *= 1
        if method in {'sub'}:
            volume -= self._xp.asarray(self._vol, device=device(volume))
        else:
            volume += self._xp.asarray(self._vol, device=device(volume))
        return 1.0

__all__ = ['Distd3dClLegacy', 'Distd3dCl']
