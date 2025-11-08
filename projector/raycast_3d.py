import os
import math
import cupy as cu
import numpy as np
import cupy.cuda.texture as cct
import cupy.cuda.runtime as ccr
from numpy.typing import ArrayLike
from scipy.interpolate import griddata

from .projector import Projector
from ambr import Geometry, MotionVectorField, _compute_path


class RayCast3dCu(Projector):
    def __init__(self, geometry: Geometry, motion: MotionVectorField = None, proj_dict: dict = {}):
        super().__init__(geometry, motion)
        self._force_cpu = proj_dict.get("force_cpu", False)
        self._fast_math = proj_dict.get("fast_math", True)
        self._i_lut_res = proj_dict.get("inv_lut_res", (512, 512))

        if self._force_cpu:
            raise ValueError("force_cpu: CUDA raytracer cannot run on CPU.")

        self.is_curved = hasattr(geometry, 'reprojection_lut')

        compile_options = ["-I" + _compute_path]
        if self.is_curved:
            compile_options.append("-DCURVED_DETECTOR")
        if motion is not None:
            compile_options.extend(("-DMOTION", motion.compile_options))
        if self._fast_math:
            compile_options.append("--use_fast_math")

        kernel_path = os.path.join(_compute_path, "proj_raycast.cu")
        with open(kernel_path, 'r', encoding='utf-8') as f:
            module = cu.RawModule(code=f.read(), options=tuple(compile_options))

        self._module = module
        self._cu_proj = module.get_function('proj_rt')
        self._cu_back = module.get_function('back_rt')

        # Camera / inverse for all angles
        self._camera = cu.zeros((self.geometry.number_of_angles, 4, 4), dtype=cu.float32)
        self._inverse = cu.zeros((self.geometry.number_of_angles, 4, 4), dtype=cu.float32)

        # Texture descriptors
        self._tex_single = cct.ChannelFormatDescriptor(32, 0, 0, 0, ccr.cudaChannelFormatKindFloat)
        self._tex_descrip = cct.TextureDescriptor(
            (ccr.cudaAddressModeBorder, ccr.cudaAddressModeBorder, ccr.cudaAddressModeBorder),
            ccr.cudaFilterModePoint,
            ccr.cudaReadModeElementType,
            normalizedCoords=False
        )

        # GPU arrays / textures
        self._vol_cudarray = None
        self._vol_tex3d = None
        self._sino_cudarray = None
        self._sino_tex3d = None

        self._fp_grid = None
        self._bp_grid = None

        # Debug counters
        self._proj_call_count = 0
        self._back_call_count = 0

        self._prepare_all()
        if self.motion is not None:
            self.reset_motion()

    def _prepare_all(self):
        """Upload angle-dependent matrices and (if curved) LUTs."""
        for idx, pm in enumerate(self.geometry._projm):
            self._camera[idx, :, :] = cu.asarray(pm['camera'], dtype=cu.float32)
            self._inverse[idx, :3, :] = cu.asarray(pm['inverse'], dtype=cu.float32)
            self._inverse[idx, 3, :3] = cu.asarray(pm['ray'], dtype=cu.float32)

        if self.is_curved:
            self._prepare_curved_textures()
            self._prepare_curved_backprojection_textures()
            self._prepare_jacobian_texture()

    def _prepare_curved_textures(self):
        """Forward LUT (pixel->virtual) for proj kernel."""
        _, nu, nv = self.geometry.projection_size
        tex_desc_1d = cct.TextureDescriptor(
            (ccr.cudaAddressModeBorder,),
            ccr.cudaFilterModePoint,
            ccr.cudaReadModeElementType
        )
        fwd = cu.asarray(self.geometry.reprojection_lut)
        lut_size = int(nu * nv)

        self._u_lut_cudarray = cct.CUDAarray(self._tex_single, lut_size)
        self._v_lut_cudarray = cct.CUDAarray(self._tex_single, lut_size)
        u_res = cct.ResourceDescriptor(ccr.cudaResourceTypeArray, self._u_lut_cudarray)
        v_res = cct.ResourceDescriptor(ccr.cudaResourceTypeArray, self._v_lut_cudarray)

        self._u_lut_cudarray.copy_from(cu.ascontiguousarray(fwd[:, :, 0].ravel()))
        self._v_lut_cudarray.copy_from(cu.ascontiguousarray(fwd[:, :, 1].ravel()))
        self._u_lut_tex1d = cct.TextureObject(u_res, tex_desc_1d)
        self._v_lut_tex1d = cct.TextureObject(v_res, tex_desc_1d)


    def _prepare_curved_backprojection_textures(self):
        """Inverse LUTs (virtual->pixel) as 2D textures with linear filtering."""
        fwd = self.geometry.reprojection_lut
        nu, nv = fwd.shape[:2]
        pts = fwd.reshape(-1, 2)
        u_idx, v_idx = np.mgrid[0:nu, 0:nv]
        values_u = u_idx.ravel()
        values_v = v_idx.ravel()

        u_min, u_max = pts[:, 0].min(), pts[:, 0].max()
        v_min, v_max = pts[:, 1].min(), pts[:, 1].max()

        self._i_lut_u_min = np.float32(u_min)
        self._i_lut_v_min = np.float32(v_min)
        self._i_lut_u_step = np.float32((u_max - u_min) / (self._i_lut_res[0] - 1))
        self._i_lut_v_step = np.float32((v_max - v_min) / (self._i_lut_res[1] - 1))

        grid_u, grid_v = np.meshgrid(
            np.linspace(u_min, u_max, self._i_lut_res[0]),
            np.linspace(v_min, v_max, self._i_lut_res[1])
        )
        i_lut_u = griddata(pts, values_u, (grid_u, grid_v), method='linear', fill_value=-1.0).astype(np.float32)
        i_lut_v = griddata(pts, values_v, (grid_u, grid_v), method='linear', fill_value=-1.0).astype(np.float32)

        self._i_lut_u_cpu = i_lut_u.copy()
        self._i_lut_v_cpu = i_lut_v.copy()

        tex_desc_2d = cct.TextureDescriptor(
            (ccr.cudaAddressModeBorder, ccr.cudaAddressModeBorder),
            ccr.cudaFilterModeLinear,
            ccr.cudaReadModeElementType,
            normalizedCoords=False
        )

        iu_cuarr = cct.CUDAarray(self._tex_single, self._i_lut_res[0], self._i_lut_res[1])
        iv_cuarr = cct.CUDAarray(self._tex_single, self._i_lut_res[0], self._i_lut_res[1])
        iu_cuarr.copy_from(i_lut_u)  # (Rv, Ru)
        iv_cuarr.copy_from(i_lut_v)

        self._iu_lut_tex2d = cct.TextureObject(cct.ResourceDescriptor(ccr.cudaResourceTypeArray, iu_cuarr), tex_desc_2d)
        self._iv_lut_tex2d = cct.TextureObject(cct.ResourceDescriptor(ccr.cudaResourceTypeArray, iv_cuarr), tex_desc_2d)

    def _prepare_jacobian_texture(self):
        """Calculates the pure geometric Jacobian of the curved -> virtual panel mapping."""
        fwd_lut = self.geometry.reprojection_lut

        # Get partial derivatives using numpy.gradient
        grad_v = np.gradient(fwd_lut, axis=1)
        grad_u = np.gradient(fwd_lut, axis=0)

        dv_div = grad_v[..., 1]
        du_diu = grad_u[..., 0]

        jacobian = np.abs(du_diu * dv_div).astype(np.float32)

        self._jacobian_cpu = jacobian.copy()

        # Create a 2D texture for the Jacobian map
        tex_desc_2d = cct.TextureDescriptor(
            (ccr.cudaAddressModeClamp, ccr.cudaAddressModeClamp),
            ccr.cudaFilterModeLinear,
            ccr.cudaReadModeElementType,
            normalizedCoords=False
        )

        nu, nv = jacobian.shape
        jac_cuarr = cct.CUDAarray(self._tex_single, nv, nu)
        # Use transpose to match memory layout (rows, cols) -> (height, width)
        jac_cuarr.copy_from(np.ascontiguousarray(jacobian.T))
        self._jacobian_cpu = jacobian.copy()

        self._jacobian_tex2d = cct.TextureObject(cct.ResourceDescriptor(ccr.cudaResourceTypeArray, jac_cuarr),
                                                 tex_desc_2d)

    def prepare_proj(self):
        """Allocate volume texture and FP grid/block."""
        na, nu, nv = self.geometry.projection_size
        nx, ny, nz = self.geometry.volume_size

        self._vol_cudarray = cct.CUDAarray(self._tex_single, nz, ny, nx)
        self._vol_tex3d = cct.TextureObject(
            cct.ResourceDescriptor(ccr.cudaResourceTypeArray, self._vol_cudarray),
            self._tex_descrip
        )
        self._fp_block = (16, 16, 1)
        self._fp_grid = (
            math.ceil(nv / self._fp_block[0]),
            math.ceil(nu / self._fp_block[1]),
            math.ceil(na / self._fp_block[2])
        )

    def prepare_back(self):
        """Allocate sinogram texture (x=v, y=u, z=a) and BP grid/block."""
        na, nu, nv = self.geometry.projection_size
        nx, ny, nz = self.geometry.volume_size

        # width=x=v, height=y=u, depth=z=a
        self._sino_cudarray = cct.CUDAarray(self._tex_single, nv, nu, na)
        self._sino_tex3d = cct.TextureObject(
            cct.ResourceDescriptor(ccr.cudaResourceTypeArray, self._sino_cudarray),
            self._tex_descrip
        )

        self._bp_block = (8, 8, 8)
        self._bp_grid = (
            math.ceil(nx / self._bp_block[0]),
            math.ceil(ny / self._bp_block[1]),
            math.ceil(nz / self._bp_block[2])
        )

    def proj(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, expmin: bool = False):
        self._proj_call_count += 1
        if self._vol_tex3d is None:
            self.prepare_proj()

        cu_vol = cu.asarray(volume)
        cu_sino = cu.asarray(sinogram)

        cu_vol_trans = cu.transpose(cu_vol, (2, 1, 0))
        self._vol_cudarray.copy_from(cu.ascontiguousarray(cu_vol_trans))

        if subset is None:
            subset = self.geometry.subsets[0]
        idx = subset["index"]

        sin_na, sin_nu, sin_nv = self.geometry.projection_size
        vol_nx, vol_ny, vol_nz = self.geometry.volume_size
        vol_dx, vol_dy, vol_dz = self.geometry.voxel_size

        size_args = (sin_na, sin_nu, sin_nv, vol_nx, vol_ny, vol_nz, vol_dx, vol_dy, vol_dz)

        kernel_args = [cu_sino, int(expmin), self._vol_tex3d, self._inverse[idx, ...]]
        if self.is_curved:
            kernel_args.extend([self._u_lut_tex1d, self._v_lut_tex1d])
        kernel_args.extend(size_args)

        self._cu_proj(self._fp_grid, self._fp_block, tuple(kernel_args))
        cu.cuda.runtime.deviceSynchronize()
        return 1.0

    def back(
            self,
            volume: ArrayLike,
            sinogram: ArrayLike,
            *,
            subset: dict = None,
            method: str = 'set',
            use_fbp_weight: bool = False,
            bp_weight: float | None = None
    ):
        """Ray-driven BP. If bp_weight is provided it overrides use_fbp_weight."""
        self._back_call_count += 1
        if self._sino_tex3d is None:
            self.prepare_back()

        # --- upload sinogram exactly as (depth, height, width) = (na, nu, nv) ---
        sino_gpu = cu.asarray(sinogram, dtype=cu.float32)
        if method == 'sub':
            sino_gpu *= -1.0
        self._sino_cudarray.copy_from(cu.ascontiguousarray(sino_gpu))  # <-- no transpose

        if subset is None:
            subset = self.geometry.subsets[0]
        idx = subset["index"]
        n_angles_subset = len(idx)

        nx, ny, nz = self.geometry.volume_size
        dx, dy, dz = self.geometry.voxel_size
        ox, oy, oz = self.geometry.volume_offset

        if bp_weight is not None:
            bpw = float(bp_weight)
        elif use_fbp_weight:
            f = self.geometry.fbp_weight
            bpw = (f[0] if isinstance(f, list) and f else f) if f is not None else 1.0
        else:
            bpw = 1.0

        kernel_args = [
            volume,
            (method == 'set'),
            self._sino_tex3d,
            cu.ascontiguousarray(self._camera[idx, ...]),
            n_angles_subset,
            np.float32(bpw),
        ]

        if self.is_curved:
            na, nu, nv = self.geometry.projection_size
            kernel_args.extend([
                self._iu_lut_tex2d, self._iv_lut_tex2d,
                self._jacobian_tex2d,  # <-- ADD THIS
                nu, nv,
                self._i_lut_u_min, self._i_lut_v_min,
                self._i_lut_u_step, self._i_lut_v_step,
            ])

        # NEW: pass P^{-1} (same subset)
        kernel_args.extend([cu.ascontiguousarray(self._inverse[idx, ...])])

        # existing tail
        kernel_args.extend([nx, ny, nz, dx, dy, dz, ox, oy, oz])

        self._cu_back(self._bp_grid, self._bp_block, tuple(kernel_args))
        cu.cuda.runtime.deviceSynchronize()
        return 1.0
