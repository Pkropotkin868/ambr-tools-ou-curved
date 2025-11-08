from numpy.typing import ArrayLike
from array_api_compat import array_namespace, device
from ambr import Projector

__all__ = []

def estimate_support(sinogram: ArrayLike, projector: Projector, blank: ArrayLike, 
                     reduce_geometry: bool = True) -> tuple[ArrayLike, Projector, ArrayLike, ArrayLike]:
    """Estimate reconstruction support
    """

    # 1. Initialize variables
    xp = array_namespace(sinogram)
    ZERO = xp.asarray(0.0, device=device(sinogram), dtype=xp.float32)
    ONE  = xp.asarray(1.0, device=device(sinogram), dtype=xp.float32)
    THRESHOLD = xp.asarray(0.95, device=device(sinogram), dtype=xp.float32)
    GRID_STEP = 64

    projector.prepare_back()
    mask_estimate = xp.ones(projector.volume_size, device=device(sinogram), dtype=xp.float32)
    field_of_view = xp.ones(projector.volume_size, device=device(sinogram), dtype=xp.float32)

    # 2. Backproject binary segmentation of sinogram
    temp_sino = xp.ones_like(sinogram)
    projector.back(field_of_view, temp_sino)
    field_of_view = xp.where(field_of_view > xp.mean(field_of_view), ONE, ZERO)

    temp_sino = sinogram / blank
    temp_sino[:,-5:4,:] += ONE
    temp_sino[:,:,-5:4] += ONE    
    temp_sino = xp.where(temp_sino < THRESHOLD, ZERO, ONE)
    projector.back(mask_estimate, temp_sino)
    mask_estimate = xp.where(mask_estimate > ONE, ZERO, field_of_view)
    field_of_view = None

    # 3. Reduce support
    if reduce_geometry:
        # 3a. Projection support
        projector.prepare_proj()
        projector.proj(mask_estimate, temp_sino)
        _, old_nu, old_nv = sinogram.shape
        temp_sino = xp.sum(temp_sino, axis=0)

        # u-direction
        tmp = xp.nonzero(xp.sum(temp_sino, axis=1))
        nu0 = int(xp.min(tmp[0]))
        nu0 = 1.0 * nu0 / GRID_STEP
        nu0 = GRID_STEP * round(nu0 - 0.5)
        if nu0 < 0: nu0 = 0

        nu1 = int(xp.max(tmp[0]))
        nu1 = 1.0 * nu1 / GRID_STEP
        nu1 = GRID_STEP * round(nu1 + 0.5)
        if nu1 > old_nu: nu1 = old_nu

        # v-direction
        tmp = xp.nonzero(xp.sum(temp_sino, axis=0))
        nv0 = int(xp.min(tmp[0]))
        nv0 = 1.0 * nv0 / GRID_STEP
        nv0 = GRID_STEP * round(nv0 - 0.5)
        if nv0 < 0: nv0 = 0

        nv1 = int(xp.max(tmp[0]))
        nv1 = 1.0 * nv1 / GRID_STEP
        nv1 = GRID_STEP * round(nv1 + 0.5)
        if nv1 > old_nv: nv1 = old_nv

        # 3b. Reconstruction volume support
        old_nx, old_ny, old_nz = mask_estimate.shape

        # x-direction
        tmp = xp.sum(mask_estimate, axis=(1,2))
        tmp = xp.where(tmp < xp.mean(tmp)/10, ZERO, tmp)
        tmp = xp.nonzero(tmp)
        nx0 = int(xp.min(tmp[0]))
        nx0 = 1.0 * nx0 / GRID_STEP
        nx0 = GRID_STEP * round(nx0 - 0.5)
        if nx0 < 0: nx0 = 0

        nx1 = int(xp.max(tmp[0]))
        nx1 = 1.0 * nx1 / GRID_STEP
        nx1 = GRID_STEP * round(nx1 + 0.5)
        if nx1 > old_nx: nx1 = old_nx

        # y-direction
        tmp = xp.sum(mask_estimate, axis=(0,2))
        tmp = xp.where(tmp < xp.mean(tmp)/10, ZERO, tmp)
        tmp = xp.nonzero(tmp)
        ny0 = int(xp.min(tmp[0]))
        ny0 = 1.0 * ny0 / GRID_STEP
        ny0 = GRID_STEP * round(ny0 - 0.5)
        if ny0 < 0: ny0 = 0

        ny1 = int(xp.max(tmp[0]))
        ny1 = 1.0 * ny1 / GRID_STEP
        ny1 = GRID_STEP * round(ny1 + 0.5)
        if ny1 > old_ny: ny1 = old_ny

        # z-direction
        tmp = xp.sum(mask_estimate, axis=(0,1))
        tmp = xp.where(tmp < xp.mean(tmp)/10, ZERO, tmp)
        tmp = xp.nonzero(tmp)
        nz0 = int(xp.min(tmp[0]))
        nz0 = 1.0 * nz0 / GRID_STEP
        nz0 = GRID_STEP * round(nz0 - 0.5)
        if nz0 < 0: nz0 = 0

        nz1 = int(xp.max(tmp[0]))
        nz1 = 1.0 * nz1 / GRID_STEP
        nz1 = GRID_STEP * round(nz1 + 0.5)
        if nz1 > old_nz: nz1 = old_nz

        # 3c. Apply reductions to data
        sinogram = sinogram[...,nu0:nu1,nv0:nv1]
        if blank.shape == sinogram.shape:
            blank = blank[...,nu0:nu1,nv0:nv1]
        mask_estimate = mask_estimate[nx0:nx1,ny0:ny1,nz0:nz1]

        # 3d. Apply reductions to geometry
        projector.geometry.reduce_detector_size(nu0,nu1,nv0,nv1)
        projector.geometry.reduce_volume_size(nx0,nx1,ny0,ny1,nz0,nz1)
        projector.geometry.regenerate_projection_matrices()
        projector.reset_geometry()

    return mask_estimate, projector, sinogram, blank
