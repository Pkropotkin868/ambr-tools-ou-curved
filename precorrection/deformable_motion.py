from numpy.typing import ArrayLike
from array_api_compat import array_namespace, device
from ambr import FBP, Projector
from scipy.signal.windows import hamming

__all__ = ['_estimate_mvf']

def _estimate_mvf(projector: Projector, sinogram: ArrayLike, max_iterations: int = 1) -> Projector:

    # 1. Validate input
    if projector.motion is None:
        raise ValueError("Projector needs motion vector field.")
    input_subsets = len(projector.geometry.subsets)
    number_of_angles = projector.geometry.number_of_angles

    # 2. Initialize algorithm
    xp = array_namespace(sinogram)
    fbp = FBP(projector, xp.asarray(sinogram, copy=True), method="filter", number_of_subsets=number_of_angles)
    reference = fbp.recon
    sino_view = xp.zeros_like(sinogram[0,...])[None,...]

    projector.prepare_proj()

    fix = xp.zeros(projector.geometry.volume_size, dtype=xp.float32)
    mov = xp.zeros(projector.geometry.volume_size, dtype=xp.float32)

    finished = False
    counter = 0

    nx, ny, nz = fix.shape
    hanningx = xp.asarray(hamming(nx)[:,None,None], dtype=xp.float32, device=device(sinogram))
    hanningy = xp.asarray(hamming(ny)[None,:,None], dtype=xp.float32, device=device(sinogram))
    hanningz = xp.asarray(hamming(nz)[None,None,:], dtype=xp.float32, device=device(sinogram))

    inv_dx, inv_dy, inv_dz = projector.geometry.voxel_size
    inv_dx = xp.asarray(1/inv_dx, dtype=xp.float32, device=device(sinogram))
    inv_dy = xp.asarray(1/inv_dy, dtype=xp.float32, device=device(sinogram))
    inv_dz = xp.asarray(1/inv_dz, dtype=xp.float32, device=device(sinogram))

    # 3. Perform motion estimation / correction
    while not finished:

        counter += 1
        #print("--- Motion update {} ---".format(counter))
        reference *= 0
        for subset in projector.geometry.subsets:
            idx = subset["slice"]
            projector.back(reference, fbp.filtered_projections[idx,...], subset=subset, method="add")

        # Update MVF in batches
        for batch in projector.geometry.subsets:

            batch_angles = batch["slice"]

            # Generate projections for angles in batch being updated
            projector.proj(reference, sino_view, subset=batch)

            projector.back(fix, sino_view, subset=batch)
            projector.back(mov, sinogram[batch_angles,...], subset=batch)
            ux,uy,uz = dense_mvf_update(fix, mov, xp, (inv_dz,inv_dy,inv_dz))
            ux *= hanningx
            uy *= hanningy
            uz *= hanningz

            # Update geometry parameters / mvf parameters
            projector.back(reference, fbp.filtered_projections[batch_angles,...], subset=batch, method="sub")
            _ = projector.motion.update((ux,uy,uz), projector.geometry, batch_angles)
            projector.back(reference, fbp.filtered_projections[batch_angles,...], subset=batch, method="add")

        projector.reset_motion()

        # Check stopping criterion
        if counter >= max_iterations: finished = True

    # 4. Cleanup / output
    projector.geometry.create_subsets(input_subsets)
    return projector

def dense_mvf_update(fix: ArrayLike, mov: ArrayLike, xp: any, inv: tuple) -> tuple[ArrayLike]:
    """ESM update based on Vercauteren (2009), specifically equation 4 and table 2.

    Vercauteren et al., "Diffeomorphic demons: Efficient non-parametric image registration,"
    NeuroImage 45, S61-S72 (2009), https://doi.org/10.1016/j.neuroimage.2008.10.040
    """
    mov += fix # == fix + mov
    fix *= 2
    fix -= mov # == fix - mov
    mov *= 0.5

    gradx = mov - xp.roll(mov, shift=-1, axis=0)
    grady = mov - xp.roll(mov, shift=-1, axis=1)
    gradz = mov - xp.roll(mov, shift=-1, axis=2)

    # Convert units: 1/pix -> 1/cm
    gradx *= inv[0]
    grady *= inv[1]
    gradz *= inv[2]

    gradx[-1,:,:] *= 0
    grady[:,-1,:] *= 0
    gradz[:,:,-1] *= 0

    mov  = xp.square(gradx)
    mov += xp.square(grady)
    mov += xp.square(gradz)
    mov += xp.mean(xp.square(fix)) # (sigma_i / sigma_x)^2, using average noise instead of local
    fix /= mov

    gradx *= fix
    grady *= fix
    gradz *= fix

    return gradx, grady, gradz
