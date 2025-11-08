from numpy.typing import ArrayLike
from array_api_compat import array_namespace, device
from ambr import FBP, Projector
from scipy.signal.windows import hamming

__all__ = ['_correct_detector_shift', '_correct_tomosynthesis_angles']

def _correct_detector_shift(projector: Projector, sinogram: ArrayLike, reference: ArrayLike) -> Projector:
    """Correct rigid motion by minimizing detector shift between measurement and reprojection.

    This function should never be called directly. Use the projector class method instead.

    Args:
        sinogram (ArrayLike): Measured projection data in log-domain.
        reference (ArrayLike, optional): Reconstruction in reference position to match. Defaults to None.

    Returns:
        Geometry: Geometry with detector shifts applied.
    """
    if reference is None:
        projector = _correct_with_self_reference(projector, sinogram)
    else:
        projector = _correct_with_fixed_reference(projector, sinogram, reference)
    return projector

def _correct_tomosynthesis_angles(projector: Projector, sinogram: ArrayLike) -> Projector:
    return projector

def _correct_with_self_reference(projector: Projector, sinogram: ArrayLike) -> Projector:
    """Iteratively find the detector shift that compensates for the motion present in the scan.

    This function should never be called directly.

    At every iteration the volume is reconstructed with the position guess from the previous iteration.
    This volume is then reprojected and compared to the original measurement. Once the projection
    at a specific angle matches within a given threshold it is excluded from further updates.
    To avoid excessive runtime the threshold increases after every iteration.
    """
    xp = array_namespace(sinogram)
    static = xp.asarray(sinogram, copy=True)

    input_subsets = len(projector.geometry.subsets)
    number_of_angles = projector.geometry.number_of_angles

    refinement = True
    fbp = FBP(projector, static, method="filter", number_of_subsets=number_of_angles)
    reference = fbp.recon
    projector.prepare_proj()

    na, nu, nv = sinogram.shape
    window  = xp.ones((nu,nv), dtype=xp.float32, device=device(sinogram))
    window *= xp.asarray(hamming(nu)[:,None], dtype=xp.float32, device=device(sinogram))
    window *= xp.asarray(hamming(nv)[None,:], dtype=xp.float32, device=device(sinogram))

    freq_sino = xp.zeros(sinogram.shape, dtype=xp.complex64, device=device(sinogram))
    for a in range(na):
        freq_sino[a,...] = xp.conj(xp.fft.fftn(window * sinogram[a,...]))

    # Loop variables
    counter = 0
    finished = False
    update_by_angle = False

    si, sj, sk = projector.geometry.subset0_ijk

    du = [1] * na
    dv = [1] * na
    update_mask = xp.ones(number_of_angles, dtype=xp.bool)
    number_of_updates_needed = na

    while not finished:

        counter += 1
        #print("--- Motion update {} ---".format(counter))

        # Update reference volume
        if update_by_angle:
            for subset in projector.geometry.subsets:
                si = subset["offset"]
                if update_mask[si]:
                    projector.back(reference, fbp.filtered_projections[si:sj:sk,...], subset=subset, method="add")
        else:
            # Perform full reconstruction
            reference *= 0
            for subset in projector.geometry.subsets:
                si = subset["offset"]
                projector.back(reference, fbp.filtered_projections[si:sj:sk,...], subset=subset, method="add")

        number_of_updates_needed = 0
        for idx, angle_needs_update in enumerate(update_mask):
            if abs(du[idx]) + abs(dv[idx]) < counter:
                update_mask[idx] = False
            else:
                update_mask[idx] = True
                number_of_updates_needed += 1
        #print(number_of_updates_needed)
        if number_of_updates_needed < na/2: update_by_angle = True

        # Generate projections for angles that require updating
        static *= 0
        for subset in projector.geometry.subsets:
            si = subset["offset"]
            if update_mask[si]:
                projector.proj(reference, static[si:sj:sk,...], subset=subset)
        static *= window

        du, dv = find_correlation_shift(freq_sino, static, update_mask)

        if update_by_angle:
            # Remove angles without update here
            for idx, angle_needs_update in enumerate(update_mask):
                if angle_needs_update:
                    if du[idx] == 0 and dv[idx] == 0: 
                        update_mask[idx] = False
            # Remove projections with updated geometry from reconstruction
            for subset in projector.geometry.subsets:
                si = subset["offset"]
                if update_mask[si]:
                    projector.back(reference, fbp.filtered_projections[si:sj:sk,...], subset=subset, method="sub")

        # Update geometry parameters
        projector.geometry.add_source_pixel_shift(du, dv)
        projector.geometry.add_detector_pixel_shift(du, dv)
        projector.geometry.regenerate_projection_matrices()
        projector.reset_geometry()

        # Check stopping criterion
        finished = True
        for angle_needs_update in update_mask:
            if angle_needs_update: finished = False
        if finished and refinement:
            counter = 0
            finished = False
            refinement = False
            update_by_angle = False
            du = [1] * na
            dv = [1] * na

        if counter > 99: finished = True

    projector.geometry.create_subsets(input_subsets)

    return projector

def _correct_with_fixed_reference(projector: Projector, sinogram: ArrayLike, reference: ArrayLike) -> Projector:
    """Find the detector shift that places the reconstructed volume at the position in the reference input.

    This function should never be called directly.

    The detector shift between the projected reference volume and the measured sinogram is found in a single step.
    No further iterations are needed since the reference position is static.
    """
    xp = array_namespace(sinogram)
    static = xp.asarray(sinogram, copy=True)

    projector.prepare_proj()

    si, sj, sk = projector.geometry.subset0_ijk
    tempsino = xp.zeros_like(sinogram[si:sj:sk,...])
    for subset in projector.geometry.subsets:
        si = subset["offset"]
        na = subset["len"]
        projector.proj(reference, tempsino, subset=subset)
        static[si:sj:sk,...] = tempsino[:na:,...]

    na, nu, nv = sinogram.shape
    window  = xp.ones((nu,nv), dtype=xp.float32, device=device(sinogram))
    window *= xp.asarray(hamming(nu)[:,None], dtype=xp.float32, device=device(sinogram))
    window *= xp.asarray(hamming(nv)[None,:], dtype=xp.float32, device=device(sinogram))

    freq_sino = xp.zeros(sinogram.shape, dtype=xp.complex64, device=device(sinogram))
    for a in range(na):
        freq_sino[a,...] = xp.conj(xp.fft.fftn(window * sinogram[a,...]))
    static *= window

    update_mask = xp.ones(projector.geometry.number_of_angles, dtype=xp.bool)
    du, dv = find_correlation_shift(freq_sino, static, update_mask)

    # Update geometry parameters
    projector.geometry.add_source_pixel_shift(du, dv)
    projector.geometry.add_detector_pixel_shift(du, dv)
    projector.geometry.regenerate_projection_matrices()
    projector.reset_geometry()

    return projector

def find_correlation_shift(sinogram: ArrayLike,              # sinogram: already conj(fft(window(x)))
                           reference_projection: ArrayLike,  # ref:      already          window(x)
                           update_mask: ArrayLike) -> tuple[list[int], list[int]]:
    """Find detector shift based on phase correlation method

    Reddy and Chatterji, "An FFT-based technique for translation, rotation, and scale-invariant image registration," 
    in IEEE Transactions on Image Processing, vol. 5, no. 8, pp. 1266-1271, Aug. 1996, doi: https://doi.org/10.1109/83.506761

    Args:
        sinogram (ArrayLike): Original measurement including detector shifts to be corrected.
            Required preprocessing: log conversion, windowing, 2D FFT, complex conjugate
        reference_projection (ArrayLike): Reprojection of the corrected reconstruction.
            Required preprocessing: log conversion, windowing
        update_mask (ArrayLike): List of booleans indicating if the specified view needs to be processed or not.

    Returns:
        tuple[list[int], list[int]]: List of integer pixel shifts in u and v directions.
    """
    shift_u = []
    shift_v = []

    na, nu, nv = sinogram.shape
    xp = array_namespace(sinogram)

    for a in range(na):

        if update_mask[a]:

            temp  = xp.fft.fftn(reference_projection[a,...])
            temp *= sinogram[a,...]
            corr  = xp.abs(xp.fft.ifftn(temp))

            id_max = xp.argmax(corr)
            du = id_max // nv
            dv = id_max  % nv
            if du > nu/2: du -= nu
            if dv > nv/2: dv -= nv

            #print("Angle {}: du={}, dv={}".format(a, du, dv))

        else:

            du = 0
            dv = 0

        shift_u.append(int(du))
        shift_v.append(int(dv))

    return shift_u, shift_v
