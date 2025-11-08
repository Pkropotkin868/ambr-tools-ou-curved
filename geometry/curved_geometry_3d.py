import numpy as np
from .geometry_3d import Geometry3D
from ambr import Modality


class CylindricalDetectorGeometry(Geometry3D):
    """
    Defines the geometry for a cylindrical detector.
    This is the final, corrected version with consistent internal models.
    """

    def __init__(self, geom_dict: dict):
        """
        Store original geometry parameters.
        Build corrected virtual flat-panel dictionary and init base class.
        Generate reprojection LUT from corrected parameters.
        """
        self._original_geom = geom_dict.copy()

        # Build consistent flat-panel model for base class initialization.
        flat_panel_geom_dict = self._create_virtual_flat_panel_dict(self._original_geom)
        super().__init__(flat_panel_geom_dict)

        # Reprojection LUT derived from corrected geometry.
        self._reprojection_lut = self._generate_reprojection_lut(flat_panel_geom_dict)

    @property
    def reprojection_lut(self):
        """
        Expose reprojection LUT (curved pixel -> flat-panel coords).
        Shape: (n_u, n_v, 2) with channels (u_flat, v_flat).
        Read-only accessor for downstream projectors.
        """
        return self._reprojection_lut

    def _create_virtual_flat_panel_dict(self, original_geom_dict: dict) -> dict:
        """
        Derive virtual flat-panel parameters from cylindrical inputs.
        Enforce radius = source_x + isocenter_to_detector_dist for consistency.
        Compute effective panel size and basis vectors at isocenter plane.
        """

        geom = original_geom_dict.copy()
        geom['sys_type'] = Modality.CT
        geom['det_fix'] = False
        n_u, n_v = geom.get("n_u"), geom.get("n_v")

        # Radius anchored at source; arc centered on source.
        radius = geom["source"][0] + geom["isocenter_to_detector_dist"]
        geom["radius"] = radius

        u_size, v_size = geom.get("u_size"), geom.get("v_size")
        isocenter_dist = geom.get("isocenter_to_detector_dist")
        source_dist = geom.get("source")[0]
        sdd = source_dist + isocenter_dist

        # Arc-to-chord conversion at isocenter plane (u); axial magnification (v).
        #−isocenter_dist: chord = 2 * sdd * tan((arc / radius) / 2)
        effective_u_size = 2 * sdd * np.tan((u_size / radius) / 2.0)
        # Axial magnification: v′ = v * (sdd / source_dist).
        effective_v_size = v_size * sdd / source_dist

        # Flat-panel origin (corner) and basis vectors at isocenter plane (x = −isocenter_dist).
        geom['det_off'] = np.array([-isocenter_dist, -effective_u_size / 2.0, -effective_v_size / 2.0])
        geom['vector_u'] = np.array([0.0, effective_u_size, 0.0]) # Tangential direction (panel y).
        geom['vector_v'] = np.array([0.0, 0.0, effective_v_size]) # Axial direction (panel z).
        geom['projsize'] = np.array([len(geom["angles"]), n_u, n_v])

        # Type enforcement for downstream CUDA/NumPy code paths.
        for key in ['volsize', 'projsize']:
            if key in geom: geom[key] = np.asarray(geom[key], dtype=np.int32)
        for key in ['voxsize', 'vox_off', 'source', 'det_off', 'vector_u', 'vector_v']:
            if key in geom: geom[key] = np.asarray(geom[key], dtype=np.float32)

        return geom

    def _generate_reprojection_lut(self, corrected_geom_dict: dict):
        """
        Map curved-detector pixels to virtual flat-panel coordinates.
        Use source-centered arc model consistent with projection matrices.
        Return per-pixel (u_flat, v_flat) in panel index space.
        """
        n_u, n_v = self.projection_size[1], self.projection_size[2]
        radius = corrected_geom_dict.get("radius")
        u_size, v_size = corrected_geom_dict.get("u_size"), corrected_geom_dict.get("v_size")
        isocenter_dist = corrected_geom_dict.get("isocenter_to_detector_dist")
        src_pos = corrected_geom_dict.get("source")

        lut = np.zeros((n_u, n_v, 2), dtype=np.float32)
        flat_det_origin = self.detector_offset
        total_vec_u, total_vec_v = self._vector_u, self._vector_v
        vec_u_norm_sq = np.dot(total_vec_u, total_vec_u) # Precompute ||u||^2 for projection scalar.
        vec_v_norm_sq = np.dot(total_vec_v, total_vec_v) # Precompute ||v||^2 for projection scalar.

        # Axial and angular sampling across detector.
        v_coords = np.linspace(-v_size / 2.0, v_size / 2.0, n_v)
        u_angles = np.linspace(-u_size / radius / 2.0, u_size / radius / 2.0, n_u)

        # Source-centered detector arc; aligns with projection model.
        curved_x = src_pos[0] - radius * np.cos(u_angles)
        curved_y = src_pos[1] + radius * np.sin(u_angles)

        for i in range(n_u):
            # Build 3D points on curved detector line at fixed u.
            curved_det_points = np.zeros((n_v, 3), dtype=np.float32)
            curved_det_points[:, 0], curved_det_points[:, 1], curved_det_points[:, 2] = curved_x[i], curved_y[
                i], v_coords
            # Rays from source to curved detector points.
            ray_dirs = curved_det_points - src_pos

            # Intersect rays with flat-panel plane x = −isocenter_dist.
            denom = ray_dirs[:, 0]
            denom[np.abs(denom) < 1e-9] = 1e-9
            t = (-isocenter_dist - src_pos[0]) / denom
            intersection_points = src_pos + t[:, np.newaxis] * ray_dirs

            # Project intersection onto panel basis.
            vecs_from_origin = intersection_points - flat_det_origin
            u_flat = np.dot(vecs_from_origin, total_vec_u) / (vec_u_norm_sq + 1e-9)
            v_flat = np.dot(vecs_from_origin, total_vec_v) / (vec_v_norm_sq + 1e-9)

            # Scale normalized panel coords to pixel index space.
            lut[i, :, 0] = u_flat * n_u
            lut[i, :, 1] = v_flat * n_v

        return lut
