import numpy as np
from .geometry import Geometry
from ambr import Modality

### Geometry reference frame
#
# - The center rotation is the center of the coordinate system
# - The source position for angle 0* is on the positive x-axis
# - The first detector element is located at the smallest y-coordinate
# - The coordinate system is right-handed
# - All units are in cm
#

class Geometry3D(Geometry):
    """3D system geometry description for simulation and reconstruction.

    See source file for information on geometry coordinate system.

    ### Input dictionary elements:
    source: coordinate of the x-ray source at 0* ([x,y,z], np.float32)
    det_off: coordinates of the detector corner for index [0,0]
    vector_u: vector from detector corner to the opposite corner along the first axis
    vector_v: vector from detector corner to the opposite corner along the second axis
    projsize: projection data size (number of angles, pixels in u-direction, pixels in v-direction, integer)
    volsize: volume dimensions ([nx,ny,nz],integer)
    voxsize: volume voxel size ([dx,dy,dz],np.float32)
    vox_off: coordinate of volume bottom left corner ([x0,y0,z0],np.float32)
    src_fix: do not apply rotation to source if TRUE (e.g. for projection of objects attached to source)
    det_fix: do not apply rotation to detector if TRUE (e.g. for DBT)

    ### Parent class dictionary elements:
    sys_type: instance of ambr.Modality enumerator  
    angles: array of projection angles (np.double)

    ### Parent class properties:
    systype
        Modality enumerator instance for the system.
    number_of_angles
        List of angles in the geometry description.
    geometry_parameters
        Dictionary containing all information to recreate the current geometry instance.
    projection_size
        Returns array with projection data dimensions.
    volume_size
        Returns array with data volume dimensions.
    """
    def __init__(self, geom_dict: dict):
        super().__init__(geom_dict)
        if self._systype in [Modality.CBCT, Modality.BCT, Modality.CT]:
            det_fix_default = False
        elif self._systype == Modality.DBT:
            det_fix_default = True
        else:
            raise ValueError("Geometry3D: undefined modality: {}".format(self._systype))

        self._source   = geom_dict.get("source", np.array([65.0, 0.0, 0.0]))
        self._det_off  = geom_dict.get("det_off",  np.array([-27.3, -20.0,   0.0]))
        self._vector_u = geom_dict.get("vector_u", np.array([  0.0,  40.0,   0.0]))
        self._vector_v = geom_dict.get("vector_v", np.array([  0.0,   0.0,  20.0]))
        self._projsize = geom_dict.get("projsize", np.array([self.number_of_angles,512,256]))
        self._volsize  = geom_dict.get("volsize",  np.array([128,128,128]))
        self._voxsize  = geom_dict.get("voxsize",  np.array([0.1,0.1,0.1]))
        self._vox_off  = geom_dict.get("vox_off",  np.array([-6.4, -6.4, 0.0]))
        self._src_fix  = geom_dict.get("src_fix", False)
        self._det_fix  = geom_dict.get("det_fix", det_fix_default)

        self._projm  = None
        self._src_su_cm = np.zeros(self.number_of_angles, dtype=np.float32)
        self._src_sv_cm = np.zeros(self.number_of_angles, dtype=np.float32)
        self._det_su_cm = np.zeros(self.number_of_angles, dtype=np.float32)
        self._det_sv_cm = np.zeros(self.number_of_angles, dtype=np.float32)

        # Reassemble corners form offset + vectors
        corner0 = self._det_off
        corner1 = self._det_off + self._vector_v
        corner2 = self._det_off + self._vector_u + self._vector_v
        corner3 = self._det_off + self._vector_u
        self._detector = np.array([corner0,corner1,corner2,corner3])

        self._cl_det_f = np.zeros([4,8,self._angles.size], dtype=np.float32, order='F')
        self._cl_src_f = np.zeros([4,  self._angles.size], dtype=np.float32, order='F')
        self._cl_size_img   = np.zeros(4,dtype=np.uint32)
        self._cl_size_sino  = np.zeros(4,dtype=np.uint32)
        self._cl_img_offset = np.zeros(4,dtype=np.float32)
        self._cl_vox_size   = np.zeros(4,dtype=np.float32)

        self._generate_dictionary()
        self._generate_rotated_positions()   # Generate source-detector coordinates for all projection angles
        self._add_position_shifts()          # Add custom shift to source & detector positions
        self._generate_projection_matrices() # Generate projection matrices

        # Initialize subsets
        self.create_subsets(0)

    def _generate_dictionary(self):
        self._gdict["source"]   = self._source
        self._gdict["detector"] = self._detector
        self._gdict["det_off"]  = self._det_off
        self._gdict["vector_u"] = self._vector_u
        self._gdict["vector_v"] = self._vector_v
        self._gdict["projsize"] = self._projsize
        self._gdict["volsize"]  = self._volsize
        self._gdict["voxsize"]  = self._voxsize
        self._gdict["vox_off"]  = self._vox_off
        self._gdict["src_fix"]  = self._src_fix
        self._gdict["det_fix"]  = self._det_fix

        self._cl_size_img[:3]   = self._volsize.astype(np.uint32)
        self._cl_img_offset[:3] = self._vox_off.astype(np.float32)
        self._cl_vox_size[:3]   = self._voxsize.astype(np.float32)
        self._cl_size_sino[0]   = self._projsize[1].astype(np.uint32)
        self._cl_size_sino[1]   = self._projsize[2].astype(np.uint32)
        self._cl_size_sino[2]   = self._projsize[0].astype(np.uint32)

    def add_source_pixel_shift(self, source_pixel_shift_du, source_pixel_shift_dv) -> None:
        self._src_su_cm += np.asarray(source_pixel_shift_du) * self.pixel_size[0]
        self._src_sv_cm += np.asarray(source_pixel_shift_dv) * self.pixel_size[1]
        return None

    def add_detector_pixel_shift(self, detector_pixel_shift_du, detector_pixel_shift_dv) -> None:
        self._det_su_cm += np.asarray(detector_pixel_shift_du) * self.pixel_size[0]
        self._det_sv_cm += np.asarray(detector_pixel_shift_dv) * self.pixel_size[1]
        return None

    def reduce_detector_size(self, new_u0, new_u1, new_v0, new_v1) -> None:
        _, old_nu, old_nv = self.projection_size

        self._det_off += new_u0 * self._vector_u / old_nu
        self._det_off += new_v0 * self._vector_v / old_nv

        new_nu = new_u1 - new_u0
        new_nv = new_v1 - new_v0

        self._vector_u *= new_nu / old_nu
        self._vector_v *= new_nv / old_nv
        self._projsize  = np.array([self.number_of_angles,new_nu,new_nv])

        # Reassemble corners form offset + vectors
        corner0 = self._det_off
        corner1 = self._det_off + self._vector_v
        corner2 = self._det_off + self._vector_u + self._vector_v
        corner3 = self._det_off + self._vector_u
        self._detector = np.array([corner0,corner1,corner2,corner3])

        self._generate_dictionary()
        return None

    def reduce_volume_size(self, new_x0, new_x1, new_y0, new_y1, new_z0, new_z1) -> None:
        new_nx = new_x1 - new_x0
        new_ny = new_y1 - new_y0
        new_nz = new_z1 - new_z0
        self._volsize = np.array([new_nx,new_ny,new_nz])

        x0, y0, z0 = self._vox_off
        dx, dy, dz = self.voxel_size
        new_x0 = new_x0 * dx + x0
        new_y0 = new_y0 * dy + y0
        new_z0 = new_z0 * dz + z0
        self._vox_off = np.array([new_x0,new_y0,new_z0])

        self._generate_dictionary()
        return None

    def regenerate_projection_matrices(self) -> None:
        self._generate_rotated_positions()   # Generate source-detector coordinates for all projection angles
        self._add_position_shifts()          # Add custom shift to source & detector positions
        self._generate_projection_matrices() # Generate projection matrices
        return None

    def _detector_group(self, factor: tuple[int]):
        remainder = self._projsize[1] % factor[0] + self._projsize[2] % factor[1]
        if remainder == 0:
            self._projsize[1] //= factor[0]
            self._projsize[2] //= factor[1]
        else:
            raise ValueError("Geometry3D: regrid remainder: {}, {}".format(self._projsize, factor))
        return None

    def _detector_split(self, factor: tuple[int]):
        self._projsize[1] *= factor[0]
        self._projsize[2] *= factor[1]
        return None

    def _volume_group(self, factor: tuple[int]):
        remainder = np.sum(self._volsize % factor)
        if remainder == 0:
            self._volsize[0] //= factor[0]
            self._volsize[1] //= factor[1]
            self._volsize[2] //= factor[2]
            self._voxsize[0]  *= factor[0]
            self._voxsize[1]  *= factor[1]
            self._voxsize[2]  *= factor[1]
        else:
            raise ValueError("Geometry3D: regrid remainder: {}, {}".format(self._volsize, factor))
        return None

    def _volume_split(self, factor: tuple[int]):
        self._volsize[0] *= factor[0]
        self._volsize[1] *= factor[1]
        self._volsize[2] *= factor[2]
        self._voxsize[0] /= factor[0]
        self._voxsize[1] /= factor[1]
        self._voxsize[2] /= factor[1]
        return None

    def _generate_rotated_positions(self):

        src_rot = np.zeros_like(self._source)
        det_rot = np.zeros_like(self._detector)

        for idx, aa in np.ndenumerate(self._angles):

            if self._src_fix:
                src_rot = self._source
            else:
                src_rot[0] = np.cos(aa) * self._source[0] - np.sin(aa) * self._source[1]
                src_rot[1] = np.sin(aa) * self._source[0] + np.cos(aa) * self._source[1]
                src_rot[2] = self._source[2]

            if self._det_fix:
                det_rot = self._detector
            else:
                det_rot[:,0] = np.cos(aa) * self._detector[:,0] - np.sin(aa) * self._detector[:,1]
                det_rot[:,1] = np.sin(aa) * self._detector[:,0] + np.cos(aa) * self._detector[:,1]
                det_rot[:,2] = self._detector[:,2]

            self._cl_src_f[:3,   idx] = src_rot.reshape(3,1)
            self._cl_det_f[:3,:4,idx] = det_rot.T.reshape(3,4,1)

        return self._cl_src_f, self._cl_det_f

    def _add_position_shifts(self):

        src_rot = np.zeros_like(self._source)
        det_rot = np.zeros_like(self._detector)

        for idx, aa in np.ndenumerate(self._angles):

            # Get current positions
            src_rot = self._cl_src_f[:3,   idx].squeeze()
            det_rot = self._cl_det_f[:3,:4,idx].squeeze()

            # Determine shift direction
            du  = (det_rot[:,3] - det_rot[:,0])
            du /= np.linalg.norm(du)
            dv  = (det_rot[:,1] - det_rot[:,0])
            dv /= np.linalg.norm(dv)

            # Apply custom shift
            src_rot += self._src_su_cm[idx] * du + self._src_sv_cm[idx] * dv
            det_rot[:,0] += self._det_su_cm[idx] * du + self._det_sv_cm[idx] * dv
            det_rot[:,1] += self._det_su_cm[idx] * du + self._det_sv_cm[idx] * dv
            det_rot[:,2] += self._det_su_cm[idx] * du + self._det_sv_cm[idx] * dv
            det_rot[:,3] += self._det_su_cm[idx] * du + self._det_sv_cm[idx] * dv

            # Store shifted coordinates
            self._cl_src_f[:3,   idx] = src_rot.reshape(3,1)
            self._cl_det_f[:3,:4,idx] = det_rot.reshape(3,4,1)

        return self._cl_src_f, self._cl_det_f

    def _generate_projection_matrices(self) -> list:
        """Precompute geometric information for use in projector code

        Projection matrix computation: https://docs.opencv.org/3.4/d9/d0c/group__calib3d.html

        Returns:
            list: List with geometric information for each projection angle
        """    
        projection_matrix = []

        for idx, aa in np.ndenumerate(self._angles):

            src_rot = self._cl_src_f[:3,   idx].squeeze()
            det_rot = self._cl_det_f[:3,:4,idx].squeeze()

            ##### Calculate projection (camera) matrix
            src_p = src_rot
            det_c = det_rot[:,0]
            det_u = det_rot[:,3] - det_c
            det_v = det_rot[:,1] - det_c

            det_n = np.cross(det_u, det_v)

            rot_x = det_u / np.linalg.norm(det_u)
            rot_y = det_v / np.linalg.norm(det_v)
            rot_z = det_n / np.linalg.norm(det_n)

            # Find principal point on detector
            focus_len = np.dot(src_p-det_c,rot_z) # Focus length / distance from source to detector
            pcp_point = src_p - focus_len * rot_z # Detector principal point

            # Transformation Camera -> Detector
            fu = - focus_len * self._projsize[1] / np.linalg.norm(det_u)
            fv = - focus_len * self._projsize[2] / np.linalg.norm(det_v)
            px = np.dot(rot_x, (pcp_point - det_c)) * self._projsize[1] / np.linalg.norm(det_u)
            py = np.dot(rot_y, (pcp_point - det_c)) * self._projsize[2] / np.linalg.norm(det_v)

            K = np.array([[fu, 0., px],
                          [0., fv, py],
                          [0., 0., 1.]])

            # Transformation World -> Camera
            R  = np.vstack((rot_x,rot_y,rot_z))
            t  = np.matmul(R, -src_p)
            Rt = np.column_stack((R,t))

            # Generate combined camera matrix
            cm = np.matmul(K, Rt)

            ##### Calculate scene traversal direction
            idr = np.where(np.abs(rot_z) == np.abs(rot_z).max())[0][0]
            ray = np.zeros(3, dtype=np.int32)
            ray[idr] = np.int32(np.sign(rot_z[idr]))

            ##### Camera matrix for projection

            # Inverse of camera matrix for backprojection
            iK  = -focus_len*np.linalg.inv(K)
            iKt = np.column_stack((iK,np.array([0,0,0])))
            iR  = np.linalg.inv(R)
            icm = np.matmul(iR,iKt)

            # Find principal point on volume edge + half voxel shift in traversed direction
            shift_off = self._vox_off + 0.5 * self._voxsize * np.abs(ray)
            focus_vol = np.dot(src_p - shift_off, ray) # Focus length / distance from source to volume edge
            princ_vol = src_p - focus_vol * ray        # Volume edge principal point

            # Transformation World -> Volume entry (factor 2 helps avoid branching on GPU)
            vf =  - ray[idr] * focus_vol  / self._voxsize * 2
            vp =  (princ_vol - shift_off) / self._voxsize * 2

            if    ray[0] != 0: K = np.array([[  1.0,   0.0,   0.0], [vp[1], vf[1],   0.0], [vp[2],   0.0, vf[2]]])
            elif  ray[1] != 0: K = np.array([[vf[0], vp[0],   0.0], [  0.0,   1.0,   0.0], [  0.0, vp[2], vf[2]]])
            elif  ray[2] != 0: K = np.array([[vf[0],   0.0, vp[0]], [  0.0, vf[1], vp[1]], [  0.0,   0.0,   1.0]])
            else: raise ValueError("Projection ray direction not found.")

            cmb = np.matmul(K,icm)

            # Add source position in volume index coordinates to last matrix column
            cmb[:,3]  = (src_p - self._vox_off) / self._voxsize

            ##### Ordering of projected corners
            c000 = [0.0, 0.0, 0.0, 1.0]
            c001 = [0.0, 0.0, 1.0, 1.0]
            c010 = [0.0, 1.0, 0.0, 1.0]
            c100 = [1.0, 0.0, 0.0, 1.0]
            c011 = [0.0, 1.0, 1.0, 1.0]
            c101 = [1.0, 0.0, 1.0, 1.0]
            c110 = [1.0, 1.0, 0.0, 1.0]
            c111 = [1.0, 1.0, 1.0, 1.0]

            p000 = np.matmul(cm, c000)
            p001 = np.matmul(cm, c001)
            p010 = np.matmul(cm, c010)
            p100 = np.matmul(cm, c100)
            p011 = np.matmul(cm, c011)
            p101 = np.matmul(cm, c101)
            p110 = np.matmul(cm, c110)
            p111 = np.matmul(cm, c111)

            p000 /= p000[2]
            p001 /= p001[2]
            p010 /= p010[2]
            p100 /= p100[2]
            p011 /= p011[2]
            p101 /= p101[2]
            p110 /= p110[2]
            p111 /= p111[2]

            sort_u = np.argsort([p000[0],p001[0],p010[0],p100[0],p011[0],p101[0],p110[0],p111[0]])
            sort_v = np.argsort([p000[1],p001[1],p010[1],p100[1],p011[1],p101[1],p110[1],p111[1]])

            #### Append source position / focus length information to camera matrix
            src_ray = np.append(src_p, -focus_len*focus_len)
            cm = np.vstack((cm, src_ray))

            pm = {"angle": aa, "source": np.copy(src_rot), "detcorners": np.copy(det_rot), "ray": np.copy(np.abs(ray)),
                  "camera": np.copy(cm), "inverse": np.copy(cmb), "sort_u": np.copy(sort_u), "sort_v": np.copy(sort_v)}
      
            projection_matrix.append(pm)

        self._projm = projection_matrix
        return projection_matrix

    @property
    def source_position(self) -> tuple:
        return tuple(np.float32(self._source))

    @property
    def projection_size(self) -> tuple:
        return tuple(self._projsize)

    @property
    def pixel_size(self) -> tuple:
        du = np.linalg.norm(self._vector_u)/self._projsize[1]
        dv = np.linalg.norm(self._vector_v)/self._projsize[2]
        return (du, dv)

    @property
    def vector_u(self) -> tuple:
        return tuple(np.float32(self._vector_u/self.projection_size[1]))

    @property
    def vector_v(self) -> tuple:
        return tuple(np.float32(self._vector_v/self.projection_size[2]))

    @property
    def detector_offset(self) -> tuple:
        return tuple(np.float32(self._det_off))

    @property
    def volume_size(self) -> tuple:
        return tuple(self._volsize)

    @property
    def volume_offset(self) -> tuple:
        return tuple(self._vox_off)

    @property
    def voxel_size(self) -> tuple:
        return tuple(self._voxsize)

    @property
    def fbp_weight(self) -> float:
        magnification = self._source[0] / (self._source[0] - self._det_off[0])
        cone_spacing  = np.linalg.norm(self._vector_v) / self.projection_size[2]
        volume_weight = self.number_of_angles * np.prod(self._voxsize)
        return magnification * cone_spacing / volume_weight

__all__ = ['Geometry3D']
