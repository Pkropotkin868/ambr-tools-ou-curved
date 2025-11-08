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

class Geometry2D(Geometry):
    """2D system geometry description for simulation and reconstruction.

    See source file for information on geometry coordinate system.

    ###  Class initialization dictionary elements:
    det_nx: Number of detector elements
    det_x0: X-coordinate of the detector edge of the first pixel
    det_y0: Y-coordinate of the detector edge of the first pixel
    det_x1: X-component of vector from start to end of dectector
    det_y1: Y-component of vector from start to end of dectector
    src_xx: X-coordinate of the x-ray source at 0* (X>0, Y=0)
    volx0:  X-coordinate of bottom left corner
    voly0:  Y-coordinate of bottom left corner
    voldx:  Voxel size in x-direction
    voldy:  Voxel size in y-direction
    volnx:  Number of voxels in x-direction
    volny:  Number of voxels in y-direction

    ### Parent class dictionary elements:
    sys_type: instance of ambr.Modality enumerator
    angles:   array of projection angles (np.double)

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
        self._det_nx  = geom_dict.get("det_nx", 256)
        self._det_x0  = geom_dict.get("det_x0", -64.0)
        self._det_y0  = geom_dict.get("det_y0", -25.6)
        self._det_x1  = geom_dict.get("det_x1",   0.0)
        self._det_y1  = geom_dict.get("det_y1",  51.2)
        self._src_xx  = geom_dict.get("src_xx",  64.0)
        self._volx0   = geom_dict.get("volx0", -10.24)
        self._voly0   = geom_dict.get("voly0", -10.24)
        self._voldx   = geom_dict.get("voldx", 0.16)
        self._voldy   = geom_dict.get("voldy", 0.16)
        self._volnx   = geom_dict.get("volnx", 128)
        self._volny   = geom_dict.get("volny", 128)
        self._generate_dictionary()

        # Catch modalities with undefined 2D geometry setups
        if self._systype not in [Modality.BCT, Modality.CBCT, Modality.CT, Modality.DBT, Modality.PBCT]:
            raise ValueError("Geometry2D: undefined modality: {}".format(self._systype))

        # Generate source/detector grids
        self._srcxcor = None
        self._srcycor = None
        self._detxcor = None
        self._detycor = None
        self._generate_projection_matrices()

        # Initialize subsets
        self.create_subsets(0)

    def _detector_group(self, factor: tuple[int]):
        remainder = self._det_nx % factor[0]
        if remainder == 0:
            self._det_nx //= factor[0]
        else:
            raise ValueError("Geometry2D: regrid remainder: {}, {}".format(self._det_nx, factor))
        return None

    def _detector_split(self, factor: tuple[int]):
        self._det_nx *= factor[0]
        return None

    def _volume_group(self, factor: tuple[int]):
        remainder = self._volnx % factor[0] + self._volny % factor[1]
        if remainder == 0:
            self._volnx //= factor[0]
            self._volny //= factor[1]
            self._voldx  *= factor[0]
            self._voldy  *= factor[1]
        else:
            raise ValueError("Geometry2D: regrid remainder: {}, {}".format(self.volume_size, factor))
        return None

    def _volume_split(self, factor: tuple[int]):
        self._volnx *= factor[0]
        self._volny *= factor[1]
        self._voldx /= factor[0]
        self._voldy /= factor[1]
        return None

    def _generate_dictionary(self):
        self._gdict["det_nx"] = self._det_nx
        self._gdict["det_x0"] = self._det_x0
        self._gdict["det_y0"] = self._det_y0
        self._gdict["det_x1"] = self._det_x1
        self._gdict["det_y1"] = self._det_y1
        self._gdict["src_xx"] = self._src_xx
        self._gdict["volx0"]  = self._volx0
        self._gdict["voly0"]  = self._voly0
        self._gdict["voldx"]  = self._voldx
        self._gdict["voldy"]  = self._voldy
        self._gdict["volnx"]  = self._volnx
        self._gdict["volny"]  = self._volny

    def _generate_projection_matrices(self):
        # Detector edges
        det_x0 = self._det_x0
        det_x1 = self._det_x0 + self._det_x1
        det_y0 = self._det_y0
        det_y1 = self._det_y0 + self._det_y1

        # Source positions are identical for all geometries except parallel beam CT (PBCT)
        self._srcxcor = np.ascontiguousarray(np.full(self._det_nx+1, self._src_xx), dtype=np.float32)
        if self._systype == Modality.PBCT:
            self._srcycor = np.ascontiguousarray(np.linspace(det_y0, det_y1, self._det_nx+1), dtype=np.float32)
        else:
            self._srcycor = np.ascontiguousarray(np.zeros(self._det_nx+1), dtype=np.float32)

        # Detector positions are identical for all geometries except body CT (CT)
        if self._systype == Modality.CT:
            radius_c0 = np.sqrt((self._src_xx - det_x0)**2 + det_y0**2)
            radius_c1 = np.sqrt((self._src_xx - det_x1)**2 + det_y1**2)
            if np.isclose(radius_c0, radius_c1):
                radius   = (radius_c0 + radius_c1) / 2.0
                angle_c0 = np.arcsin(det_y0 / radius)
                angle_c1 = np.arcsin(det_y1 / radius)
                det_arc  = np.linspace(angle_c0, angle_c1, self._det_nx+1, dtype=np.double)
                self._detxcor = np.ascontiguousarray(self._src_xx - radius * np.cos(det_arc), dtype=np.float32)
                self._detycor = np.ascontiguousarray(               radius * np.sin(det_arc), dtype=np.float32)     
            else:
                raise ValueError("Geometry2D: CT detector corners are at different distance from source.")
        else:
            self._detxcor = np.ascontiguousarray(np.linspace(det_x0, det_x1, self._det_nx+1), dtype=np.float32)
            self._detycor = np.ascontiguousarray(np.linspace(det_y0, det_y1, self._det_nx+1), dtype=np.float32)

    @property
    def source_position(self) -> tuple:
        return tuple(np.float32([self._src_xx, 0.0]))

    @property
    def projection_size(self) -> tuple:
        return tuple([self._angles.size, self._det_nx])

    @property
    def pixel_size(self) -> float:
        return np.linalg.norm([self._det_x1,self._det_y1])/self._det_nx

    @property
    def vector_u(self) -> tuple:
        return tuple(np.float32(np.asarray([self._det_x1,self._det_y1])/self.projection_size[1]))

    @property
    def detector_offset(self) -> tuple:
        return tuple(np.float32([self._det_x0, self._det_y0]))

    @property
    def volume_size(self) -> tuple:
        return tuple([self._volnx, self._volny])

    @property
    def voxel_size(self) -> tuple:
        return (self._voldx, self._voldy)

    @property
    def fbp_weight(self) -> float:
        magnification = self._src_xx / (self._src_xx - self._det_x0)
        volume_weight = self.number_of_angles * self._voldx * self._voldy
        return magnification / volume_weight

__all__ = ['Geometry2D']
