import numpy as np
from ambr import Modality

### Geometry reference frame
#
# - The center rotation is the center of the coordinate system
# - The source position for angle 0* is on the positive x-axis
# - The first detector element is located at the smallest y-coordinate
# - The coordinate system is right-handed
# - All units are in cm
#

class Geometry:
    """Base system geometry description for simulation and reconstruction.

    See source file for information on geometry coordinate system.

    ### Class initialization dictionary elements:
    sys_type: instance of ambr.Modality enumerator
    angles:   array of projection angles (np.double)

    ### Properties:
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
        self._gdict   = {}
        self._systype = geom_dict.get("sys_type", Modality.CBCT)
        self._angles  = geom_dict.get("angles", np.linspace(0.0, 2*np.pi, 180, endpoint=False, dtype=np.float64))
        self._timing  = geom_dict.get("timing", np.zeros(self._angles.size, dtype=np.float32))
        self._subsets = None
        self._subsize = None

        self._gdict["sys_type"] = self._systype
        self._gdict["angles"]   = self._angles
        self._gdict["timing"]   = self._timing

    @property
    def angles(self) -> np.ndarray:
        return self._angles

    @property
    def timing(self) -> np.ndarray:
        return self._timing

    @property
    def number_of_angles(self) -> int:
        return self._angles.size

    @property
    def systype(self) -> Modality:
        return self._systype

    @property
    def geometry_parameters(self) -> dict:
        return self._gdict

    @property
    def projection_size(self) -> tuple:
        return tuple([self._angles.size])

    @property
    def volume_size(self) -> tuple:
        return tuple([1])

    @property
    def subsets(self) -> list:
        return self._subsets

    @property
    def subset_size(self) -> tuple:
        if self._subsize is None:
            return self.projection_size
        else:
            return self._subsize

    @property
    def subset0_ijk(self) -> tuple[int]:
        return 0, self.number_of_angles, len(self.subsets)

    @property
    def subset0_slice(self) -> slice:
        return slice(0, self.number_of_angles, len(self.subsets))

    def create_subsets(self, number_of_subsets: int) -> None:
        """Create a sequence of subsets for the current geometry

        Create an array containing the indices of a series of subsets where all angles 
        are spaced as far apart as possible within the set and between consecutive sets. 
        This is needed to implement the ordered subset algorithm described in:

        "Hudson and Larkin, "Accelerated image reconstruction using ordered subsets of projection data."
        IEEE Trans. Med. Imaging 13 (1994), 601-609.

        Args:
            number_of_subsets (int): Number of subsets to generate
        """
        self._subsets = []
        included_mask = np.zeros(self.number_of_angles, dtype=int)

        # No subsets => all angles in one subset
        if number_of_subsets is None: number_of_subsets = 1
        if number_of_subsets == 0:    number_of_subsets = 1

        na_in_set = self.number_of_angles // number_of_subsets
        remainder = self.number_of_angles %  number_of_subsets

        for ii in range(number_of_subsets):

            # determine offset for current subset by finding angles furthest from all previous subsets
            if ii == 0:
                offset = 0
            else:
                tmp = np.copy(included_mask[0:number_of_subsets])
                acc = np.copy(tmp)
                while np.min(tmp) == 0:
                    tmp += np.roll(tmp,  1)
                    tmp += np.roll(tmp, -1)
                    tmp  = np.clip(tmp, 0, 1)
                    acc += tmp

                # If there are multiple options equally distant from previous angles, somehow select one.
                # Copied from old IDL implementation, and not clear why this process was used.
                idm = np.argwhere(acc == np.min(acc))
                if len(idm) > 1:
                    prv = [idx[0]-number_of_subsets,idx[0]]
                    if len(idx) > 1:
                        prv.append(idx[1])
                    idx = idm * 0
                    for jj in range(len(idm)):
                        idx[jj] = np.min(np.abs(idm[jj]-prv))
                    idm = idm[np.where(idx == np.max(idx))]
                offset = idm.flatten()[0]

            # Generate indices with selected offset
            idx = np.arange(na_in_set+1, dtype=int) * number_of_subsets + offset
            if remainder > 0 and np.max(idx) < self.number_of_angles:
                remainder -= 1
            else:
                idx = idx[0:-1]

            # Mark angles assigned to subset
            included_mask[idx] += 1

            # Set dimension of subset projection
            subset_shape = np.asarray(self.projection_size)
            subset_shape[0] = len(idx)
            if ii == 0: self._subsize = tuple(subset_shape)

            # Assign data to output list
            subset_slice = slice(offset, self.number_of_angles, number_of_subsets)
            output_slice = slice(len(idx))
            s = {"index": np.copy(idx), "offset": offset, "len": len(idx), "slice": subset_slice, "size": output_slice}
            self._subsets.append(s)

        # Check if subsets cover all angles
        if max(included_mask) > 1 or min(included_mask) < 1:
            raise ValueError("Subset generation failed, nra: {}, nrs: {}".format(self.number_of_angles,number_of_subsets))

        return None

    def regrid(self, direction: str, volume_factor: tuple[int], detector_factor: tuple[int]) -> None:
        """Regrid the projection and/or detector data sizes.

        Modifies the projector and underlying geometry instances to match the updated data shapes.

        Args:
            direction (str): One of {"group", "split"} 
            volume_factor (tuple[int]): Volume binning factor for each dimension.
            detector_factor (tuple[int]): Detector binning factor for each dimension.

        Raises:
            ValueError: Original shape must be an integer multiple of the new shape.
        """
        if direction in {'group'}: 
            self._detector_group(detector_factor)
            self._volume_group(volume_factor)
        elif direction in {'split'}:
            self._detector_split(detector_factor)
            self._volume_split(volume_factor)
        else:
            raise ValueError

        self._generate_dictionary()
        self._generate_projection_matrices()

        if self._subsize is not None:
            subset_shape = np.asarray(self.projection_size)
            subset_shape[0] = len(self.subsets[0]["index"])
            self._subsize = tuple(subset_shape)

        return None
