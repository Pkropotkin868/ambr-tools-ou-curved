import os, yaml
import numpy as np

from ambr import Geometry, Geometry2D, Geometry3D
from ambr import Spectrum, ScanSpectrum
from ambr import modality

class System():
    """First version of parameter setup from yml input files."""

    def __init__(self, yml_file: str):
        self._system_id   = None
        self._system_desc = None
        self._ndim  = 0
        self._time  = False
        self._gdict = {}
        self._sdict = {}
        self.overwrite(yml_file)

        self._tmp_scanspectrum = None

    def overwrite(self, yml_file: str = None, overwrite_dict: dict = None) -> None:
        """Overwrite parameter values from input yml or dictionary."""

        if isinstance(yml_file, str) and isinstance(overwrite_dict, dict):
            raise ValueError("ModalitySetup: only one input allowed for overwrite method.")

        if isinstance(yml_file, str):
            # Find and load data from file
            fn_yml = os.path.join(os.path.dirname(__file__), "data", "systems",  yml_file.lower()+".yml")
            if not os.path.isfile(fn_yml):
                fn_yml = yml_file
            with open(fn_yml, 'r', encoding='utf-8') as stream:
                try:
                    overwrite_dict = yaml.safe_load(stream)
                except yaml.YAMLError as exc:
                    print(exc)

        if isinstance(overwrite_dict, dict):
            self._load_yml_dict(overwrite_dict)
        else:
            raise ValueError("ModalitySetup: '{}' is not a valid input file.".format(yml_file))

    def write2yml(self, yml_file: str) -> None:
        """Write current parameter set to yml output file."""
        yml_dict = self._export_yml_dict()
        with open(yml_file, 'w', encoding='utf-8') as stream:
            try:
                yaml.safe_dump(yml_dict, stream)
            except yaml.YAMLError as exc:
                print(exc)

    @property
    def geometry_dict(self) -> dict:
        """Dictionary containing parameters to setup Geometry class."""
        return self._gdict

    @property
    def spectrum_dict(self) -> dict:
        """Dictionary containing parameters to setup Spectrum class."""
        return self._sdict

    @property
    def geometry(self) -> Geometry:
        """Geometry instance based on the previously provided input parameters."""
        if self._ndim == 3:
            return Geometry3D(self._gdict)
        elif self._ndim == 2:
            return Geometry2D(self._gdict)
        elif self._ndim == 1:
            return Geometry(self._gdict)
        else:
            raise ValueError("ModalitySetup: {} not a valid number of dimensions.".format(self._ndim))

    @property
    def spectrum(self) -> ScanSpectrum:
        """ScanSpectrum instance based on the previously provided input parameters."""
        # TODO: Generate ScanSpectrum dict
        return self._tmp_scanspectrum

    def set_scanspectrum(self, scanspectrum: ScanSpectrum):
        self._tmp_scanspectrum = scanspectrum

    def shift_detector(self, pixels_x: np.floating = 0.0, pixels_y: np.floating = 0.0) -> None:
        """Shift the detector center by a (partial) number of pixels.

        pixels_x: shift along the first detector dimension
        ixels_y: shift along the second detector dimension
        """
        raise NotImplementedError

    def collimate_detector(self, pixels_x0: np.unsignedinteger = 0, 
                                 pixels_x1: np.unsignedinteger = 0,
                                 pixels_y0: np.unsignedinteger = 0,
                                 pixels_y1: np.unsignedinteger = 0,
                          ) -> None:
        """Collimate detector size by a number of pixels at the specified border.

        pixels_x0: at the start of the first detector dimension
        pixels_x1: at the end of the first detector dimension 
        pixels_y0: at the start of the second detector dimenstion
        pixels_y0: at the end of the second detector dimenstion
        """

        if not self._gdict["sys_type"].has_flat_detector:
            raise ValueError("collimate_detector: only applicable to flat detectors.")

        if self._ndim == 2:
            if pixels_y0 != 0 or pixels_y1 != 0:
                raise ValueError("collimate_detector: cannot collimate 2nd dimension of 1D detector.")
            if self._gdict["det_nx"] - pixels_x0 - pixels_x1 < 1: 
                raise ValueError("collimate_detector: detector size must be > 0 after collimation.")

            self._gdict["det_x0"] = self._gdict["det_x0"] + pixels_x0 * self._gdict["det_x1"] / self._gdict["det_nx"]
            self._gdict["det_y0"] = self._gdict["det_y0"] + pixels_x0 * self._gdict["det_y1"] / self._gdict["det_nx"]
            self._gdict["det_x1"] = self._gdict["det_x1"] * (self._gdict["det_nx"] - pixels_x0 - pixels_x1) / self._gdict["det_nx"]
            self._gdict["det_y1"] = self._gdict["det_y1"] * (self._gdict["det_nx"] - pixels_x0 - pixels_x1) / self._gdict["det_nx"]
            self._gdict["det_nx"] = self._gdict["det_nx"] - pixels_x0 - pixels_x1

        elif self._ndim == 3:
            temp_projsize = self._gdict["projsize"]

            if temp_projsize[1] - pixels_x0 - pixels_x1 < 1: 
                raise ValueError("collimate_detector: detector size (U) must be > 0 after collimation.")
            if temp_projsize[2] - pixels_y0 - pixels_y1 < 1: 
                raise ValueError("collimate_detector: detector size (V) must be > 0 after collimation.")

            det_c = self._gdict["det_off"]
            det_u = self._gdict["vector_u"]
            det_v = self._gdict["vector_v"]

            det_c += pixels_x0 * det_u / temp_projsize[1]
            det_c += pixels_y0 * det_v / temp_projsize[2]
            det_u *= (temp_projsize[1] - pixels_x0 - pixels_x1) / temp_projsize[1]
            det_v *= (temp_projsize[2] - pixels_y0 - pixels_y1) / temp_projsize[2]

            temp_projsize[1] -= pixels_x0 + pixels_x1
            temp_projsize[2] -= pixels_y0 + pixels_y1

            self._gdict["det_off"]  = det_c
            self._gdict["vector_u"] = det_u
            self._gdict["vector_v"] = det_v
            self._gdict["projsize"] = temp_projsize

        else: # Number of dimensions not set
            raise ValueError("collimate_detector: only applicable for 2D or 3D geometries.")

    def _load_yml_dict(self, yml_dict: dict) -> None:
        # Basic parameters
        if "system_id"   in yml_dict: self._system_id   = yml_dict["system_id"]
        if "description" in yml_dict: self._system_desc = yml_dict["description"]

        if "geometry" in yml_dict: temp_dict_geometry = yml_dict["geometry"]
        if "physics"  in yml_dict: temp_dict_physics  = yml_dict["physics"]
        if "sampling" in yml_dict: temp_dict_sampling = yml_dict["sampling"]
        if "timing"   in yml_dict: temp_dict_timing   = yml_dict["timing"]
        if "timing"   in yml_dict: self._time = True

        if "modality"   in yml_dict: self._gdict["sys_type"] = modality.create_from_string(yml_dict["modality"])
        if "dimensions" in temp_dict_geometry: self._ndim = temp_dict_geometry["dimensions"]

        # Get 1D geometry parameters    
        if "angles" in temp_dict_geometry:
            temp_dict_angles = temp_dict_geometry["angles"]
            if "data" in temp_dict_angles:
                temp_data = temp_dict_angles["data"]
            else:
                raise ValueError("System setup: no data given for angles input.")

            if "is_list" in temp_dict_angles:
                if temp_dict_angles["is_list"]:
                    temp_angles = np.array(temp_data, dtype=np.float64)
                else:
                    temp_angles = np.linspace(temp_data[0], temp_data[0]+temp_data[1]*temp_data[2], temp_data[2], endpoint=False, dtype=np.float64)
            else:
                raise ValueError("System setup: data format not given for angles input.")

            if "is_degrees" in temp_dict_angles:
                if temp_dict_angles["is_degrees"]: temp_angles *= np.pi / 180.0
            else:
                raise ValueError("System setup: no units given for angles input.")
            self._gdict["angles"] = temp_angles

            if "projsize" in self._gdict:
                self._gdict["projsize"][0] = temp_angles.size
            else:
                self._gdict["projsize"] = np.array([temp_angles.size,1,1])

        # Get 2D geometry parameters / source, volume, detector
        if self._ndim == 2:
            if "source" in temp_dict_geometry:
                temp_dict_source = temp_dict_geometry["source"]
                if "position" in temp_dict_source:
                    self._gdict["src_xx"] = temp_dict_source["position"]

            if "volume" in temp_dict_geometry:
                temp_dict_volume = temp_dict_geometry["volume"]
                if "size" in temp_dict_volume:
                    self._gdict["volnx"] = temp_dict_volume["size"][0]
                    self._gdict["volny"] = temp_dict_volume["size"][1]
                if "voxel" in temp_dict_volume:
                    self._gdict["voldx"] = temp_dict_volume["voxel"][0]
                    self._gdict["voldy"] = temp_dict_volume["voxel"][1]
                if "offset" in temp_dict_volume:
                    self._gdict["volx0"] = temp_dict_volume["offset"][0]
                    self._gdict["voly0"] = temp_dict_volume["offset"][1]

            if "detector" in temp_dict_geometry:
                temp_dict_detector = temp_dict_geometry["detector"]
                if "size" in temp_dict_detector:
                    self._gdict["det_nx"] = temp_dict_detector["size"]
                if "corner" in temp_dict_detector:
                    self._gdict["det_x0"] = temp_dict_detector["corner"][0]
                    self._gdict["det_y0"] = temp_dict_detector["corner"][1]
                if "vector_u" in temp_dict_detector:
                    self._gdict["det_x1"] = temp_dict_detector["vector_u"][0]
                    self._gdict["det_y1"] = temp_dict_detector["vector_u"][1]

        # Get 3D geometry parameters
        if self._ndim == 3:
            if "source" in temp_dict_geometry:
                temp_dict_source = temp_dict_geometry["source"]
                if "position" in temp_dict_source:
                    self._gdict["source"] = np.array(temp_dict_source["position"])

            if "volume" in temp_dict_geometry:
                temp_dict_volume = temp_dict_geometry["volume"]
                if "size" in temp_dict_volume:
                    self._gdict["volsize"] = np.array(temp_dict_volume["size"])
                if "voxel" in temp_dict_volume:
                    self._gdict["voxsize"] = np.array(temp_dict_volume["voxel"])
                if "offset" in temp_dict_volume:
                    self._gdict["vox_off"] = np.array(temp_dict_volume["offset"])

            if "detector" in temp_dict_geometry:
                temp_dict_detector = temp_dict_geometry["detector"]
                if "size" in temp_dict_detector:
                    if "projsize" in self._gdict:
                        self._gdict["projsize"][1:] = np.array(temp_dict_detector["size"])
                    else:
                        self._gdict["projsize"] = np.insert(1,0,np.array(temp_dict_detector["size"]))
                if "corner" in temp_dict_detector:
                    self._gdict["det_off"] = np.array(temp_dict_detector["corner"])
                if "vector_u" in temp_dict_detector:
                    self._gdict["vector_u"] = np.array(temp_dict_detector["vector_u"])
                if "vector_v" in temp_dict_detector:
                    self._gdict["vector_v"] = np.array(temp_dict_detector["vector_v"])

        # TODO: Sampling, time sequence
        # TODO: Physics parameters

    def _export_yml_dict(self) -> dict:
        # TODO: Add export code
        pass

__all__ = ['System']
