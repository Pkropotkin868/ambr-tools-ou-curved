from array_api_compat import array_namespace, device
from numpy.typing import ArrayLike
from ambr import Geometry, Geometry3D, Modality, MotionVectorField

class Projector:

    def __init__(self, geometry: Geometry, motion: MotionVectorField = None):
        self._geometry = geometry
        self._motion = motion
        # Namespace handling
        self._xp = None
        self._do_copy = True
        # Temporary data
        self._vol  = None
        self._sino = None
        # Shared warning message
        self._message = "Using {} arrays on {} in the {} projector is not optimal."
        self._warning = ""

    def set_namespace(self, image: ArrayLike) -> None:
        """Set projector internal parameters to handle the input array type.

        When the input array would require a copy operation to be processed by the projector
        a warning indicating that the array-projector combination is not optimal will be shown.

        Args:
            image (ArrayLike): Array instance for which to prepare the projector.
        """
        self._xp = array_namespace(image)
        self._do_copy = True
        if self.motion is not None:
            self.motion.set_namespace(image)
        # Assemble warning message
        array_name = self._xp.__name__.replace("array_api_compat.", "")
        class_name = self.__class__.__name__
        device_name = device(image)
        self._warning = self._message.format(array_name, device_name, class_name)

    def prepare_proj(self) -> None:
        return NotImplementedError

    def prepare_back(self) -> None:
        return NotImplementedError

    def reset_geometry(self) -> None:
        return NotImplementedError

    def proj(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, expmin: bool = False) -> float:
        """Forward projection operation

        Args:
            volume (ArrayLike): Forward projection input.
            sinogram (ArrayLike): Forward projection output.
            subset (dict, optional): Subset to be processed. Defaults to None to process all angles.
            expmin (bool, optional): Return exp(-sinogram) instead of sinogram. Defaults to False.
        """
        return NotImplementedError

    def back(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, method: str = 'set') -> float:
        """Backprojection operation

        Args:
            volume (ArrayLike): Backprojection output.
            sinogram (ArrayLike): Backprojection input.
            subset (dict, optional): Subset to be processed. Defaults to None to process all angles.
            method (str, optional): Choice of {'set', 'add', 'sub'}. Defaults to 'set'.
        """
        return NotImplementedError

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
        self.geometry.regrid(direction, volume_factor, detector_factor)
        self.reset_geometry()

    @property
    def geometry(self) -> Geometry:
        """System geometry description."""   
        return self._geometry

    @property
    def projection_size(self) -> tuple:
        """Projection data shape."""
        return self._geometry.projection_size

    @property
    def subset_size(self) -> tuple:
        """Projection subset data shape."""
        return self._geometry.subset_size

    @property
    def volume_size(self) -> tuple:
        """Reconstruction volume shape."""
        return self._geometry.volume_size

    @property
    def motion(self) -> MotionVectorField:
        """Motion vector field."""
        return self._motion

    def correct_detector_shift(self, sinogram: ArrayLike, reference: ArrayLike = None) -> Geometry:
        """Correct rigid motion by minimizing detector shift between measurement and reprojection.

        Args:
            sinogram (ArrayLike): Measured projection data in log-domain.
            reference (ArrayLike, optional): Reconstruction in reference position to match. Defaults to None.

        Raises:
            ValueError: Detector shift correction is only available for 3D geometries.

        Returns:
            Geometry: Geometry with detector shifts applied.
        """
        if type(self.geometry) is not Geometry3D:
            raise ValueError("Detector shift correction is only available for 3D geometries.")
        from ambr import precorrection
        precorrection._correct_detector_shift(self, sinogram, reference)
        return self.geometry

    def correct_tomosynthesis_angles(self, sinogram: ArrayLike) -> Geometry:
        """Correct projection angle positions by minimizing detector shift between measurement and reprojection.

        Args:
            sinogram (ArrayLike): Measured projection data in log-domain.

        Raises:
            ValueError: Angle position correction is only available for breast tomosynthesis geometries.
            ValueError: Tomosynthesis angle position correction is only available for 3D geometries.

        Returns:
            Geometry: Geometry with corrected projection angle positions.
        """
        if self.geometry.systype is not Modality.DBT:
            raise ValueError("Angle position correction is only available for breast tomosynthesis geometries.")
        if type(self.geometry) is not Geometry3D:
            raise ValueError("Tomosynthesis angle position correction is only available for 3D geometries.")
        from ambr import precorrection
        precorrection._correct_tomosynthesis_angles(self, sinogram)
        return self.geometry

    def estimate_motion_vector_field(self, sinogram: ArrayLike) -> MotionVectorField:
        """Estimate motion present in the measurement using diffeomorphic demons.

        Vercauteren et al., "Diffeomorphic demons: Efficient non-parametric image registration,"
        NeuroImage 45, S61-S72 (2009), https://doi.org/10.1016/j.neuroimage.2008.10.040

        Args:
            sinogram (ArrayLike): Measured projection data in log-domain.

        Raises:
            ValueError: Deformable motion estimation is only available for 3D geometries.
            ValueError: The current projector instance does not contain a motion vector field.

        Returns:
            MotionVectorField: Estimated motion vector field.
        """
        if type(self.geometry) is not Geometry3D:
            raise ValueError("Deformable motion estimation is only available for 3D geometries.")
        if self.motion is None:
            raise ValueError("The current projector instance does not contain a motion vector field.")
        from ambr import precorrection
        precorrection._estimate_mvf(self, sinogram)
        return self.motion

__all__ = ['Projector']
