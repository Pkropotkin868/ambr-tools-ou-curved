import ctypes, warnings
import numpy as np
from numpy.typing import ArrayLike
from array_api_compat import device
from .projector import Projector
from ambr import Geometry, Modality, libdistd, _to_numpy

class Distd2dC(Projector):

    def __init__(self, geometry: Geometry):
        super().__init__(geometry)
        # Load distd library
        c_float_p = np.ctypeslib.ndpointer(dtype=np.float32, flags=('C','W','A'))
        c_double_p = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C','W','A'))
        self._libdistd = ctypes.CDLL(libdistd)
        self._libdistd.distd_proj2d.restype = ctypes.c_float
        self._libdistd.distd_proj2d.argtypes = [
            c_float_p,
            c_float_p,
            c_float_p,
            c_float_p,
            c_float_p,
            ctypes.c_int32,
            ctypes.c_int32,
            c_double_p,
            c_float_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32
        ]

    def set_namespace(self, image: ArrayLike) -> None:
        super().set_namespace(image)
        if self._xp.__name__ in {"numpy", "array_api_strict", "array_api_compat.numpy"}:
            self._do_copy = False
        if self._do_copy:
            warnings.warn(self._warning)

    def reset_geometry(self) -> None:
        if self._vol  is not None: self.prepare_back()
        if self._sino is not None: self.prepare_proj()
        return None

    def prepare_back(self) -> None:
        if self._do_copy: self._vol = np.zeros(self.volume_size, dtype=np.float32)
        return None

    def prepare_proj(self) -> None:
        if self._do_copy: self._sino = np.zeros(self.subset_size, dtype=np.float32)
        return None

    def proj(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, expmin: bool = False) -> float:
        if self._do_copy:
            self._proj_dd2d(_to_numpy(volume, self._xp), self._sino, False, expmin, subset)
            sinogram *= 0
            sinogram += self._xp.asarray(self._sino, device=device(sinogram))
        else:
            self._proj_dd2d(volume.__array__(), sinogram.__array__(), False, expmin, subset)
        return 1.0

    def back(self, volume: ArrayLike, sinogram: ArrayLike, *, subset: dict = None, method: str = 'set') -> float:
        if self._do_copy:
            self._proj_dd2d(self._vol, _to_numpy(sinogram, self._xp), True, False, subset)
            if method in {'set'}:
                volume *= 0
            else:
                volume *= 1
            if method in {'sub'}:
                volume -= self._xp.asarray(self._vol, device=device(volume))
            else:
                volume += self._xp.asarray(self._vol, device=device(volume))
        else:
            if method in {'set'}:
                method_int = 1
            else:
                if method in {'add'}:
                    method_int = 2
                else:
                    method_int = 3
            self._proj_dd2d(volume.__array__(), sinogram.__array__(), True, False, subset, method=method_int)
        return 1.0

    def _proj_dd2d(self, volume: np.ndarray, sinogram: np.ndarray, backproj: bool, expmin: bool, subset: dict, method: int = 1) -> float:
        back = 1 if backproj else 0
        expm = 1 if expmin   else 0
        dbt  = 1 if self.geometry._systype == Modality.DBT else 0
        if subset is None:
            number_of_angles  = self.geometry._angles.size
            projection_angles = self.geometry._angles
        else:
            number_of_angles  = subset["len"]
            indices = subset["index"]
            if number_of_angles < sinogram.shape[0]:
                sinogram[-1,:] *= 0
                indices = np.append(indices, indices[-1])
                number_of_angles += 1
            projection_angles = self.geometry._angles[indices]
        return self._libdistd.distd_proj2d(
            sinogram,
            self.geometry._srcxcor,
            self.geometry._srcycor,
            self.geometry._detxcor,
            self.geometry._detycor,
            ctypes.c_int32(self.geometry._det_nx),
            ctypes.c_int32(number_of_angles),
            projection_angles,
            volume,
            ctypes.c_float(self.geometry._voly0),
            ctypes.c_float(self.geometry._volx0),
            ctypes.c_float(self.geometry._voldy),
            ctypes.c_float(self.geometry._voldx),
            ctypes.c_int32(self.geometry._volny),
            ctypes.c_int32(self.geometry._volnx),
            ctypes.c_int32(back*method),
            ctypes.c_int32(expm),
            ctypes.c_int32(dbt)
        )

__all__ = ['Distd2dC']
