import warnings, numpy
from array_api_compat import array_namespace, device, size
from numpy.typing import ArrayLike
from ambr import Material, Spectrum, ScanSpectrum

class Phantom:
    """Base class for phantom objects. 

    Can either take the form of an indexed phantom where the materials labels are dicts with keys 
    ["pixel_value": float, "material": Material] or decomposed phantoms with multiple channels 
    corresponding to specific base materials with keys ["channel_index": int, "material": Material].
    
    Class instances are iterable over the labels or channels.
    """

    def __init__(self, shape: ArrayLike = [128,128,128], array_library: any = None):
        if array_library is None: array_library = numpy
        self._xp = array_namespace(array_library.empty(0))
        self._shape = shape
        self._labels = None
        self._channels = None
        self._volume = None
        self._iterator_index = 0

    def __len__(self):
        return len(self._labels) if self.is_indexed else len(self._channels)

    def __iter__(self):
        return self

    def __next__(self):

        ZERO = self._xp.asarray(0.0, device=device(self._volume), dtype=self._xp.float32)
        ONE  = self._xp.asarray(1.0, device=device(self._volume), dtype=self._xp.float32)

        if self._iterator_index < len(self):
            if self.is_indexed:
                label = self._labels[self._iterator_index]
                out_mat = label['material']
                out_vol = self._xp.where(self._volume == label['pixel_value'], ONE, ZERO)
            else:
                out_mat = self._channels[self._iterator_index]['material']
                out_vol = self._volume[self._iterator_index]
            self._iterator_index += 1
            return self._iterator_index-1, out_mat, out_vol
        else:
            self._iterator_index = 0
            raise StopIteration()

    @property
    def labels(self) -> list:
        return self._labels

    @property
    def channels(self) -> list:
        return self._channels

    @property
    def volume(self) -> ArrayLike:
        return self._volume

    @property
    def array_namespace(self) -> any:
        return self._xp

    @property
    def is_indexed(self):
        return self._channels is None

    @property
    def isvalid(self) -> bool:
        if self._volume is None:
            warnings.warn("No phantom volume defined.")
            return False
        if self.is_indexed:
            if self._channels is not None:
                warnings.warn("Material channels defined for indexed phantom.")
            if not isinstance(self._labels, list):
                warnings.warn("No material labels defined.")
                return False
            if size(self._xp.unique_values(self._volume)) != len(self._labels)+1:
                warnings.warn("Mismatch in phantom indices and material labels.")
                return False
        else:
            if self.labels is not None:
                warnings.warn("Material labels defined for non-indexed phantom.")
            if not isinstance(self._channels, list):
                warnings.warn("No material channels defined.")
                return False
            if self._volume.shape[0] != len(self._channels):
                warnings.warn("Mismatch in phantom indices and material channels.")
                return False
        return True

    def virtual_monochromatic(self, energy: float = 50.0) -> ArrayLike:
        if self.volume is None: raise ValueError
        phantom = self._xp.zeros_like(self.volume)
        for label in self.labels:
            attenuation = self._xp.asarray(label['material'].mu(energy), device=device(phantom), dtype=self._xp.float32)
            pixel_value = self._xp.asarray(label['pixel_value'], device=device(phantom), dtype=self._xp.float32)
            phantom = self._xp.where(phantom == pixel_value, attenuation, phantom)
        return phantom

    def convert_indexed_to_channels(self, basis_materials: list[Material], spectrum: Spectrum | ScanSpectrum) -> None:
        """Convert phantom indices to decomposed material channels. This process is not reversible.

        Args:
            basis_materials (list[Material]): List of base materials for decomposition of the indexed materials.
            spectrum (Spectrum | ScanSpectrum): Spectral weights used for material decomposition.
        """
        assert self.isvalid
        if not self.is_indexed:
            warnings.warn("Phantom is already composed of material channels.")
            return None

        channels = []
        for index, material in enumerate(basis_materials):
            assert issubclass(type(material), Material)
            channels.append({'channel_index': index, "material": material})

        phantom = self._xp.zeros(([len(basis_materials)] + list(self._volume.shape)), device=device(self._volume), dtype=self._xp.float32)
        new_shape = (len(basis_materials),) + tuple([1 for i in range(self._volume.ndim)])
        for index, material, volume in self:
            channel_weights = self._xp.asarray(material.decomposition(basis_materials, spectrum.en_bins, spectrum.weights))
            phantom += volume[None,...] * self._xp.reshape(channel_weights, new_shape)

        self._labels = None
        self._volume = phantom
        self._channels = channels
        assert self.isvalid
        return None


class CustomPhantom(Phantom):

    def __init__(self, phantom: ArrayLike, materials: list):
        """Create a phantom instance, defining volume and either index labels or material channels.

        Args:
            phantom (ArrayLike): Array containing the phantom volume.
            materials (list[dict]): List of materials, defining labels or channels.
        """
        super().__init__(phantom.shape, array_namespace(phantom))
        self._volume = phantom

        if "pixel_value" in materials[0].keys():
            self._labels = materials
        elif "channel_index" in materials[0].keys():
            self._channels = materials
        else:
            raise ValueError("Materials has incorrect structure.")


__all__ = ['Phantom', 'CustomPhantom']
