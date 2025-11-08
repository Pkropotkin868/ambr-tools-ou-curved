import os
import numpy as np
from numpy.typing import ArrayLike
from enum import Enum, unique
from ambr import Element, Material, Mixture, Modality, Geometry

@unique
class Anode(Enum):
    """Enumerator for available anodes in ambr.

    List of anodes: 
        MOLYBDENUM
        RHODIUM
        TUNGSTEN
    """
    MOLYBDENUM = 1
    RHODIUM    = 2
    TUNGSTEN   = 3

@unique
class SpectrumType(Enum):
    """Enumerator for available spectrum types in ambr.

    List of spectrum types: 
        HERNANDEZ_BOONE: See ambr/data/hernandez_boone_spectra/_readme.md
        MONO_ENERGETIC: Ideal mono-energetic source
        FLUORESCENCE: Idealized verion of Silver et al.: https://doi.org/10.1002/mp.14677
    """
    HERNANDEZ_BOONE = 1
    MONO_ENERGETIC  = 2
    FLUORESCENCE    = 3

class Spectrum:
    """X-ray spectrum information relevant for simulation and reconstruction.
    
    Attributes
    -------------------
    en_bins
        Array containing the energies of the spectrum in keV.
    sp_bins
        Array containing the photon count of the spectrum at each energy.
    dw_bins
        Array containing the detector sensitivity at each energy.
    filter_list
        String listing the filters that have been applied to the spectrum.

    Methods
    -----------------
    apply_filter(material: ambr.Material, thickness: np.float32)
        Apply the input material as a filter with given thickness in cm.
    set_detector(material: ambr.Material, thickness: np.float32, photon_counting: bool = False)
        Set the detector type and spectral sensitivity.
    normalize(value: np.float32 = 1.0, set_max: bool = False, include_dw_bins: bool = True)
        Normalize the spectrum to the given maximum or summed value, optionally ignoring detector sensitivity.
    beam_hardening_correction(log_sinogram: ArrayLike, energy: np.float = 50.0, material: Material = Mixture("Water")): 
        Apply correction accorinding to method of Herman (PMB,1979).
    """

    def __init__(self, sp_dict: dict):
        """X-ray spectrum information relevant for simulation and reconstruction.

        Dictionary elements:
        "spectrum_type" : ambr.SpectrumType
            Determines which type of spectrum is generated.
        "modality": ambr.Modality
            Used to select the correct XASMICS csv file for HERNANDEZ_BOONE spectrum type.
        "anode" : ambr.Anode
            Used to select the correct XASMICS csv file for HERNANDEZ_BOONE spectrum type.
        "target": ambr.Element
            Fluorescent material for FLUORESCENCE spectrum type. 
        "kvp" : np.float32
            Maximum energy for HERNANDEZ_BOONE spectrum type, only energy for MONO_ENERGETIC spectrum type.
        "max_dynamic_range" : np.float32
            Maximum allowed difference between photon counts in different energy bins.
        """    
        self._origin   = sp_dict.get("spectrum_type", SpectrumType.HERNANDEZ_BOONE)
        self._anode    = sp_dict.get("anode", Anode.TUNGSTEN)
        self._target   = sp_dict.get("target", Element("Sn"))
        self._kvp      = sp_dict.get("kvp", 49.0)
        self._modality = sp_dict.get("modality", Modality.BCT)
        self._maxrange = sp_dict.get("max_dynamic_range", np.finfo(np.float32).eps)
        self._filters  = ""

        self._en_bins = self._kvp
        self._sp_bins = 1.0
        self._dw_bins = self._kvp

        if self._origin == SpectrumType.MONO_ENERGETIC:
            pass

        if self._origin == SpectrumType.FLUORESCENCE:
            energy, fyield = self._target.fluorescence()
            self._en_bins = energy
            self._sp_bins = fyield
            self._dw_bins = energy

        if self._origin == SpectrumType.HERNANDEZ_BOONE: # XASMICS csv files
            if self._modality in (Modality.DM, Modality.DBT):
                if self._anode == Anode.MOLYBDENUM:
                    data_file = "MASMICS_MT.csv"
                elif self._anode == Anode.RHODIUM:
                    data_file = "RASMICS_MT.csv"
                elif self._anode == Anode.TUNGSTEN:
                    data_file = "TASMICS_MT.csv"
            elif self._modality == Modality.BCT:
                if self._anode == Anode.TUNGSTEN:
                    data_file = "TASMICS_BCT.csv"
            else:
                if self._anode == Anode.TUNGSTEN:
                    data_file = "TASMICS.csv"

            data_path = os.path.join(os.path.dirname(__file__), "./data/hernandez_boone_spectra/")
            data_list = np.genfromtxt(data_path + data_file, delimiter=',', dtype=np.float32)

            column_id  = np.where(data_list[0] == self._kvp)[0]
            if column_id.size == 0:
                raise ValueError("Spectrum: kVp {} not in table {}".format(self._kvp, data_file))
            tmp_en = data_list[1:,0].flatten()
            tmp_sp = data_list[1:,column_id].flatten()
            valid_bins = np.where(tmp_sp > np.max(tmp_sp) * self._maxrange)

            self._en_bins = tmp_en[valid_bins]
            self._sp_bins = tmp_sp[valid_bins]
            self._dw_bins = tmp_en[valid_bins]

    @property
    def en_bins(self) -> np.ndarray:
        """Array containing the energies of the spectrum in keV."""
        return self._en_bins

    @property
    def sp_bins(self) -> np.ndarray:
        """Array containing the photon count of the spectrum at each energy."""
        return self._sp_bins

    @property
    def dw_bins(self) -> np.ndarray:
        """Array containing the detector sensitivity at each energy."""
        return self._dw_bins

    @property
    def weights(self) -> np.ndarray:
        """Array containing weights for spectrum weighted fits."""
        return self.dw_bins**2

    @property
    def filter_list(self) -> str:
        """String listing the filters that have been applied to the spectrum."""
        return self._filters

    @property
    def reference_energy(self) -> float:
        """Reference energy based on average energy weighted by detector sensitivity."""
        tmp = np.mean(self.en_bins * self.sp_bins * self.dw_bins) / np.mean(self.sp_bins * self.dw_bins)
        return np.round(tmp)

    def apply_filter(self, material: Material, thickness: np.float32):
        """Apply the input material as a filter with given thickness in cm.

        Args:
            material (ambr.Material): Filter material.
            thickness (np.float32): Filter thickness (cm).
        """    
        self._sp_bins *= np.exp(-thickness*material.mu(self._en_bins))
        valid_bins = np.where(self._sp_bins > np.max(self._sp_bins) * self._maxrange)
        self._en_bins  = self._en_bins[valid_bins]
        self._dw_bins  = self._dw_bins[valid_bins]
        self._sp_bins  = self._sp_bins[valid_bins]

        # Save filter history
        if self._filters != "": self._filters += ", "
        self._filters += str(thickness) + "cm "
        self._filters += material.name.capitalize()

    def set_detector(self, material: Material, thickness: np.float32, photon_counting: bool = False):
        """Set the detector type and spectral sensitivity.

        Args:
            material (ambr.Material): Detector material composition.
            thickness (np.float32): Thickness of detector material layer (cm).
            photon_counting (bool, optional): Use photon counting instead of energy integration. Defaults to False.
        """    
        energy_absorbed = 1.0 - np.exp(-thickness*material.mu(self._en_bins, energy_absorption=True))
        if not photon_counting: energy_absorbed *= self._en_bins
        energy_absorbed[np.where(energy_absorbed < self._maxrange)] *= 0.0
        self._dw_bins = energy_absorbed

    def normalize(self, value: np.float32 = 1.0, set_max: bool = False, include_dw_bins: bool = True):
        """Normalize the spectrum to the given maximum or summed value, optionally ignoring detector sensitivity.

        Args:
            value (np.float32, optional): Normalize to this value. Defaults to 1.0.
            set_max (bool, optional): Normalize to maximum instead of sum. Defaults to False.
            include_dw_bins (bool, optional): Ignore detector sensitivity for normalization. Defaults to True.
        """    
        temp = self._sp_bins.astype(np.float64)
        if include_dw_bins: temp *= self._dw_bins
        if set_max:
            nval = np.max(temp)
        else:
            nval = np.sum(temp, dtype=np.float64)
        nval /= value
        self._sp_bins /= nval.astype(np.float32)

    def beam_hardening_correction(self, log_sinogram: ArrayLike, energy: np.float32 = 50.0, material: Material = Mixture("Water")):
        """Apply beam hardening correction to the given sinogram.

        Herman, G. T. Correction for beam hardening in computed tomography. Phys Med Biol 24, 81-106 (1979).
        https://dx.doi.org/10.1088/0031-9155/24/1/008
  
        Args:
            log_sinogram (ArrayLike): Log converted sinogram.
            energy (np.float32, optional): Reference energy. Defaults to 70.0 keV.
            material (ambr.Material, optional): Reference material. Defaults to 'water'.
        """
        grid = np.arange(0.0, 100.0, 0.1)

        # Perform virtual monochromatic an polychromatic measurements
        virt_mono = np.exp(-grid * material.mu(energy))
        virt_poly = np.zeros_like(virt_mono)
        for idx, e in enumerate(self.en_bins):
            virt_poly += self.dw_bins[idx] * np.exp(-grid * material.mu(e))
        virt_poly /= np.sum(self.dw_bins)

        # Fit polynomial to ln(curves)
        virt_poly = -np.log(virt_poly, dtype=np.float32)
        virt_mono = -np.log(virt_mono, dtype=np.float32)

        p3 = np.polynomial.Polynomial((0))
        correction = p3.fit(virt_poly, virt_mono, [1,2,3], 
                            domain=(np.min(virt_poly),np.max(virt_poly)), 
                            window=(np.min(virt_mono),np.max(virt_mono)))

        cor_sinogram = log_sinogram * 0
        for power, coef in enumerate(np.float32(correction.convert().coef)):
            cor_sinogram += (log_sinogram ** power) * coef

        # Apply correction to input sinogram
        return cor_sinogram


class ScanSpectrum:
    """Description for (multi-)spectral dependencies of an x-ray acquisition.
    
    Attributes
    -------------------
    spectrum_list: List of spectra, return input from object initialization.
    n_spectra: Number of spectra in ScanSpectrum.
    energy_range: Minimum and maximum energy over all spectra.
    spectrum_of_angle(angle_idx: int): Spectrum used at specified scan angle.
    angles_of_spectrum(spectrum_idx: int): List of all angles using the specified spectrum.
    en_bins: Array containing the energies of the spectrum in keV.
    sp_bins: Array containing the photon count of each spectrum at each energy.
    dw_bins: Array containing the detector sensitivity for each spectrum at each energy.

    Methods
    -----------------
    beam_hardening_correction(log_sinogram: ArrayLike, energy: np.float = 50.0, material: Material = Mixture("Water")): 
        Apply correction accorinding to method of Herman (PMB,1979).
    """

    def __init__(self, spectra: list[Spectrum], number_of_angles: int = None, slices: list[slice] = None):
        """Description for (multi-)spectral dependencies of an x-ray acquisition.

        Args:
            spectra (list[Spectrum]): List of spectra used in acquisition.
            number_of_angles (int, optional): Used to generate angles_list with alternating spectra.            
            slices (list[slice], optional): List of slices matching each exposure angle to a spectrum.

        Raises:
            ValueError: In case of mismatch in 'spectra' and 'slices' inputs.
        """
        self._spectra = spectra
        self._n_spec  = len(spectra)
        if number_of_angles is not None:
            slices = []
            for a in range(self._n_spec):
                slices.append(slice(a,number_of_angles,self._n_spec))
        self._slices = slices

        if len(self._slices) != self._n_spec:
            raise ValueError("ScanSpectrum: Mismatch in 'spectra' and 'angles_list' inputs.")

        self._merged_en = []
        for sp in self._spectra:
            self._merged_en.extend(sp.en_bins)

        self._merged_en = np.unique(self._merged_en)
        self._merged_sp = np.zeros((self._n_spec,len(self._merged_en)), dtype=np.float32)
        self._merged_dw = np.zeros((self._n_spec,len(self._merged_en)), dtype=np.float32)

        for idx_sp in range(self._n_spec):
            a, idx_en, b = np.intersect1d(self._merged_en, self._spectra[idx_sp].en_bins, assume_unique=True, return_indices=True)
            self._merged_sp[idx_sp,idx_en] = self._spectra[idx_sp].sp_bins
            self._merged_dw[idx_sp,idx_en] = self._spectra[idx_sp].dw_bins

    def validate(self, geometry: Geometry) -> bool:
        """Check if ScanSpectrum is compatible with given Geometry."""
        mask = np.zeros(geometry.number_of_angles, dtype=np.int)
        for idx in self._slices:
            mask[idx] += 1
        mask = np.where(mask == 1, 1, 0)
        return np.all(mask)

    @property
    def spectrum_list(self) -> list[Spectrum]:
        """List of spectra, returns input from object initialization."""
        return self._spectra

    @property
    def n_spectra(self) -> int:
        """Number of spectra in ScanSpectrum."""
        return self._n_spec

    @property
    def energy_range(self):
        """Minimum and maximum energy over all spectra."""
        return min(self._merged_en), max(self._merged_en)

    @property
    def reference_energy(self) -> float:
        """Reference energy based on average energy weighted by detector sensitivity."""
        nra = 0
        kev = 0
        tmp = np.zeros(self.angles_of_spectrum(0).stop)
        for idx, spec in enumerate(self.spectrum_list):
            n = len(tmp[self.angles_of_spectrum(idx)])
            nra += n
            kev += n * spec.reference_energy
        return np.round(kev / nra)

    def angles_of_spectrum(self, spectrum_idx: int) -> slice:
        """List of all angles using the specified spectrum.

        Args:
            spectrum_idx (int): Index of the spectrum for which to retrieve all angle indices.

        Returns:
            slice: Slice object containing all angles using the input spectrum.
        """
        return self._slices[spectrum_idx]

    @property
    def en_bins(self) -> np.ndarray:
        """Array containing the energies of the spectrum in keV."""
        return self._merged_en

    @property
    def sp_bins(self) -> np.ndarray:
        """Array containing the photon count of each spectrum at each energy."""
        return self._merged_sp

    @property
    def dw_bins(self) -> np.ndarray:
        """Array containing the detector sensitivity for each spectrum at each energy."""
        return self._merged_dw

    @property
    def weights(self) -> np.ndarray:
        """Array containing weights for spectrum weighted fits."""
        return np.sum(self._merged_dw, axis=0)**2

    def beam_hardening_correction(self, log_sinogram: ArrayLike, energy: np.float32 = 70.0, material: Material = Mixture("Water")):
        """Apply beam hardening correction to the given sinogram.

        Herman, G. T. Correction for beam hardening in computed tomography. Phys Med Biol 24, 81-106 (1979).
        https://dx.doi.org/10.1088/0031-9155/24/1/008
  
        Args:
            log_sinogram (ArrayLike): Log converted sinogram.
            energy (np.float32, optional): Reference energy. Defaults to 70.0 keV.
            material (ambr.Material, optional): Reference material. Defaults to 'water'.
        """
        s = log_sinogram + 0.0
        for idx, spec in enumerate(self.spectrum_list):
            angles = self.angles_of_spectrum(idx)
            s[angles,...] = spec.beam_hardening_correction(log_sinogram[angles,...], energy, material)

        return s

__all__ = ['Anode', 'SpectrumType', 'Spectrum', 'ScanSpectrum']
