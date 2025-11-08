from __future__ import annotations
import os, yaml, ctypes
import numpy as np
from ambr import libmucoeff
import xraydb
from enum import Enum, unique

@unique
class MaterialDatabase(Enum):
    """Enumerator for available modules.
    List of databases from which to extract x-ray attenuation coefficients:
        BOONE_CHAVEZ: Boone and Chavez (1996), https://doi.org/10.1118/1.597899
        XRAY_DB: Python module for XrayDB (https://xraypy.github.io/XrayDB/python.html)
    """
    BOONE_CHAVEZ = 1
    XRAY_DB = 2


class Material:

    def __init__(self, material_database: MaterialDatabase = MaterialDatabase.BOONE_CHAVEZ):
        self.rho = 0.0
        self.composition = {}
        self.source = ""
        self.name = ""
        self.material_database = material_database

    def _loadyml(self, yml_file: str):
        with open(yml_file, 'r', encoding='utf-8') as stream:
            try:
                definition = yaml.safe_load(stream)
            except yaml.YAMLError as exc:
                print(exc)
        if "alias" in definition:
            yml_alias = os.path.join(os.path.dirname(yml_file), definition["alias"].lower()+".yml")
            self._loadyml(yml_alias)
        else:
            self.rho = definition["rho"]
            self.composition = definition["composition"]
            self.source = definition["source"]

    def mu(self, energies: np.ndarray, mass_attenuation: bool = False, energy_absorption: bool = False) -> np.ndarray:
        """Return attenuation at the requested energies.

        Args:
            energies (np.ndarray): Array with energies in keV at which to return the attenuation values.
            mass_attenuation (bool, optional): Return mass attenuation instead of linear attenuation. Defaults to False.
            energy_absorption (bool, optional): Return energy absorption instead of attenuation. Defaults to False.

        Raises:
            NotImplementedError: XRAY_DB can only return linear attenuation, other properties require BOONE_CHAVEZ.
            ValueError: For unknown datasource for attenuation values.

        Returns:
            np.ndarray: Array with attenuation values in units of 1/cm or cm^2/g
        """
        attenuation = np.zeros_like(energies, dtype=np.float32)

        if self.material_database is MaterialDatabase.BOONE_CHAVEZ:
            # Load mucoeff library
            _libmucoeff = ctypes.CDLL(libmucoeff)
            _libmucoeff.mucoeff.restype = ctypes.c_float
            _libmucoeff.mucoeff.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]    
            # Flag = 0 -> attenuation / flag = 16 -> absorption
            flag = 16 if energy_absorption else 0
            # Calculate attenuation for mixture
            for element, weight in self.composition.items():
                for idx, energy in np.ndenumerate(energies):
                    mucoeff = _libmucoeff.mucoeff(flag, element, energy)
                    attenuation[idx] += weight * mucoeff
        elif self.material_database is MaterialDatabase.XRAY_DB:
            if energy_absorption:
                raise NotImplementedError("Energy absorption is not available in xraydb database.")
            # Calculate attenuation for mixture
            for element, weight in self.composition.items():
                mucoeff = xraydb.mu_elam(element, energies*1e3)
                attenuation += weight * mucoeff
        else:
            raise ValueError("No valid data source provided for material attenuation.")

        if mass_attenuation:
            return attenuation
        else:
            return attenuation * self.rho

    def decomposition(self, basis: list[Material], energies: np.ndarray, weights: np.ndarray = None):
        if weights is None:
            w = np.diag(np.ones_like(energies))
        else:
            w = np.diag(np.sqrt(weights))
        a = np.column_stack([material.mu(energies) for material in basis])
        b = np.transpose(self.mu(energies))
        aw = np.matmul(w,a)
        bw = np.matmul(w,b)
        x = np.linalg.lstsq(aw, bw, rcond=None)
        return np.float32(x[0])


class Element(Material):

    def __init__(self, name: str, material_database: MaterialDatabase = MaterialDatabase.BOONE_CHAVEZ):
        """Create a Material instance for a predefined element.

        Args:
            name (str): Name of the element, used to load the matching yml data file.
            material_database (MaterialDatabase, optional): Data source for material properties. Defaults to BOONE_CHAVEZ.
        """
        super().__init__(material_database)
        element_definition  = os.path.join(os.path.dirname(__file__), "./data/elements/",  name.lower()+".yml")
        if os.path.isfile(element_definition):
            self._loadyml(element_definition)
            self.name = name.capitalize()
        else:
            raise ValueError("No element named '" + name.capitalize() + "' is defined.")

    def fluorescence(self):
        # Load mucoeff library
        _libmucoeff = ctypes.CDLL(libmucoeff)
        _libmucoeff.mucoeff.restype = ctypes.c_float
        _libmucoeff.mucoeff.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        for element in self.composition.keys(): element += 0
        ka1 = _libmucoeff.mucoeff(30, element, 10.0)
        ka2 = _libmucoeff.mucoeff(31, element, 10.0)
        kb1 = _libmucoeff.mucoeff(32, element, 10.0)
        kb2 = _libmucoeff.mucoeff(33, element, 10.0)
        bar = _libmucoeff.mucoeff(39, element, 10.0)

        # Make sure energies are unique
        if ka1 == ka2: 
            ka_energy = np.array(ka1)
            ka_fyield = np.array(1.0)
        else:
            ka_energy = np.array([ka2,ka1])
            ka_fyield = np.array([0.5,1.0]) / 1.5
        if kb1 == kb2:
            kb_energy = np.array(kb1)
            kb_fyield = np.array(bar)
        else:
            kb_energy = np.array([kb1,kb2])
            kb_fyield = np.array([1.0,0.2]) * bar / 1.2
        if bar == 0.0:
            energy = ka_energy
            fyield = ka_fyield
        else:
            energy = np.append(ka_energy,kb_energy)
            fyield = np.append(ka_fyield,kb_fyield)

        fyield /= fyield.sum()
        return energy, fyield

    @property
    def atomic_mass(self):
        if self.material_database is MaterialDatabase.BOONE_CHAVEZ:
            # Load mucoeff library
            _libmucoeff = ctypes.CDLL(libmucoeff)
            _libmucoeff.mucoeff.restype = ctypes.c_float
            _libmucoeff.mucoeff.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
            # To extract the atomic mass
            flag = 23
            # Calculate atomic mass [g/mol = amu]
            atomic_mass = _libmucoeff.mucoeff(flag, list(self.composition.keys())[0], 10.0)
        elif self.material_database is MaterialDatabase.XRAY_DB:
            atomic_mass = xraydb.atomic_mass(list(self.composition.keys())[0])
        else:
            raise ValueError("No valid data source provided for atomic mass computation.")
        return atomic_mass

    @property
    def particle_density(self):
        # Particle density [mol/cm^3] = [(g/cm^3) / (g/mol)]
        particle_density = self.rho * list(self.composition.values())[0] / self.atomic_mass
        return particle_density


class Mixture(Material):

    def __init__(self, name: str, material_database: MaterialDatabase = MaterialDatabase.BOONE_CHAVEZ):
        """Create a Material instance for a predefined mixture.

        Args:
            name (str): Name of the mixture, used to load the matching yml data file.
            material_database (MaterialDatabase, optional): Data source for material properties. Defaults to BOONE_CHAVEZ.
        """
        super().__init__(material_database)
        material_definition = os.path.join(os.path.dirname(__file__), "./data/materials/", name.lower()+".yml")
        if os.path.isfile(material_definition):
            self._loadyml(material_definition)
            self.name = name
        else:
            raise ValueError("No mixture named '" + name + "' is defined.")

    def mix_volume_fraction(self, material: Material, concentration: float) -> None:
        """Add another material to the current mixture with the given concentration in mL/mL.

        Args:
            material (Material): The material to be added to the mixture.
            concentration (float): The concentration in mL/mL of the added material in the resulting mixture.
        """
        mixture_rho = concentration * material.rho + (1 - concentration) * self.rho
        weight_fraction = concentration * material.rho / mixture_rho
        self._mix_material(material, mixture_rho, weight_fraction)
        return None

    def mix_weight_fraction(self, material: Material, concentration: float) -> None:
        """Add another material to the current mixture with the given concentration in g/mL.

        Args:
            material (Material): The material to be added to the mixture.
            concentration (float): The concentration in g/mL of the added material in the resulting mixture.
        """
        mixture_rho = concentration + (1 - concentration / material.rho) * self.rho
        weight_fraction = concentration / mixture_rho
        self._mix_material(material, mixture_rho, weight_fraction)
        return None

    def _mix_material(self, material: Material, mixture_rho: float, weight_fraction: float) -> None:
        """Add another material to the current mixture with the resulting density and weight fractions.

        This function should never be called directly. Use the methods listed above instead.

        Args:
            material (Material): The material to be added to the mixture.
            mixture_rho (float): The volume fraction of the added material in the resulting mixture.
            weight_fraction (float): The weight fraction of the added material in the resulting mixture.
        """
        self.rho = mixture_rho
        mixture_composition = dict()
        for element, weight in material.composition.items():
            mixture_composition.setdefault(element, []).append(weight_fraction * weight)
        for element, weight in self.composition.items():
            mixture_composition.setdefault(element, []).append((1-weight_fraction) * weight)
        self.composition = {k: sum(v) for k, v in mixture_composition.items()}
        return None


class CustomMaterial(Material):

    def __init__(self, definition: dict, material_database: MaterialDatabase = MaterialDatabase.BOONE_CHAVEZ):
        """Create a Material instance for a predefined mixture.

        Args:
            definition (dict): Material definition dictionary with name given in 'source' element.
            material_database (MaterialDatabase, optional): Data source for material properties. Defaults to BOONE_CHAVEZ.
        """
        super().__init__(material_database)

        self.name = definition["source"]
        self.rho = definition["rho"]
        self.composition = definition["composition"]
        self.source = "custom"


class PseudoMaterial(Material):

    def __init__(self, name: str):
        super().__init__()
        material_set = {"UNIT", "KLEIN_NISHINA", "EMIN3", "MIDGLEY"}
        self._scale = 1.0

        self._custom_energy = None
        self._custom_attenuation = None

        if name.upper() in material_set:
            self.name = name.upper()
        else:
            raise ValueError("No pseudo-material named '" + name + "' is defined.")

    def mu(self, energies: np.ndarray) -> np.ndarray:

        if self.name == "UNIT":
            return self._scale * np.ones_like(energies)

        elif self.name == "EMIN3":
            return self._scale * (511.0 / energies)**3

        elif self.name == "KLEIN_NISHINA":
            alpha = energies / 511.0
            att   =     2*(1.0 +   alpha) / (1.0 + 2*alpha)
            att  -= np.log(1.0 +   alpha) / (        alpha)
            att  *=       (1.0 +   alpha) / (      2*alpha)
            att  += np.log(1.0 + 2*alpha) / (      2*alpha)
            att  -=       (1.0 + 3*alpha) / (1.0 + 2*alpha)**2
            return self._scale * att

        elif self.name == "MIDGLEY":
            if not np.array_equal(energies, self._custom_energy):
                raise ValueError("Energies array contains elements not used to generate the S curves")
            return self._custom_attenuation

        return np.zeros_like(energies)

    def set_scale(self, scale: float) -> None:
        self._scale = scale
        return None

    def set_custom_attenuation_curve(self, energy: np.ndarray, attenuation: np.ndarray) -> None:
        if self.name in {"MIDGLEY"}:
            self._custom_energy = np.copy(energy)
            self._custom_attenuation = np.copy(attenuation)
        else:
            raise ValueError("No curve is defined for pseudo-material named '" + self.name + "'.")
        return None


def midgley_curves(energies: np.ndarray, base_elements: list[Element], n_curves: int = 5):
    """Calculate the Midgley S-curves.

    Midgley, S.M., "A parameterization scheme for the x-ray linear attenuation coefficient and energy absorption coefficient", 
    Phys Med Biol 49(2), 307-325 (2004). https://doi.org/10.1088/0031-9155/49/2/009

    Note: Data source for the base elements must be XrayDB to obtain the expected results
    due to non-smooth interpolations in the Boone-Chavez attenuation data.

    Args:
        energies (array): Array of energies at which to generate the S-curves.
        base_elements (list): List of base elements to generate the S-curves.
        n_curves (int, optional): Number of S-curves to compute. Defaults to 5.
    """

    # For all elements, matrix A contains the electron densities and vector b the measured attenuation coefficients
    matrix_a, vector_b = [], []
    for element in base_elements:
        # Atomic number
        Z = list(element.composition.keys())[0]
        # Calculate particle density [mol/cm^3]
        n_z = element.particle_density
        # Calculate electron density [mol/cm^3]
        N_e = n_z * (Z**1)
        matrix_a.append([Z**k for k in range(n_curves)])
        # Attenuation coefficients [1/cm]
        vector_b.append(element.mu(energies) / N_e)
    matrix_a, vector_b = np.asarray(matrix_a), np.asarray(vector_b)

    # At every energy bin, solve Ax=b with weighted LSQ, where A and b are constructed using all elements
    s_curves = []
    for e in range(len(energies)):
        w = 1 / vector_b[:, e]
        ww = np.sqrt(np.diag(w))
        aw = np.dot(ww, matrix_a)
        bw = np.dot(vector_b[:, e], ww)
        x = np.linalg.lstsq(aw, bw, rcond=None)
        s_curves.append(x[0])

    pseudo_mat_list = []
    for k in range(n_curves):
        pseudo_mat = PseudoMaterial("MIDGLEY")
        pseudo_mat.set_custom_attenuation_curve(energies, np.array(s_curves).T[k, :])
        pseudo_mat_list.append(pseudo_mat)
    return pseudo_mat_list

__all__ = ['MaterialDatabase', 'Material', 'Element', 'Mixture', 'CustomMaterial', 'PseudoMaterial', 'midgley_curves']
