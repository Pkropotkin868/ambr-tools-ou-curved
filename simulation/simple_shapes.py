import numpy as np
from array_api_compat import device
from .phantom import Phantom
from ambr import Mixture, CustomMaterial

class SimpleShapesPhantom(Phantom):

    def __init__(self, shape: tuple, namespace: any):
        assert shape[0] == shape[1]
        super().__init__(shape, namespace)

    def phantom_from_ellipses(self, ellipses: list) -> None:

        nx, ny, nz = self._shape
        phantom = self._xp.zeros((nx, nx), dtype=self._xp.float32)
        ygrid, xgrid = np.mgrid[-1:1:(1j * nx), -1:1:(1j * nx)]

        for e in ellipses:
            e_xgrid = xgrid - e["cx"]
            e_ygrid = ygrid - e["cy"]
            e_cos = np.cos(e["theta"] * np.pi/180.0)
            e_sin = np.sin(e["theta"] * np.pi/180.0)
            e_val = phantom + e["val"]
            e_idx = ((e_xgrid * e_cos + e_ygrid * e_sin)/e["maj"])**2 + ((e_ygrid * e_cos - e_xgrid * e_sin)/e["min"])**2
            e_idx = self._xp.asarray(e_idx, device=device(phantom), dtype=self._xp.float32)
            phantom = self._xp.where(e_idx>=1.0, phantom, e_val)

        if nz > 1:
            tiled_phantom = self._xp.zeros((nx, nx, 1), dtype=self._xp.float32)
            tiled_phantom[:,:,0] = phantom
            phantom = self._xp.tile(tiled_phantom, (1,1,nz))

        self._volume = phantom


class SheppLogan(SimpleShapesPhantom):
    """Head phantom according to the work of Shepp & Logan.

    Shepp, Larry A.; Logan, Benjamin F. (June 1974). "The Fourier Reconstruction of a Head Section". 
    IEEE Transactions on Nuclear Science. NS-21 (3): 21-43. dx.doi.org/10.1109/TNS.1974.6499235
    """

    def __init__(self, shape: tuple = (512,512,1), namespace: any = None):
        super().__init__(shape, namespace)

        aa={"cx": 0.0,  "cy": 0.0,    "maj":0.69,   "min":0.92,  "theta":  0.0, "val": 2.0 }
        bb={"cx": 0.0,  "cy":-0.0184, "maj":0.6624, "min":0.874, "theta":  0.0, "val":-0.98}
        cc={"cx": 0.22, "cy": 0.0,    "maj":0.11,   "min":0.31,  "theta":-18.0, "val":-0.02}
        dd={"cx":-0.22, "cy": 0.0,    "maj":0.16,   "min":0.41,  "theta": 18.0, "val":-0.02}
        ee={"cx": 0.0,  "cy": 0.35,   "maj":0.21,   "min":0.25,  "theta":  0.0, "val": 0.01}
        ff={"cx": 0.0,  "cy": 0.1,    "maj":0.046,  "min":0.046, "theta":  0.0, "val": 0.01}
        gg={"cx": 0.0,  "cy":-0.1,    "maj":0.046,  "min":0.046, "theta":  0.0, "val": 0.01}
        hh={"cx":-0.08, "cy":-0.605,  "maj":0.046,  "min":0.023, "theta":  0.0, "val": 0.01}
        ii={"cx": 0.0,  "cy":-0.605,  "maj":0.023,  "min":0.023, "theta":  0.0, "val": 0.01}
        jj={"cx": 0.06, "cy":-0.605,  "maj":0.023,  "min":0.046, "theta":  0.0, "val": 0.01}
        self.phantom_from_ellipses([aa,bb,cc,dd,ee,ff,gg,hh,ii,jj])

        self._labels = []
        self._labels.append({"pixel_value": 1.00, "material": Mixture('ADIPOSE_ICRU44')})
        self._labels.append({"pixel_value": 1.01, "material": Mixture('ADIPOSE_ICRU44')})
        self._labels.append({"pixel_value": 1.02, "material": Mixture('BRAIN_ICRU44')})
        self._labels.append({"pixel_value": 1.03, "material": Mixture('SOFT_TISSUE_ICRU44')})
        self._labels.append({"pixel_value": 1.04, "material": Mixture('SOFT_TISSUE_ICRU44')})
        self._labels.append({"pixel_value": 2.00, "material": Mixture('BONE_CORTICAL_ICRU44')})


class ToshibaPhantom(SimpleShapesPhantom):
    """Toshiba (Canon) CT Phantom / TOS phantom.

    System QA phantom, no reference available. Physical dimensions: 24cm diameter
    """

    def __init__(self, shape: tuple = (256,256,2), namespace: any = None):
        super().__init__(shape, namespace)

        a = {"cx":  0.0,   "cy":  0.0,   "maj": 1.0,   "min": 1.0,   "theta": 0.0, "val":  1.0} # 1
        b = {"cx":  0.0,   "cy":  0.0,   "maj": 0.943, "min": 0.943, "theta": 0.0, "val":  1.0} # 2
        c = {"cx": -0.5,   "cy":  0.0,   "maj": 0.109, "min": 0.109, "theta": 0.0, "val":  1.0} # 3
        d = {"cx": -0.354, "cy": -0.354, "maj": 0.109, "min": 0.109, "theta": 0.0, "val": -1.0} # 1
        e = {"cx":  0.0,   "cy": -0.5,   "maj": 0.109, "min": 0.109, "theta": 0.0, "val":  2.0} # 4
        f = {"cx":  0.354, "cy": -0.354, "maj": 0.109, "min": 0.109, "theta": 0.0, "val":  3.0} # 5
        g = {"cx":  0.5,   "cy":  0.0,   "maj": 0.109, "min": 0.109, "theta": 0.0, "val":  4.0} # 6
        self.phantom_from_ellipses([a, b, c, d, e, f, g])

        self._labels = []
        self._labels.append({"pixel_value": 1.0, "material": Mixture("pmma_nist")})
        self._labels.append({"pixel_value": 2.0, "material": Mixture("water_nist")})
        self._labels.append({"pixel_value": 3.0, "material": Mixture("polyoxymethylene_nist")})
        self._labels.append({"pixel_value": 4.0, "material": Mixture("air_nist")})
        self._labels.append({"pixel_value": 5.0, "material": Mixture("polypropylene_nist")})
        self._labels.append({"pixel_value": 6.0, "material": Mixture("teflon_nist")})


class SunMultiEnergyPhantom(SimpleShapesPhantom):
    """Sun Nuclear Multi-Energy CT Phantom.

    Using batch specific densities listed in documentation for phantom S/N 805754-26444-1.

    https://www.sunnuclear.com/products/multi-energy-ct-phantom
    """

    def __init__(self, shape: tuple = (512,512,1), namespace: any = None):
        super().__init__(shape, namespace)

        a = {"cx":  0.0,   "cy":  0.0,    "maj": 1.0,     "min": 0.75,    "theta": 0.0, "val":  1.0}
        c = {"cx": -0.375, "cy":  0.0,    "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val":  2.0}
        d = {"cx": -0.265, "cy": -0.265,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val":  3.0}
        e = {"cx":  0.0,   "cy": -0.375,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val":  4.0}
        f = {"cx":  0.265, "cy": -0.265,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val":  5.0}
        g = {"cx":  0.375, "cy":  0.0,    "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val":  6.0}
        h = {"cx":  0.265, "cy":  0.265,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val":  7.0}
        i = {"cx":  0.0,   "cy":  0.375,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val":  8.0}
        j = {"cx": -0.265, "cy":  0.265,  "maj": 0.025,   "min": 0.025,   "theta": 0.0, "val":  4.0}
        k = {"cx":  0.0,   "cy":  0.1875, "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val":  9.0}
        l = {"cx": -0.7,   "cy":  0.0,    "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val": 10.0}
        o = {"cx": -0.495, "cy": -0.495,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val": 11.0}
        p = {"cx":  0.495, "cy": -0.495,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val": 12.0}
        q = {"cx":  0.7,   "cy":  0.0,    "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val": 13.0}
        r = {"cx":  0.495, "cy":  0.495,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val": 14.0}
        s = {"cx": -0.495, "cy":  0.495,  "maj": 0.07125, "min": 0.07125, "theta": 0.0, "val": 15.0}
        self.phantom_from_ellipses([a, c, d, e, f, g, h, i, j, k, l, o, p, q, r, s])

        d = {'rho': 1.027, 'composition': {1: 0.0840, 5: 0.0005, 6: 0.6684, 7: 0.0215, 8: 0.1847, 11: 0.0017, 12: 0.0110, 14: 0.0107, 17: 0.0013, 20: 0.0142, 53: 0.0020}, 'source': 'HE iodine 02 mg/mL'}
        e = {'rho': 1.029, 'composition': {1: 0.0837, 5: 0.0005, 6: 0.6666, 7: 0.0214, 8: 0.1839, 11: 0.0017, 12: 0.0110, 14: 0.0107, 17: 0.0013, 20: 0.0142, 53: 0.0050}, 'source': 'HE iodine 05 mg/mL'}
        c = {'rho': 1.034, 'composition': {1: 0.0832, 5: 0.0005, 6: 0.6643, 7: 0.0212, 8: 0.1824, 11: 0.0017, 12: 0.0109, 14: 0.0106, 17: 0.0013, 20: 0.0140, 53: 0.0099}, 'source': 'HE iodine 10 mg/mL'}
        g = {'rho': 1.036, 'composition': {1: 0.0827, 5: 0.0005, 6: 0.6621, 7: 0.0211, 8: 0.1806, 11: 0.0017, 12: 0.0108, 14: 0.0105, 17: 0.0013, 20: 0.0139, 53: 0.0148}, 'source': 'HE iodine 15 mg/mL'}
        i = {'rho': 1.169, 'composition': {1: 0.0709, 6: 0.6266, 7: 0.0270, 8: 0.2307, 17: 0.0012, 20: 0.0436}, 'source': 'Calcium 050 mg/mL'}
        q = {'rho': 1.244, 'composition': {1: 0.0633, 6: 0.5724, 7: 0.0241, 8: 0.2574, 17: 0.0010, 20: 0.0818}, 'source': 'Calcium 100 mg/mL'}
        l = {'rho': 1.549, 'composition': {1: 0.0403, 6: 0.4079, 7: 0.0154, 8: 0.3381, 17: 0.0007, 20: 0.1976}, 'source': 'Calcium 300 mg/mL'}
        k = {'rho': 1.063, 'composition': {1: 0.0837, 5: 0.0003, 6: 0.6682, 7: 0.0216, 8: 0.1861, 11: 0.0013, 12: 0.0109, 14: 0.0079, 17: 0.0013, 20: 0.0177, 26: 0.0010}, 'source': 'HE Blood (iron), 040'}
        h = {'rho': 1.091, 'composition': {1: 0.0844, 5: 0.0002, 6: 0.6738, 7: 0.0218, 8: 0.1837, 11: 0.0008, 12: 0.0109, 14: 0.0050, 17: 0.0014, 20: 0.0170, 26: 0.0010}, 'source': 'HE Blood (iron), 070'}
        s = {'rho': 1.129, 'composition': {1: 0.0850, 5: 0.0001, 6: 0.6793, 7: 0.0220, 8: 0.1814, 11: 0.0003, 12: 0.0109, 14: 0.0022, 17: 0.0014, 20: 0.0164, 26: 0.0010}, 'source': 'HE Blood (iron), 100'}
        f = {'rho': 1.065, 'composition': {1: 0.0835, 5: 0.0003, 6: 0.6674, 7: 0.0215, 8: 0.1855, 11: 0.0013, 12: 0.0108, 14: 0.0078, 17: 0.0013, 20: 0.0177, 26: 0.0010, 53: 0.0019}, 'source': 'HE Blood 40 + 2 mg/mL iodine'}
        r = {'rho': 1.065, 'composition': {1: 0.0833, 5: 0.0003, 6: 0.6665, 7: 0.0215, 8: 0.1849, 11: 0.0012, 12: 0.0108, 14: 0.0078, 17: 0.0013, 20: 0.0176, 26: 0.0010, 53: 0.0038}, 'source': 'HE Blood 40 + 4 mg/mL iodine'}
        p = {'rho': 1.052, 'composition': {1: 0.0823, 5: 0.0004, 6: 0.6574, 7: 0.0205, 8: 0.1970, 11: 0.0015, 12: 0.0123, 14: 0.0094, 17: 0.0013, 20: 0.0179}, 'source': 'HE Brain #1481'}
        o = {'rho': 0.963, 'composition': {1: 0.0973, 5: 0.0005, 6: 0.7141, 7: 0.0271, 8: 0.1435, 11: 0.0018, 12: 0.0000, 14: 0.0111, 17: 0.0012, 20: 0.0034}, 'source': 'HE Adipose #1553'}
        a = {'rho': 1.023, 'composition': {1: 0.0841, 5: 0.0005, 6: 0.6698, 7: 0.0216, 8: 0.1849, 11: 0.0017, 12: 0.0110, 14: 0.0108, 17: 0.0013, 20: 0.0143}, 'source': 'HE Solid Water #1451'}

        self._labels = []
        self._labels.append({"pixel_value":  1.0, "material": CustomMaterial(a)}) #Mixture("he_solid_water")})
        self._labels.append({"pixel_value":  2.0, "material": CustomMaterial(c)}) #Mixture("he_iodine_10")})
        self._labels.append({"pixel_value":  3.0, "material": CustomMaterial(d)}) #Mixture("he_iodine_2")})
        self._labels.append({"pixel_value":  4.0, "material": CustomMaterial(e)}) #Mixture("he_iodine_5")})
        self._labels.append({"pixel_value":  5.0, "material": CustomMaterial(f)}) #Mixture("he_blood_rho_1_03_iodine_2")})
        self._labels.append({"pixel_value":  6.0, "material": CustomMaterial(g)}) #Mixture("he_iodine_15")})
        self._labels.append({"pixel_value":  7.0, "material": CustomMaterial(h)}) #Mixture("he_blood_rho_1_07")})
        self._labels.append({"pixel_value":  8.0, "material": CustomMaterial(i)}) #Mixture("he_calcium_50")})
        self._labels.append({"pixel_value":  9.0, "material": CustomMaterial(k)}) #Mixture("he_blood_rho_1_03")})
        self._labels.append({"pixel_value": 10.0, "material": CustomMaterial(l)}) #Mixture("he_calcium_300")})
        self._labels.append({"pixel_value": 11.0, "material": CustomMaterial(o)}) #Mixture("he_adipose")})
        self._labels.append({"pixel_value": 12.0, "material": CustomMaterial(p)}) #Mixture("he_brain")})
        self._labels.append({"pixel_value": 13.0, "material": CustomMaterial(q)}) #Mixture("he_calcium_100")})
        self._labels.append({"pixel_value": 14.0, "material": CustomMaterial(r)}) #Mixture("he_blood_rho_1_03_iodine_4")})
        self._labels.append({"pixel_value": 15.0, "material": CustomMaterial(s)}) #Mixture("he_blood_rho_1_1")})


__all__ = ['SheppLogan', 'ToshibaPhantom', 'SunMultiEnergyPhantom']
