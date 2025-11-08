from numpy.typing import ArrayLike
from array_api_compat import device, size
from .method import ReconMethod
from ambr import Projector, Geometry, Modality

class FBP(ReconMethod):
    """Filtered Backprojection

    Implementation of the Filtered Backprojection algorithm, based on the version described by:
    G.L. Zeng, “Revisit of the Ramp Filter,” IEEE Trans. Nucl. Sci. 62(1), 131-136 (2015).

    FDK based on the implementation by M. Mikerov: https://github.com/radboud-axti/BCT-Recon-fork

    Attributes
    -------------------
    recon: ArrayLike
        Current value of the reconstruction volume.

    Methods
    -----------------
    iterate(self, n_iter: int = 1, initial_estimate: ArrayLike = None)
        Run the iterative FBP reconstruction for a specific number of iterations.
    """

    def __init__(self, projector: Projector, sinogram: ArrayLike, *, number_of_subsets: int = None, 
                 method: str = "direct", filter: str = "ramp", cutoff_frequency: float = 1.0):
        """Implementation of the Filtered Backprojection algorithm

        Args:
            projector (Projector): Any projector from the ambr.projector module.
            sinogram (ArrayLike): Sinogram in log-converted domain.
        """
        super().__init__(projector, sinogram, number_of_subsets=number_of_subsets)
        self._method = method
        self._filter = None
        self._fsino = None

        # Generate filter
        self._filter = self._create_fbp_filter(self.geometry, filter, cutoff_frequency)

        # Calculate weigths
        self._cos_weight = self._cosine_weights()
        self._fbp_weight = self.geometry.fbp_weight

        # Store sinogram for iterative follow-up if required
        if method not in {"direct", "iterative", "filter"}:
            raise ValueError("Selected FBP method is not valid.")
        if method in {"iterative"}:
            self._sinogram = self._xp.asarray(sinogram, copy=True)
        else:
            self._sinogram = None

        # Perform FBP reconstruction
        sinogram = self._apply_filter(sinogram)
        self._projector.prepare_back()

        # Perform backprojection
        if method not in {"filter"}:
            si, sj, sk = self.geometry.subset0_ijk
            tempsino = self._xp.zeros_like(sinogram[si:sj:sk,...])
            for subset in self.geometry.subsets:
                si = subset["offset"]
                na = subset["len"]
                tempsino[:na:,...] = sinogram[si:sj:sk,...]
                self._projector.back(self._recon, tempsino, subset=subset, method="add")

    def _apply_filter(self, sinogram: ArrayLike) -> ArrayLike:
        # Apply cosine weights
        sinogram *= self._cos_weight
        if self._method not in {"iterative"}:
            self._cos_weight = None

        # Filter projection data
        for a in range(sinogram.shape[0]):
            tmp  = self._xp.fft.rfft(sinogram[a,...], axis=0)
            tmp *= self._filter
            tmp  = self._xp.fft.irfft(tmp, axis=0)
            tmp *= self._xp.pi
            sinogram[a,...] = tmp

        if self._method not in {"iterative"}:
            self._filter = None

        # Apply weight factors
        sinogram *= self._fbp_weight

        # Store filtered sinogram for motion correction follow-up if required
        if self._method in {"filter"}:
            self._fsino = self._xp.asarray(sinogram, copy=True)

        return sinogram

    def _create_fbp_filter(self, geometry: Geometry, filter: str = "ramp", cutoff: float = 1.0) -> ArrayLike:
        """Generate FBP reconstruction filter

        Args:
            geometry (Geometry): Reconstruction geometry
            filter (str, optional): Filter type. Valid options:
                "ramp", "ram-lak": default filter

        Raises:
            ValueError: Unknown filter type.

        Returns:
            ArrayLike: Filter in frequency domain
        """
        # 1. Generate frequency
        n = geometry.projection_size[1]
        frequency = self._xp.fft.fftfreq(n,d=1/n)
        frequency = self._xp.astype(frequency, self._xp.float32)
        frequency[0] = 1

        # 2. Generate ramp filter
        f = self._create_ramp_filter(frequency)
        frequency = frequency[:size(f):]

        # 3. Modify ramp filter if requested
        frequency /= self._xp.max(frequency)
        frequency *= self._xp.pi / cutoff
        if filter.lower() == "shepp-logan" or filter.lower() == "sinc":
            f[1:] *= self._xp.sin(frequency[1:] / 2 ) / (frequency[1:] / 2 )
        elif filter.lower() == "cosine":
            f[1:] *= self._xp.cos(frequency[1:] / 2)
        elif filter.lower() == "hamming":
            f[1:] *= 25.0/46.0 + 21.0/46.0 * self._xp.cos(frequency[1:])
        elif filter.lower() == "hann":
            f[1:] *= 0.5 + 0.5 * self._xp.cos(frequency[1:])
        elif filter.lower() == "ramp" or filter.lower() == "ram-lak":
            pass
        else:
            raise ValueError("Unknown filter type: {}".format(filter))
        f[frequency > self._xp.pi * cutoff] = 0

        # 4. Make array dimensions broadcastable to sinogram dimensions
        if self._sinogram.ndim == 3: f = f[:,None]

        return f

    def _create_ramp_filter(self, frequency: ArrayLike) -> ArrayLike:
        """G.L. Zeng, “Revisit of the Ramp Filter,” IEEE Trans. Nucl. Sci. 62(1), 131-136 (2015)."""
        filter = -1 / (self._xp.pi * frequency)**2
        filter = self._xp.where(frequency % 2 == 0, self._ZERO, filter)
        filter[0] = 0.25
        return self._xp.fft.rfft(filter)

    def _cosine_weights(self) -> ArrayLike:

        fp32 = self._xp.float32
        devx = device(self._sinogram)

        geometry = self._projector.geometry
        if self._sinogram.ndim == 2:
            if geometry.systype == Modality.DBT:
                # Requires weights for each projections
                raise NotImplementedError
            else:
                _, nu = geometry.projection_size
                du = self._xp.asarray(geometry.vector_u, device=devx)
                off = self._xp.asarray(geometry.detector_offset, device=devx)
                src = self._xp.asarray(geometry.source_position, device=devx)
                gridu = self._xp.arange(nu, dtype=fp32, device=devx)
                gridu = gridu[:,None] + 0.5

                weights  = self._xp.ones((nu,2), dtype=fp32, device=devx)
                weights *= off[None,:]
                weights += du * gridu
                weights -= src[None,:]
                weights *= weights
                weights  = self._xp.sum(weights, axis=1, dtype=fp32)

        if self._sinogram.ndim == 3:
            if geometry.systype == Modality.DBT:
                # Requires weights for each projections
                raise NotImplementedError
            else:
                _, nu, nv = geometry.projection_size
                du = self._xp.asarray(geometry.vector_u, device=devx)
                dv = self._xp.asarray(geometry.vector_v, device=devx)
                off = self._xp.asarray(geometry.detector_offset, device=devx)
                src = self._xp.asarray(geometry.source_position, device=devx)
                gridu = self._xp.arange(nu, dtype=fp32, device=devx)
                gridu = gridu[:,None,None] + 0.5
                gridv = self._xp.arange(nv, dtype=fp32, device=devx)
                gridv = gridv[None,:,None] + 0.5

                weights  = self._xp.ones((nu,nv,3), dtype=fp32, device=devx)
                weights *= off[None,None,:]
                weights += du * gridu
                weights += dv * gridv
                weights -= src[None,None,:]
                weights *= weights
                weights  = self._xp.sum(weights, axis=2, dtype=fp32)

        return self._xp.min(weights) / weights

    def iterate(self, n_iter: int = 1) -> ArrayLike:
        """Run the FBP reconstruction for a specific number of iterations.

        Nuyts, J. and Fulton, R., “Iterative FDK reconstruction for helical CT of the head with rigid motion compensation,”
        in [The 6th Int. Conf. on Image Formation in X-Ray Computed Tomography], 248-251 (2020).

        Args:
            n_iter (int, optional): Number of iterations. Defaults to 1.

        Returns:
            ArrayLike: Reconstructed volume.
        """
        if self._sinogram is None:
            raise ValueError('FBP method was not set as "iterative" at creation.')

        si, sj, sk = self.geometry.subset0_ijk

        update = self._xp.zeros_like(self._recon)
        calctrans = self._xp.zeros_like(self._sinogram[si:sj:sk,...])

        if self._projector._sino is None:
            self._projector.prepare_proj()

        for n in range(n_iter):

            if n > 0: update *= 0

            for subset in self.geometry.subsets:

                si = subset["offset"]
                na = subset["len"]

                # 1. Apply forward model
                self._projector.proj(self._recon, calctrans, subset=subset)

                # 2. Find residual signal
                calctrans[:na:,...] -= self._sinogram[si:sj:sk,...]

                # 3. Apply FBP of residual as update
                calctrans = self._apply_filter(calctrans)
                self._projector.back(update, calctrans, subset=subset, method="add")

            # Subsets are only used to reduce memory use -> apply accumulated update after all subsets
            self._recon -= update

        del update
        del calctrans

        return self._recon

    @property
    def filtered_projections(self) -> ArrayLike:
        return self._fsino

__all__ = ['FBP']
