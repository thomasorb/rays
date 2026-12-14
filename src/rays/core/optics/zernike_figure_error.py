from __future__ import annotations

import numpy as np

from .wavefront_error import (
    WavefrontError
)


class ZernikeFigureError(
    WavefrontError
):
    """
    Random low-order Zernike figure error.

    The generated figure is scaled so that
    its PV matches the requested specification.

    Current modes:

        Z2 : Tilt X
        Z3 : Tilt Y
        Z4 : Defocus
        Z5 : Astigmatism 0°
        Z6 : Astigmatism 45°
    """

    def __init__(
        self,
        pupil_radius,
        target_pv_opd,
        seed=None,
    ):

        self.pupil_radius = (
            float(pupil_radius)
        )

        self.target_pv_opd = (
            float(target_pv_opd)
        )

        self.rng = np.random.default_rng(
            seed
        )

        self.coeffs = None

        self.randomize()

    # ==================================================
    # Factory constructors
    # ==================================================

    @classmethod
    def mirror_lambda_pv(
        cls,
        wavelength,
        ratio,
        pupil_radius,
        seed=None,
    ):
        """
        Mirror specified as λ/N PV.

        Reflection doubles OPD.
        """

        pv_surface = (
            wavelength / ratio
        )

        pv_opd = (
            2.0 * pv_surface
        )

        return cls(
            pupil_radius=pupil_radius,
            target_pv_opd=pv_opd,
            seed=seed,
        )

    # --------------------------------------------------

    @classmethod
    def beamsplitter_lambda_pv(
        cls,
        wavelength,
        ratio,
        pupil_radius,
        seed=None,
    ):
        """
        Beamsplitter specified as λ/N PV.

        First approximation:
        no factor 2.
        """

        pv_surface = (
            wavelength / ratio
        )

        pv_opd = pv_surface

        return cls(
            pupil_radius=pupil_radius,
            target_pv_opd=pv_opd,
            seed=seed,
        )

    # ==================================================
    # Internal helpers
    # ==================================================

    def _evaluate_zernikes(
        self,
        x,
        y,
        coeffs,
    ):

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        r = np.sqrt(x * x + y * y) / self.pupil_radius
        # No error outside the pupil.
        return np.where(r > 1.0, 0.0, self._evaluate_zernikes(x, y, self.coeffs))

    # ==================================================
    # Diagnostics
    # ==================================================

    def statistics(
        self,
        npts=256,
    ):

        rmax = self.pupil_radius

        x = np.linspace(
            -rmax,
             rmax,
             npts,
        )

        y = np.linspace(
            -rmax,
             rmax,
             npts,
        )

        X, Y = np.meshgrid(
            x,
            y,
        )

        R = np.sqrt(
            X**2 + Y**2
        )

        mask = (
            R <= rmax
        )

        values = (
            self._evaluate_zernikes(
                X[mask],
                Y[mask],
                self.coeffs,
            )
        )

        rms = np.std(values)

        pv = (
            np.max(values)
            - np.min(values)
        )

        return {
            "rms_nm": rms * 1e9,
            "pv_nm": pv * 1e9,
        }

    # --------------------------------------------------

    def opd_map(
        self,
        npts=256,
    ):
        """
        OPD [m] sampled on a square grid over the pupil (NaN outside).

        Returns ``(x, y, opd)`` where ``x`` and ``y`` are the 1D axes (mm).
        Use :func:`rays.viz.plot_wavefront_error` to display it.
        """

        rmax = self.pupil_radius

        x = np.linspace(-rmax, rmax, npts)
        y = np.linspace(-rmax, rmax, npts)

        X, Y = np.meshgrid(x, y)
        mask = np.sqrt(X**2 + Y**2) <= rmax

        opd = np.full(X.shape, np.nan)
        opd[mask] = self._evaluate_zernikes(
            X[mask],
            Y[mask],
            self.coeffs,
        )

        return x, y, opd
