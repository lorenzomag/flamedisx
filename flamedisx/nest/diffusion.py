"""Electron diffusion and S2 pulse-width models.

Parameterisations follow NEST (NESTCollaboration/nest, src/NEST.cpp,
``GetDiffLong_Liquid`` / ``GetDiffTran_Liquid`` and the per-electron loop in
``S2CalculationMode::Waveform``).

Unit conventions match the rest of flamedisx:
    drift_time      ns
    drift_velocity  cm / ns
    gas_gap         mm
    D_L, D_T        cm^2 / s
    S2 widths       ns
"""
import numpy as np

import flamedisx as fd
export, __all__ = fd.exporter()


##
# Diffusion coefficients
##

DIFFUSION_LONG_MODELS = ('nest_central', 'nest_high', 'nest_low')

S2_WIDTH_DEFINITIONS = {
    'sigma': 1.,
    'fwhm': 2.354820045,
    'w50': 1.348979500,   # central interval containing 50% of the area
    'w90': 3.289707253,   # central interval containing 90% of the area
}

__all__ += ['S2_WIDTH_DEFINITIONS', 'DIFFUSION_LONG_MODELS']

@export
def diffusion_longitudinal_liquid(drift_field_V_cm, model='nest_central'):
    """Longitudinal diffusion coefficient D_L in liquid xenon, in cm^2/s.

    :param drift_field_V_cm: drift field in V/cm
    :param model: one of
        'nest_central' -- fit to Aprile & Doke review, arXiv:1102.2865,
                          LUX Run03 and arXiv:1911.11580. NEST's default.
        'nest_high'    -- Njoya 2020 high-D_L model.
        'nest_low'     -- LZ 2023 (Dan Hunt) low-D_L model.
        The spread between models is a reasonable diffusion systematic.
    """
    field = np.asarray(drift_field_V_cm, dtype=float)

    if model == 'nest_central':
        return 57.381 * field ** -0.22221 + 127.27 * np.exp(-field / 32.821)
    elif model == 'nest_high':
        return 60. * field ** -0.16558 + 462. * np.exp(-field / 23.922)
    elif model == 'nest_low':
        return 66.35 * field ** -0.24855 + 36.85 * np.exp(-field / 35.661)

    raise ValueError(
        f"Unknown longitudinal diffusion model {model!r}; "
        f"expected one of {DIFFUSION_LONG_MODELS}")


@export
def diffusion_transverse_liquid(drift_field_V_cm):
    """Transverse diffusion coefficient D_T in liquid xenon, in cm^2/s.

    From arXiv:1609.04467 (EXO-200). Does not affect the S2 *time* width;
    it sets the transverse spread of the electron cloud, and hence the S2
    position resolution and the effective fiducial radius.
    """
    field = np.asarray(drift_field_V_cm, dtype=float)
    return 37.368 * field ** 0.093452 * np.exp(-8.1651e-5 * field)


@export
def diffusion_longitudinal_gas(gas_field_V_cm):
    """Longitudinal diffusion coefficient in gaseous xenon, in cm^2/s.

    Nygren / NEXT parameterisation, as used by NEST.
    """
    field = np.asarray(gas_field_V_cm, dtype=float)
    return (4.265
            + 19097. / field
            - 1.7397e6 / field ** 2
            + 1.2477e8 / field ** 3)


@export
def electron_trapping_time(drift_field_V_cm):
    """Mean electron trapping time at the liquid surface, in ns.

    NEST tunes this to LZ SR3, LUX Run03 and XENON10/100. The delay is
    exponentially distributed with this mean, so it contributes a variance
    of tau^2 and a positive skew to the S2 pulse -- both independent of depth.
    """
    field = np.asarray(drift_field_V_cm, dtype=float)
    return (0.28326 + 5303. / field ** 2) * 1e3




@export
class S2WidthMixin:
    """Adds a simulated ``s2_width`` column to a flamedisx source.

    Mix in *before* the nest source in the MRO, e.g.::

        class XLZDERSource(S2WidthMixin, XLZDSource, fd.nest.nestERSource):
            ...

    The width is simulated in ``_simulate_response``, after the model blocks
    have run, so it plays no part in ``_differential_rate``. If you later want
    the width in the likelihood it will need to become a proper ``fd.Block``.

    Expects the source to already define ``drift_field``, ``gas_field``
    (kV/cm), ``drift_velocity`` (cm/ns) and ``gas_gap`` (mm).
    """

    def setup_s2_width(self,
                       diffusion_long_model='nest_central',
                       diffusion_long_cm2_s=None,
                       gas_drift_velocity_mm_us=10.,
                       s2_width_extra_ns=0.,
                       include_electron_trapping=True,
                       include_gas_gap=True,
                       s2_width_definition='sigma'):
        """Configure the S2 width model. Call at the end of ``__init__``.

        :param diffusion_long_model: key into :func:`diffusion_longitudinal_liquid`
        :param diffusion_long_cm2_s: if given, overrides the model with a fixed D_L
        :param gas_drift_velocity_mm_us: electron drift velocity in the gas gap.
            Sanity check: gas_gap / this velocity should reproduce the
            single-electron pulse duration you expect (~1 us for a 10 mm gap).
        :param s2_width_extra_ns: extra width added in quadrature, for SPE
            shape, PMT transit time spread and digitiser response
        :param include_electron_trapping: include the surface-trapping tail
        :param include_gas_gap: include gas-gap diffusion and the EL transit
        :param s2_width_definition: 'sigma', 'fwhm', 'w50' or 'w90'
        """
        if s2_width_definition not in S2_WIDTH_DEFINITIONS:
            raise ValueError(
                f"Unknown s2_width_definition {s2_width_definition!r}; "
                f"expected one of {tuple(S2_WIDTH_DEFINITIONS)}")

        self.diffusion_long_model = diffusion_long_model
        if diffusion_long_cm2_s is None:
            self.diffusion_long = diffusion_longitudinal_liquid(
                self.drift_field, model=diffusion_long_model)
        else:
            self.diffusion_long = float(diffusion_long_cm2_s)
        self.diffusion_tran = diffusion_transverse_liquid(self.drift_field)

        self.gas_drift_velocity = gas_drift_velocity_mm_us * 1e-4  # cm/ns
        self.s2_width_extra = s2_width_extra_ns
        self.s2_width_definition = s2_width_definition
        self.s2_width_multiplier = S2_WIDTH_DEFINITIONS[s2_width_definition]

        # Depth-independent variance floor, in ns^2
        variance_floor = self.s2_width_extra ** 2

        if include_electron_trapping:
            # Exponential delay: variance = mean^2
            self.electron_trapping_time = electron_trapping_time(
                self.drift_field)
            variance_floor += self.electron_trapping_time ** 2
        else:
            self.electron_trapping_time = 0.

        if include_gas_gap:
            gas_gap_cm = self.gas_gap * 0.1
            # Transit time across the EL gap, ns
            self.gas_transit_time = gas_gap_cm / self.gas_drift_velocity
            # EL photons are emitted uniformly along the transit
            variance_floor += self.gas_transit_time ** 2 / 12.
            # Longitudinal diffusion within the gap
            self.diffusion_long_gas = diffusion_longitudinal_gas(
                self.gas_field * 1e3)
            sigma_gas = (np.sqrt(2. * self.diffusion_long_gas
                                 * self.gas_transit_time * 1e-9)
                         / self.gas_drift_velocity)
            variance_floor += sigma_gas ** 2
        else:
            self.gas_transit_time = 0.
            self.diffusion_long_gas = 0.

        self.s2_width_variance_floor = variance_floor

    def s2_width_diffusion(self, drift_time):
        """Longitudinal-diffusion contribution to the S2 sigma, in ns.

        sigma_z = sqrt(2 D_L t); sigma_t = sigma_z / v_drift.
        """
        sigma_z = np.sqrt(2. * self.diffusion_long
                          * np.asarray(drift_time, dtype=float) * 1e-9)
        return sigma_z / self.drift_velocity

    def s2_width_true(self, drift_time):
        """Second moment of the S2 photon arrival-time distribution, in ns.

        This is the width the pulse would have in the limit of infinitely
        many electrons, before the reported width definition is applied.
        """
        return np.sqrt(self.s2_width_diffusion(drift_time) ** 2
                       + self.s2_width_variance_floor)

        
    def simulate_s2_width(self, d):
        """Add ``s2_width_true`` and ``s2_width`` columns to ``d``, in place."""
        width_true = self.s2_width_true(d['drift_time'].values)

        # The measured width is a sample statistic. Photons from one electron
        # share that electron's diffusion and trapping offsets, so the number
        # of *independent* draws from the arrival-time distribution is set by
        # the electrons, not the photons. For a Gaussian the sample standard
        # deviation has relative error 1 / sqrt(2 (N - 1)). This is a slight
        # over-estimate of the fluctuation for the gas-gap terms, which are
        # resampled per photon.
        n_electrons = np.clip(d['electrons_detected'].values, 2, None)
        relative_error = 1. / np.sqrt(2. * (n_electrons - 1.))

        width = np.random.normal(loc=width_true,
                                 scale=width_true * relative_error)
        # A width estimator cannot go negative; the Gaussian is only a good
        # approximation for N >> 1, so clip rather than resample.
        width = np.clip(width, 1e-3 * width_true, None)

        d['s2_width_true'] = width_true * self.s2_width_multiplier
        d['s2_width'] = width * self.s2_width_multiplier

    def _simulate_response(self):
        d = super()._simulate_response()
        self.simulate_s2_width(d)
        return d