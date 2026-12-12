"""
Batched waveforms for BatchedLikelihood from waveform models that evaluate one point at a time.

pointwise(source_model, waveform_arguments): any bilby source model (e.g. bilby.gw.source.lal_binary_black_hole
    with any LAL approximant, precessing ones included), evaluated point by point and returned at each point's
    phase: use it without orbital_phase_marginalization.
lal_modes(waveform_arguments): the modes of an aligned-spin LAL frequency-domain approximant with higher modes
    (e.g. IMRPhenomXHM), from lalsimulation.SimInspiralChooseFDModes, matching bilby's lal_binary_black_hole with
    the same waveform_arguments: the orbital phase can then be marginalised exactly.

Both take an optional multiprocessing pool to spread each batch over processes.
"""
import numpy as np
import torch

# bilby.gw.source.lal_binary_black_hole's defaults (its maximum_frequency defaults to the last frequency)
_LAL_DEFAULTS = dict(waveform_approximant='IMRPhenomPv2', reference_frequency=50.0, minimum_frequency=20.0,
                     catch_waveform_errors=False, pn_spin_order=-1, pn_tidal_order=-1, pn_phase_order=-1,
                     pn_amplitude_order=0)


def _map(pool, func, rows):
    if pool is None:
        return [func(*row) for row in rows]
    return pool.starmap(func, rows, chunksize=max(1, len(rows) // (4 * pool._processes)))


def _rows(parameters, keys):
    """Per-point dicts of the parameters in keys."""
    keys = [k for k in keys if k in parameters]
    columns = [np.broadcast_to(np.asarray(parameters[k], dtype=float), np.shape(parameters['mass_1'])) for k in keys]
    return [dict(zip(keys, map(float, values))) for values in zip(*columns)]


def _call_source(source_model, x, point, waveform_arguments):
    h = source_model(x, **point, **waveform_arguments)
    if h is None:
        raise ValueError(f'the source model returned None at {point}')
    return h['plus'], h['cross']


def pointwise(source_model, waveform_arguments=None, frequency_domain=True, device='cpu', pool=None):
    """Batched version of a bilby source model (frequency domain, or time domain with frequency_domain=False),
    evaluated one point at a time: {0: (h_plus, h_cross)} in the frequency domain, {0: h_plus - i h_cross} in the
    time domain, at parameters['phase']. Pass the waveform generator's waveform_arguments."""
    from bilby.core.utils import infer_parameters_from_function
    keys = infer_parameters_from_function(source_model)
    waveform_arguments = dict(waveform_arguments or {})

    def waveform(parameters, x):
        out = _map(pool, _call_source, [(source_model, x, point, waveform_arguments)
                                        for point in _rows(parameters, keys)])
        plus, cross = (torch.as_tensor(np.stack(h), device=device) for h in zip(*out))
        return {0: (plus, cross)} if frequency_domain else {0: plus - 1j * cross}
    return waveform


def _lal_point(frequencies, point, waveform_arguments):
    """{m: (P_m, C_m)} of one point: h~_plus = sum_m P_m exp(-i m phase), likewise h~_cross."""
    import lal
    import lalsimulation as lalsim
    from bilby.gw.source import set_waveform_dictionary
    kwargs = {**_LAL_DEFAULTS, 'maximum_frequency': frequencies[-1], **waveform_arguments}
    approximant = lalsim.GetApproximantFromString(kwargs.pop('waveform_approximant'))
    f_ref, f_min, f_max = (kwargs.pop(k) for k in ('reference_frequency', 'minimum_frequency', 'maximum_frequency'))
    kwargs.pop('catch_waveform_errors')
    if kwargs['pn_amplitude_order'] != 0:
        raise NotImplementedError('lal_modes: pn_amplitude_order != 0')
    lal_dict = set_waveform_dictionary(kwargs)
    spins = []
    for i in (1, 2):
        a, tilt = point.get(f'a_{i}', 0.0), point.get(f'tilt_{i}', 0.0)
        if abs(a * np.sin(tilt)) > 1e-10:
            raise ValueError('lal_modes is for aligned spins (tilts 0 or pi)')
        spins.append(a * np.cos(tilt))
    df = frequencies[1] - frequencies[0]
    modes = lalsim.SimInspiralChooseFDModes(
        point['mass_1'] * lal.MSUN_SI, point['mass_2'] * lal.MSUN_SI, 0.0, 0.0, spins[0], 0.0, 0.0, spins[1],
        df, f_min, f_max, f_ref, 0.0, point['luminosity_distance'] * 1e6 * lal.PC_SI, point['theta_jn'],
        lal_dict, approximant)
    # each mode on the two-sided grid f = (j - c) df, c the middle index: h~ = FT of h_plus - i h_cross
    # = sum_lm h~_lm(f) Y_lm(theta_jn, pi/2 - phase) = sum_m A_m(f) exp(-i m phase)
    A = {}
    while modes is not None:
        A[modes.m] = A.get(modes.m, 0) + modes.mode.data.data * \
            lal.SpinWeightedSphericalHarmonic(point['theta_jn'], np.pi / 2, -2, modes.l, modes.m)
        modes = modes.next
    n_f = len(frequencies)
    c = (len(next(iter(A.values()))) - 1) // 2
    k = min(n_f, c + 1)
    bounds = (frequencies >= f_min) & (frequencies <= f_max)

    def side(a, sign):  # a at +f (sign 1) or -f (sign -1) on bilby's frequencies, zero beyond the series
        out = np.zeros(n_f, dtype=complex)
        out[:k] = a[c + sign * np.arange(k)]
        return out
    # h~_plus(f) = (h~(f) + conj h~(-f)) / 2, h~_cross(f) = i (h~(f) - conj h~(-f)) / 2, h_plus and h_cross being real
    out = {}
    for m in set(A) | {-m for m in A}:
        pos = side(A[m], 1) if m in A else 0
        neg = np.conj(side(A[-m], -1)) if -m in A else 0
        out[m] = (bounds * 0.5 * (pos + neg), bounds * 0.5j * (pos - neg))
    return out


def lal_modes(waveform_arguments, device='cpu', pool=None):
    """Batched modes of an aligned-spin LAL frequency-domain approximant with higher modes, for a waveform
    generator with frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole and these
    waveform_arguments (approximant, reference/minimum/maximum frequency, mode_array, ...; bilby's defaults
    otherwise). Approximants: those lalsimulation.SimInspiralChooseFDModes supports, e.g. IMRPhenomXHM."""
    waveform_arguments = dict(waveform_arguments)
    keys = ['mass_1', 'mass_2', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'luminosity_distance', 'theta_jn']

    def waveform(parameters, frequencies):
        out = _map(pool, _lal_point, [(frequencies, point, waveform_arguments) for point in _rows(parameters, keys)])
        return {m: tuple(torch.as_tensor(np.stack([o[m][j] for o in out]), device=device) for j in (0, 1))
                for m in out[0]}
    return waveform
