"""
Check BatchedLikelihood against bilby's GravitationalWaveTransient on points around an
injection, for each combination of time and distance marginalisation; the post-processing
(SNRs, per-detector log likelihoods, time and distance draws) against bilby's; and the
orbital phase marginalisation against brute-force integration over the phase.

    python -m bilby_batched.selfcheck [cpu|cuda]

runs it with a toy time-domain waveform, then with IMRPhenomXHM (bilby's lal_binary_black_hole) through
bilby_batched.waveforms: its modes (lal_modes, against bilby's own polarisations) and point by point
(pointwise). run() takes any bilby source model and its batched version.
"""
import os
import sys
import tempfile

import bilby
import numpy as np
from bilby.gw.conversion import convert_to_lal_binary_black_hole_parameters

from bilby_batched import BatchedLikelihood


def toy_modes(time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn):
    """{m: H_m} of a toy signal with m = +-2, +-3 parts: a sine-Gaussian whose frequency and
    amplitude follow the chirp mass, spins and distance, the merger at time_array[0] (wrapped
    around the segment). Broadcasts over parameter arrays: H_m is (n, T) or (T,)."""
    m1, m2, c1, c2, d, theta = (np.asarray(a, dtype=float)[..., None] for a in
                                (mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn))
    t = time_array - time_array[0]
    duration = len(t) * (t[1] - t[0])
    tau = np.where(t >= duration / 2, t - duration, t)
    mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    f = 100 * (28 / mc) * (1 + 0.2 * (m1 * c1 + m2 * c2) / (m1 + m2))  # of the m = 2 part
    psi = np.pi * f * tau
    env = 1e-21 * (mc / 28) * (800 / d) * np.exp(-0.5 * (tau / 0.03) ** 2)
    up, down = ((1 + np.cos(theta)) / 2) ** 2, ((1 - np.cos(theta)) / 2) ** 2
    odd = 0.5 * (m1 - m2) / (m1 + m2) * np.sin(theta)
    return {2: env * up * np.exp(-2j * psi), -2: env * down * np.exp(2j * psi),
            3: odd * env * up * np.exp(-3j * psi), -3: -odd * env * down * np.exp(3j * psi)}


def toy_source(time_array, mass_1, mass_2, luminosity_distance, chi_1, chi_2, theta_jn, phase, **kwargs):
    """bilby time-domain source model of toy_modes."""
    modes = toy_modes(time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn)
    h = sum(H * np.exp(-1j * m * phase) for m, H in modes.items())
    return dict(plus=h.real, cross=-h.imag)


def toy_waveform(parameters, times):
    """Batched toy_modes, for BatchedLikelihood."""
    keys = ['mass_1', 'mass_2', 'chi_1', 'chi_2', 'luminosity_distance', 'theta_jn']
    return toy_modes(times, **{k: parameters[k] for k in keys})


def run(source_model, waveform, device='cpu', tol=1e-8, frequency_domain=False, waveform_arguments=None,
        orbital_phase=True):
    """Run the checks for a bilby source model of an aligned-spin BBH (time domain, or frequency domain with
    frequency_domain=True; waveform_arguments for its generator) and its batched version `waveform` (see
    BatchedLikelihood); tol: relative tolerance on log L. orbital_phase=False skips the orbital-phase
    marginalisation checks, for a waveform evaluated at the phase ({0: ...})."""
    bilby.core.utils.logger.setLevel('ERROR')
    bilby.core.utils.random.seed(0)  # the noise realisation
    rng = np.random.default_rng(1)
    duration, fs, t_c = 4.0, 2048.0, 1126259642.4
    injection = dict(chirp_mass=28.0, mass_ratio=0.5, chi_1=0.3, chi_2=-0.2, luminosity_distance=800.0,
                     theta_jn=0.8, phase=1.3, ra=1.2, dec=-0.4, psi=0.6, geocent_time=t_c)
    wfg = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=fs, start_time=t_c + 2 - duration,
        parameter_conversion=convert_to_lal_binary_black_hole_parameters, waveform_arguments=waveform_arguments,
        **{('frequency' if frequency_domain else 'time') + '_domain_source_model': source_model})
    ifos = bilby.gw.detector.InterferometerList(['H1', 'L1', 'V1'])
    ifos.set_strain_data_from_power_spectral_densities(
        sampling_frequency=fs, duration=duration, start_time=t_c + 2 - duration)
    ifos.inject_signal(waveform_generator=wfg, parameters=injection, raise_error=False)
    for ifo in ifos:
        ifo.minimum_frequency = 20
    lookup = os.path.join(tempfile.gettempdir(), 'bilby_batched_selfcheck_distance_lookup.npz')

    def make_priors():
        priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
        priors['chirp_mass'] = bilby.core.prior.Uniform(25, 31)
        priors['mass_ratio'] = bilby.core.prior.Uniform(0.2, 1)
        priors['luminosity_distance'] = bilby.gw.prior.UniformSourceFrame(300, 1500, name='luminosity_distance')
        priors['geocent_time'] = bilby.core.prior.Uniform(t_c - 0.05, t_c + 0.05)
        for key in ['chi_1', 'chi_2']:
            priors[key] = bilby.core.prior.Uniform(-0.8, 0.8)
        return priors

    def marg_keys(marg):
        return [k for m, k in [('time', 'geocent_time'), ('distance', 'luminosity_distance')] if m in marg]

    def batched_likelihood(reference, **kwargs):
        return BatchedLikelihood(reference, waveform, device=device, **kwargs)

    rec_got, rec_expected = {}, {}

    def check(got, expected, label, atol=0.0):
        err = np.abs(got - expected)
        print(f'{label:34s} max |difference| {err.max():.2e}, log L {expected.min():9.1f} .. {expected.max():7.1f}')
        assert err.max() < max(atol, tol * max(1.0, np.abs(expected).max())), f'{label}: mismatch'

    for marg in [(), ('time',), ('distance',), ('time', 'distance')]:
        priors = make_priors()
        reference = bilby.gw.likelihood.GravitationalWaveTransient(
            ifos, wfg, priors=priors, time_marginalization='time' in marg,
            distance_marginalization='distance' in marg, distance_marginalization_lookup_table=lookup)
        # points from the (now partly fixed) priors, plus the injection with the fixed values
        samples = priors.sample(40)
        fixed = {k: v for k, v in priors.sample(1).items() if priors[k].is_fixed}
        point = {**injection, **{k: float(v[0]) for k, v in fixed.items()}}
        if 'time_jitter' in samples:
            point['time_jitter'] = 0.0
        samples = {k: np.append(v, point[k]) for k, v in samples.items() if k in point}
        n = len(samples['phase'])

        expected = np.array([reference.log_likelihood_ratio({k: v[i] for k, v in samples.items()})
                             for i in range(n)])
        batched = batched_likelihood(reference)
        check(batched.log_likelihood_ratio(samples), expected, f'{"+".join(marg) or "no"} marginalisation')

        # post-processing: SNRs at the reconstructed parameters and per-detector log L (bilby
        # sums time on its coarse grid, so only without time marginalisation) against bilby
        rec = batched.reconstruct_marginalised(samples, rng=0)
        for i in range(n):
            sample = {**{k: v[i] for k, v in samples.items()}, **{k: rec[k][i] for k in marg_keys(marg)}}
            pol = wfg.frequency_domain_strain(dict(sample))
            for ifo in ifos:
                snrs = reference.calculate_snrs(pol, ifo, return_array=False, parameters=dict(sample))
                for key, value in [('matched_filter_snr', snrs.complex_matched_filter_snr),
                                   ('optimal_snr', snrs.optimal_snr_squared.real ** 0.5)]:
                    rec_expected.setdefault(key, []).append(value)
                    rec_got.setdefault(key, []).append(rec[f'{ifo.name}_{key}'][i])
            if 'time' not in marg:
                per_ifo = reference.compute_per_detector_log_likelihood({k: v[i] for k, v in samples.items()})
                for ifo in ifos:
                    rec_expected.setdefault('log_likelihood', []).append(per_ifo[f'{ifo.name}_log_likelihood'])
                    rec_got.setdefault('log_likelihood', []).append(rec[f'{ifo.name}_log_likelihood'][i])
        for key in list(rec_got):
            got, exp = np.array(rec_got.pop(key)), np.array(rec_expected.pop(key))
            check(np.abs(got - exp), np.zeros(len(exp)), f'  per-detector {key}', atol=tol * np.abs(exp).max())
        # draws at the injection: time against its exact conditional posterior (bilby's own time
        # draws are blurred by its 16384 Hz grid), distance against bilby's draws
        ours = batched.reconstruct_marginalised({k: np.repeat(v[-1:], 2000) for k, v in samples.items()}, rng=1)
        if 'time' in marg:
            exact = bilby.gw.likelihood.GravitationalWaveTransient(
                ifos, wfg, priors=make_priors(), distance_marginalization='distance' in marg,
                distance_marginalization_lookup_table=lookup)
            t = ours['geocent_time']
            grid_t = np.median(t) + np.linspace(-6, 6, 241) * t.std()
            log_p = np.array([exact.log_likelihood_ratio({**point, 'geocent_time': g}) for g in grid_t])
            w = np.exp(log_p - log_p.max())
            mean = (w * grid_t).sum() / w.sum()
            sd = np.sqrt((w * (grid_t - mean) ** 2).sum() / w.sum())
            print(f'{"":34s} time draws: mean - exact {(t.mean() - mean) * 1e6:+.2f} us '
                  f'(standard error {sd / np.sqrt(len(t)) * 1e6:.2f}), sd {t.std() * 1e6:.1f} us vs exact {sd * 1e6:.1f}')
            assert abs(t.mean() - mean) < 5 * sd / np.sqrt(len(t)) and abs(t.std() / sd - 1) < 0.1, 'time draws'
        if 'distance' in marg:
            from scipy.stats import ks_2samp
            bilby.core.utils.random.seed(1)
            theirs = [reference.generate_posterior_sample_from_marginalized_likelihood(dict(point))['luminosity_distance']
                      for _ in range(300)]
            p_value = ks_2samp(ours['luminosity_distance'], theirs).pvalue
            print(f'{"":34s} distance draws vs bilby: KS p-value {p_value:.2f}')
            assert p_value > 1e-3, 'distance draws differ from bilby'

        # orbital phase: the injection and points near it, against the batched likelihood
        # above at 2048 phases (a rectangle rule, converged at this SNR)
        near = {k: np.repeat(v[-1:], 4) for k, v in samples.items()}
        near['chirp_mass'] = near['chirp_mass'] + rng.normal(0, 0.05, 4)
        near['theta_jn'] = near['theta_jn'] + rng.normal(0, 0.2, 4)
        if 'time' in marg:
            # bilby's ~1 ms time grid is coarse for a loud signal: log L moves with the jitter;
            # upsampled it converges and stops depending on it
            jitter = {k: np.repeat(v[-1:], 9) for k, v in near.items()}
            jitter['time_jitter'] = np.linspace(-0.5, 0.5, 9) * reference._delta_tc
            for phase_marg in (False, True) if orbital_phase else (False,):
                coarse, fine, finer = (batched_likelihood(reference, time_upsampling=u,
                                                          orbital_phase_marginalization=phase_marg)
                                       .log_likelihood_ratio(jitter) for u in (1, 'auto', 128))
                label = '  + orbital phase' if phase_marg else ''
                print(f'{"":34s} log L spread over the jitter range{label}: {np.ptp(coarse):.2f} on '
                      f'bilby\'s grid, {np.ptp(fine):.1e} with time_upsampling="auto"')
                check(fine, finer, f'  time upsampling auto vs x128{label}', atol=1e-4)  # quadrature convergence
        if not orbital_phase:
            continue
        n_phi = 2048
        grid = {k: np.repeat(v, n_phi) for k, v in near.items()}
        grid['phase'] = np.tile(np.linspace(0, 2 * np.pi, n_phi, endpoint=False), 4)
        brute = batched.log_likelihood_ratio(grid).reshape(4, n_phi)
        brute = np.logaddexp.reduce(brute, axis=1) - np.log(n_phi)
        marginal = batched_likelihood(reference, orbital_phase_marginalization=True)
        check(marginal.log_likelihood_ratio(near), brute, f'  + orbital phase (vs brute force)')
        drawn = marginal.sample_orbital_phase({k: np.repeat(v[-1:], 400) for k, v in near.items()}, rng=0)
        print(f'{"":34s} phase draws at the injection: circular mean {np.angle(np.exp(1j * drawn).mean()):.3f}, '
              f'resultant length {np.abs(np.exp(1j * drawn).mean()):.3f} (injected {injection["phase"]})')
    print('OK')


if __name__ == '__main__':
    from bilby.gw.source import lal_binary_black_hole

    from bilby_batched.waveforms import lal_modes, pointwise
    device = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    print('toy time-domain waveform')
    run(toy_source, toy_waveform, device=device)
    xhm = dict(waveform_approximant='IMRPhenomXHM', reference_frequency=20.0, minimum_frequency=20.0)
    # IMRPhenomXHM is sensitive to the last bits of its inputs at some parameters: bilby converts parameters one
    # point at a time and the batched likelihood a whole array at once, which can round the masses differently by
    # 1 ulp and change the waveform by up to ~2e-6; and LAL's modes and polarisations (bilby's reference) differ by
    # ~1e-8 typically, up to ~1e-5 (relative L2 norm, at 200-300 Hz). The tolerance allows for both
    print('IMRPhenomXHM modes (lal_modes) against bilby\'s lal_binary_black_hole')
    run(lal_binary_black_hole, lal_modes(xhm, device=device), device=device, tol=1e-5, frequency_domain=True,
        waveform_arguments=xhm)
    print('IMRPhenomXHM point by point (pointwise)')
    run(lal_binary_black_hole, pointwise(lal_binary_black_hole, xhm, device=device), device=device,
        tol=1e-5, frequency_domain=True, waveform_arguments=xhm, orbital_phase=False)
