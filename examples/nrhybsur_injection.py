"""
Injection and recovery with NRHybSur3dq8 (aligned spins, higher modes, through gwsurrogate) as the waveform,
using nessai or pocoMC with the likelihood evaluated in batches and the orbital phase marginalised exactly.

    pip install "bilby-batched[nessai]" gwsurrogate     # or [pocomc]
    python examples/nrhybsur_injection.py --check       # checks (see below), then exit
    python examples/nrhybsur_injection.py --workers 16 --device cuda --outdir outdir_nrhybsur

gwsurrogate evaluates one waveform at a time on the CPU, so the batched waveform spreads each batch over
--workers processes; the likelihood itself runs on --device. At ~0.2 s per waveform, the surrogate dominates the
cost: a nessai run (~300k evaluations) takes about an hour with 16 workers. The first run downloads the surrogate
data (~200 MB).

--check compares the mode sum used here with gwsurrogate's own waveform at an inclination and phase, then runs
bilby_batched.selfcheck with this model (batched likelihood against bilby's, post-processing, phase marginalisation);
~20 min, as bilby's reference likelihood evaluates the surrogate one point at a time.
"""
import os

# Before numpy is imported: one BLAS/OpenMP thread per worker process. HTCondor (and some other batch systems)
# set OPENBLAS_NUM_THREADS etc. to the requested CPUs, and OpenBLAS reads that before OMP_NUM_THREADS.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import multiprocessing as mp

import gwsurrogate  # noqa: E402  (before torch)
import bilby  # noqa: E402
import lal  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from bilby.gw.conversion import convert_to_lal_binary_black_hole_parameters  # noqa: E402

from bilby_batched import BatchedLikelihood, BatchedNessai, BatchedPocoMC  # noqa: E402

SUR = gwsurrogate.LoadSurrogate("NRHybSur3dq8")
T_END = SUR._sur_dimless.domain[-1]  # the waveform ends this long after its peak (t = 0), in units of M
TAPER = 0.2  # s, the rise of the window on the start of the segment
F_REF = 20.0  # Hz: `phase` is the orbital phase where the (2,2) mode has this frequency, as bilby's reference_frequency


def _sur_modes(time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, **kwargs):
    """gwsurrogate's (l, m) modes on a grid ending within the ringdown, the peak at sample k."""
    dt, n = time_array[1] - time_array[0], len(time_array)
    k = n - 1 - int(T_END * (mass_1 + mass_2) * lal.MTSUN_SI / dt)
    tau = (np.arange(n) - k) * dt
    _, h, _ = SUR(mass_1 / mass_2, [0, 0, chi_1], [0, 0, chi_2], M=mass_1 + mass_2, dist_mpc=luminosity_distance,
                  times=tau, f_low=0, f_ref=F_REF, units="mks", **kwargs)
    return h, tau, k


def nrhybsur_modes(time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn):
    """{m: H_m} for one point: H_m = sum_l -2Y_lm(theta_jn, pi/2) h_lm, so that h+ - i hx = sum_m H_m exp(-i m phase),
    with the peak at time_array[0] and the rest wrapped around the segment, as bilby expects of a time-domain model.
    The segment cuts the (much longer) hybrid at its start: a window rising over TAPER seconds smooths the cut."""
    h, tau, k = _sur_modes(time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn)
    n_rise = int(TAPER / (tau[1] - tau[0]))
    window = np.ones(len(tau))
    window[:n_rise] = 0.5 * (1 - np.cos(np.pi * np.arange(n_rise) / n_rise))
    H = {}
    for (l, m), hlm in h.items():
        H[m] = H.get(m, 0) + lal.SpinWeightedSphericalHarmonic(theta_jn, np.pi / 2, -2, l, m) * hlm
    return {m: np.roll(window * Hm, -k) for m, Hm in H.items()}


def nrhybsur_source(time_array, mass_1, mass_2, luminosity_distance, chi_1, chi_2, theta_jn, phase, **kwargs):
    """bilby time-domain source model (for the injection and bilby's likelihood)."""
    modes = nrhybsur_modes(time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn)
    h = sum(Hm * np.exp(-1j * m * phase) for m, Hm in modes.items())
    return dict(plus=h.real, cross=-h.imag)


KEYS = ["mass_1", "mass_2", "chi_1", "chi_2", "luminosity_distance", "theta_jn"]


def batched_waveform(pool, device):
    """The batched waveform for BatchedLikelihood: nrhybsur_modes for each point, over the pool's processes."""
    def waveform(parameters, times):
        rows = [(times, *row) for row in zip(*(np.asarray(parameters[k], float) for k in KEYS))]
        out = pool.starmap(nrhybsur_modes, rows, chunksize=max(1, len(rows) // (4 * pool._processes)))
        return {m: torch.as_tensor(np.stack([H[m] for H in out]), device=device) for m in out[0]}
    return waveform


def check_mode_sum():
    """The mode sum (before windowing) against gwsurrogate's waveform at an inclination and reference phase."""
    times = np.arange(8192) / 2048.0
    point = dict(mass_1=45.0, mass_2=15.0, chi_1=0.5, chi_2=-0.3, luminosity_distance=800.0, theta_jn=1.1)
    h, _, _ = _sur_modes(times, **point)
    for phase in (0.0, 1.3, 4.0):
        ours = sum(hlm * lal.SpinWeightedSphericalHarmonic(point["theta_jn"], np.pi / 2, -2, l, m) * np.exp(-1j * m * phase)
                   for (l, m), hlm in h.items())
        ref, _, _ = _sur_modes(times, **point, inclination=point["theta_jn"], phi_ref=phase)
        err = np.abs(ours - ref).max() / np.abs(ref).max()
        print(f"mode sum vs gwsurrogate at phase {phase}: max relative difference {err:.1e}")
        assert err < 1e-10, "mode sum convention differs from gwsurrogate's"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="run the checks and exit")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=8, help="processes evaluating the surrogate")
    parser.add_argument("--sampler", choices=["nessai", "inessai", "pocomc"], default="nessai",
                        help="standard nessai, nessai's importance nested sampler, or pocoMC")
    parser.add_argument("--nlive", type=int, default=None, help="default 1000 (nessai), 5000 (inessai)")
    parser.add_argument("--n-effective", type=int, default=512, help="pocoMC particles (n_active is half)")
    parser.add_argument("--outdir", default="outdir_nrhybsur")
    parser.add_argument("--label", default="nrhybsur_injection")
    parser.add_argument("--seed", type=int, default=150914)
    parser.add_argument("--threads", type=int, default=4, help="pytorch threads for the sampler's flows")
    args = parser.parse_args()

    pool = mp.get_context("fork").Pool(args.workers)  # before CUDA starts
    waveform = batched_waveform(pool, args.device)
    if args.check:
        check_mode_sum()
        from bilby_batched.selfcheck import run
        run(nrhybsur_source, waveform, device=args.device)
        pool.terminate()
        raise SystemExit(0)

    bilby.core.utils.random.seed(args.seed)
    duration, sampling_frequency, minimum_frequency = 4.0, 2048.0, 20.0
    injection = dict(chirp_mass=28.0, mass_ratio=0.25, chi_1=0.5, chi_2=-0.2, luminosity_distance=800.0,
                     theta_jn=1.1, phase=1.3, ra=1.2, dec=-0.4, psi=0.6, geocent_time=1126259642.4)
    start_time = injection["geocent_time"] + 2 - duration

    waveform_generator = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=sampling_frequency, start_time=start_time,
        time_domain_source_model=nrhybsur_source,
        parameter_conversion=convert_to_lal_binary_black_hole_parameters,
    )
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1", "V1"])
    ifos.set_strain_data_from_power_spectral_densities(
        sampling_frequency=sampling_frequency, duration=duration, start_time=start_time)
    ifos.inject_signal(waveform_generator=waveform_generator, parameters=injection, raise_error=False)
    for ifo in ifos:
        ifo.minimum_frequency = minimum_frequency

    # Within NRHybSur3dq8's range: q = m1/m2 <= 8, aligned spins |chi| <= 0.8
    priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
    priors["chirp_mass"] = bilby.gw.prior.UniformInComponentsChirpMass(22, 35)
    priors["mass_ratio"] = bilby.gw.prior.UniformInComponentsMassRatio(0.125, 1)
    for key in ["chi_1", "chi_2"]:
        priors[key] = bilby.core.prior.Uniform(-0.8, 0.8, name=key)
    priors["luminosity_distance"] = bilby.gw.prior.UniformSourceFrame(100, 3000, name="luminosity_distance")
    priors["geocent_time"] = bilby.core.prior.Uniform(
        injection["geocent_time"] - 0.1, injection["geocent_time"] + 0.1, name="geocent_time")

    # bilby's likelihood sets up the time and distance marginalisation; the batched one adds the orbital phase
    likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
        ifos, waveform_generator, priors=priors, time_marginalization=True, distance_marginalization=True,
        jitter_time=False)
    batched = BatchedLikelihood(likelihood, waveform, device=args.device, time_upsampling="auto",
                                orbital_phase_marginalization=True)

    kwargs = dict(outdir=args.outdir, label=args.label, injection_parameters=injection, use_ratio=True,
                  pytorch_threads=args.threads)
    if args.sampler == "pocomc":
        sampler = BatchedPocoMC(batched, likelihood, priors, random_state=args.seed, n_effective=args.n_effective,
                                n_active=args.n_effective // 2, n_total=5000, **kwargs)
    else:
        kwargs["seed"] = args.seed
        if args.sampler == "inessai":
            kwargs["importance_nested_sampler"] = True
            if args.nlive:
                kwargs["nlive"] = args.nlive
        else:
            kwargs.update(nlive=args.nlive or 1000, flow_class="gwflowproposal")
        sampler = BatchedNessai(batched, likelihood, priors, **kwargs)
    result = bilby.run_sampler(
        likelihood, priors, sampler=sampler, outdir=args.outdir, label=args.label,
        injection_parameters=injection, conversion_function=batched.generate_all_bbh_parameters,
    )
    pool.terminate()
    result.plot_corner(parameters=["chirp_mass", "mass_ratio", "chi_1", "chi_2", "luminosity_distance",
                                   "theta_jn", "ra", "dec", "geocent_time"])
    print(f"log Bayes factor {result.log_bayes_factor:.2f}, {len(result.posterior)} posterior samples")
    for key in ["chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance"]:
        lo, med, hi = np.percentile(result.posterior[key], [5, 50, 95])
        print(f"{key:20s} {med:9.3f}  [{lo:9.3f}, {hi:9.3f}]   injected {result.injection_parameters[key]:9.3f}")
