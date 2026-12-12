"""
Injection and recovery with IMRPhenomXHM (bilby's lal_binary_black_hole), using nessai or pocoMC with the
likelihood evaluated in batches and the orbital phase marginalised exactly over all its modes (bilby's own phase
marginalisation is exact only for the (2,2) mode).

    pip install "bilby-batched[nessai]"      # or [pocomc]
    python examples/phenomxhm_injection.py --workers 8 --device cuda --outdir outdir_phenomxhm

bilby_batched.waveforms.lal_modes gives the batched waveform: IMRPhenomXHM's modes from LAL, one point at a
time (~5-10 ms each) over --workers processes, combined so that they reproduce bilby's lal_binary_black_hole with
the same waveform_arguments. bilby's generator (lal_binary_black_hole) makes the injection and does everything
but the sampling. For a precessing approximant (e.g. IMRPhenomXPHM), use
bilby_batched.waveforms.pointwise(lal_binary_black_hole, waveform_arguments) with
orbital_phase_marginalization=False instead, and precessing priors.
"""
import argparse
import multiprocessing as mp

import bilby
import numpy as np
from bilby.gw.conversion import convert_to_lal_binary_black_hole_parameters

from bilby_batched import BatchedLikelihood, BatchedNessai, BatchedPocoMC
from bilby_batched.waveforms import lal_modes

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cpu")
parser.add_argument("--workers", type=int, default=8, help="processes evaluating the waveform modes")
parser.add_argument("--sampler", choices=["nessai", "inessai", "pocomc"], default="nessai",
                    help="standard nessai, nessai's importance nested sampler, or pocoMC")
parser.add_argument("--nlive", type=int, default=None, help="default 1000 (nessai), 5000 (inessai)")
parser.add_argument("--n-effective", type=int, default=512, help="pocoMC particles (n_active is half)")
parser.add_argument("--outdir", default="outdir_phenomxhm")
parser.add_argument("--label", default="phenomxhm_injection")
parser.add_argument("--seed", type=int, default=150914)
parser.add_argument("--threads", type=int, default=4, help="pytorch threads for the sampler's flows")
args = parser.parse_args()
pool = mp.get_context("fork").Pool(args.workers)  # before CUDA starts

bilby.core.utils.random.seed(args.seed)
duration, sampling_frequency, minimum_frequency = 4.0, 2048.0, 20.0
injection = dict(chirp_mass=28.0, mass_ratio=0.25, chi_1=0.5, chi_2=-0.2, luminosity_distance=800.0,
                 theta_jn=1.1, phase=1.3, ra=1.2, dec=-0.4, psi=0.6, geocent_time=1126259642.4)
start_time = injection["geocent_time"] + 2 - duration

waveform_arguments = dict(waveform_approximant="IMRPhenomXHM", reference_frequency=20.0,
                          minimum_frequency=minimum_frequency)
waveform_generator = bilby.gw.WaveformGenerator(
    duration=duration, sampling_frequency=sampling_frequency, start_time=start_time,
    frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
    parameter_conversion=convert_to_lal_binary_black_hole_parameters, waveform_arguments=waveform_arguments,
)
ifos = bilby.gw.detector.InterferometerList(["H1", "L1", "V1"])
ifos.set_strain_data_from_power_spectral_densities(
    sampling_frequency=sampling_frequency, duration=duration, start_time=start_time)
ifos.inject_signal(waveform_generator=waveform_generator, parameters=injection, raise_error=False)
for ifo in ifos:
    ifo.minimum_frequency = minimum_frequency

priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
priors["chirp_mass"] = bilby.gw.prior.UniformInComponentsChirpMass(22, 35)
priors["mass_ratio"] = bilby.gw.prior.UniformInComponentsMassRatio(0.1, 1)
priors["luminosity_distance"] = bilby.gw.prior.UniformSourceFrame(100, 3000, name="luminosity_distance")
priors["geocent_time"] = bilby.core.prior.Uniform(
    injection["geocent_time"] - 0.1, injection["geocent_time"] + 0.1, name="geocent_time")

# bilby's likelihood sets up the time and distance marginalisation; the batched one adds the orbital phase
likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
    ifos, waveform_generator, priors=priors, time_marginalization=True, distance_marginalization=True,
    jitter_time=False)
batched = BatchedLikelihood(likelihood, lal_modes(waveform_arguments, device=args.device, pool=pool),
                            device=args.device, time_upsampling="auto", orbital_phase_marginalization=True)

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
