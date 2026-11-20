"""Batched pocoMC (GPU) PE of an SXS injection, as set up by scripts/bilby_run_injection.py.

Runs that script's main() unchanged (same PSDs, injection, priors and, for the same --seed,
noise) and intercepts its bilby.run_sampler call: the likelihood is rebuilt with time and
distance marginalisation, bilby_torch marginalises the orbital phase on the GPU, and pocoMC
samples. Before sampling, the batched likelihood is checked against the script's own bilby
likelihood at points near the injection and from the prior.

  python run.py --sxs-id SXS:BBH:1437 --inj-distance 1000 --seed 1437 --approx DANSur [--modes "[(2,2)]"]
  python run.py ... --approx NRHybSur3dq8_gwsurrogate --workers 32
"""
import argparse
import ast
import json
import multiprocessing as mp
import os
import sys

# Before numpy/gwsurrogate load OpenMP: otherwise each NRHybSur worker starts one thread per core
# (32 workers x 32 threads, ~100x slower). torch gets its 4 threads back below.
os.environ['OMP_NUM_THREADS'] = '1'  # condor sets it to request_cpus, so not setdefault
import numpy as np

REPO = '/lustre/ific.uv.es/ml/uv098/osvaldogramaxo/DANSur_HM_release'
sys.path.insert(0, f'{REPO}/scripts')
import gwsurrogate  # noqa: E402  (before torch)
import bilby_run_injection as bri  # noqa: E402
import bilby  # noqa: E402
import torch  # noqa: E402
from bilby_torch import BatchedLikelihood, BatchedNessai, BatchedPocoMC  # noqa: E402
from dansur.batched_waveform import dansur_modes  # noqa: E402
from dansur.surrogate.sur_utils import DANSur  # noqa: E402
from gwtools import Msuninsec  # noqa: E402

torch.set_num_threads(4)  # pocoMC ignores pytorch_threads (only nessai reads it)

parser = argparse.ArgumentParser()
parser.add_argument('--approx', default='DANSur')
parser.add_argument('--modes', default=None)
parser.add_argument('--seed', type=int, default=None)
parser.add_argument('--device', default='cuda')
parser.add_argument('--n-effective', type=int, default=512)
parser.add_argument('--sampler', default='pocomc', choices=['pocomc', 'nessai'],
                    help='also read by the script (last --sampler wins); nessai uses its settings')
parser.add_argument('--check-only', action='store_true', help='stop after the check against bilby')
parser.add_argument('--sxs-h5', default='/lustre/ific.uv.es/ml/uv098/osvaldogramaxo/22_approx/sxs_waveforms.h5',
                    help='SXS waveforms (the repository data file no longer has SXS:BBH:1437)')
parser.add_argument('--evaluate', nargs='*', default=[], help='bilby result files: print the marginalised log L of their posteriors, then stop')
parser.add_argument('--workers', type=int, default=1, help='CPU processes for NRHybSur3dq8')
parser.add_argument('--f-min', type=float, default=None,
                    help="analysis minimum frequency [Hz] (bilby default 20); keep it above DANSur_HM's start frequency")
parser.add_argument('--hybridize', action='store_true',
                    help="DANSur: continue templates before the network's ~4000 M with the IMRPhenomT(HM) inspiral, "
                         "in both the batched and the script's bilby likelihood")
args, _ = parser.parse_known_args()
MODES = [(2, 2), (3, 3), (2, 1), (4, 4), (3, 2), (5, 5), (4, 3)]  # as the script's gwsurrogate path

_sur = None


def _nrhybsur_point(row):
    """H_m of the script's gwsur_gen_func for one point (row = q>=1, chi1, chi2, M, d, theta_jn)."""
    q, chi1, chi2, M, dist, theta, times = row
    dt = times[1] - times[0]
    t_merger = times[0] + len(times) * dt - _sur._sur_dimless.domain[-1] * Msuninsec * M
    _, h, _ = _sur(q, [0, 0, chi1], [0, 0, chi2], M=M, dist_mpc=dist, times=times - t_merger, units='mks',
                   f_low=0, mode_list=MODES)
    peak = np.argmax(np.abs(h[(2, 2)]))
    H = {}
    for (l, m), hlm in h.items():
        hlm = bri._numba_taper_start(hlm.real.copy()) + 1j * bri._numba_taper_start(hlm.imag.copy())
        H[m] = H.get(m, 0) + bri._sYlm(-2, l, m, theta, np.pi / 2) * np.roll(hlm, -peak)
    return H


def nrhybsur_modes(pool, device):
    def waveform(p, times):
        rows = [(m1 / m2, c1, c2, m1 + m2, d, th, times) for m1, m2, c1, c2, d, th in zip(
            p['mass_1'], p['mass_2'], p['chi_1'], p['chi_2'], p['luminosity_distance'], p['theta_jn'])]
        out = pool.map(_nrhybsur_point, rows, chunksize=max(1, len(rows) // (4 * pool._processes)))
        return {m: torch.as_tensor(np.stack([H[m] for H in out]), device=device) for m in out[0]}
    return waveform


def check(batched, likelihood, priors, injection, n=16):
    """Batched vs the script's bilby likelihood (time-marginalised, phase and distance sampled)."""
    rng = np.random.default_rng(0)
    fixed = {k: v for k, v in priors.items() if isinstance(v, (float, int))}
    near = {k: np.full(n, float(injection[k])) for k in injection}
    for k, s in dict(chirp_mass=0.003, mass_ratio=0.03, chi_1=0.02, chi_2=0.05, luminosity_distance=0.1,
                     theta_jn=0.05, ra=0.01, dec=0.01, psi=0.05).items():
        near[k] *= 1 + s * rng.standard_normal(n)
    near['mass_ratio'] = np.minimum(near['mass_ratio'], 1)
    near['chi_1'] = np.clip(near['chi_1'], -0.8, 0.8)
    near['phase'] = rng.uniform(0, 2 * np.pi, n)
    prior = priors.sample_subset_constrained([k for k in priors if k not in fixed and k in near], n)
    worst = 0.0
    for name, pts in [('near the injection', near), ('from the prior', prior)]:
        pts = {**{k: np.asarray(v, float) for k, v in pts.items()}, **{k: np.full(n, v) for k, v in fixed.items()}}
        ours = batched.log_likelihood_ratio(pts)
        ref = np.array([likelihood.log_likelihood_ratio({k: v[i] for k, v in pts.items()}) for i in range(n)])
        diff = np.abs(ours - ref).max()
        worst = max(worst, diff)
        print(f'check {name:20s}: max |batched - bilby| {diff:.2e}, log L {ref.min():8.2f} .. {ref.max():8.2f}', flush=True)
    if worst > 0.5:
        raise SystemExit(f'batched likelihood disagrees with bilby by {worst:.2f}')


def batched_run_sampler(likelihood, priors=None, outdir='.', label='label', **_):
    global _sur
    injection = json.load(open(os.path.join(outdir, 'injection_parameters.json')))
    if args.f_min is not None:  # before any likelihood reads the frequency masks
        for ifo in likelihood.interferometers:
            ifo.minimum_frequency = args.f_min
    print('minimum frequency', [ifo.minimum_frequency for ifo in likelihood.interferometers], flush=True)
    if args.approx == 'NRHybSur3dq8_gwsurrogate':
        _sur = gwsurrogate.LoadSurrogate('NRHybSur3dq8')
        pool = mp.get_context('fork').Pool(args.workers)  # before CUDA starts
        waveform = nrhybsur_modes(pool, args.device)
    else:
        modes = ast.literal_eval(args.modes) if args.modes else MODES
        waveform = dansur_modes(DANSur(modes_list=modes, device=args.device, hybridize=args.hybridize))
    check(BatchedLikelihood(likelihood, waveform, device=args.device), likelihood, priors, injection)
    if args.check_only:
        raise SystemExit(0)

    # time + distance marginalised (bilby), orbital phase marginalised (bilby_torch)
    priors = bilby.gw.prior.BBHPriorDict(dictionary=dict(priors))
    gps = injection['geocent_time']
    priors['geocent_time'] = bilby.core.prior.Uniform(gps - 0.1, gps + 0.1, name='geocent_time')
    likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
        likelihood.interferometers, likelihood.waveform_generator, priors=priors,
        time_marginalization=True, distance_marginalization=True, jitter_time=False)
    batched = BatchedLikelihood(likelihood, waveform, device=args.device, time_upsampling='auto',
                                orbital_phase_marginalization=True)
    if args.evaluate:
        fixed = {k: v for k, v in priors.items() if isinstance(v, (float, int))}
        for i, path in enumerate(args.evaluate):
            post = bilby.core.result.read_in_result(path).posterior  # every sample
            pts = {**{k: np.asarray(post[k], float) for k in priors
                      if k not in fixed and not isinstance(priors[k], bilby.core.prior.Constraint)},
                   **{k: np.full(len(post), v) for k, v in fixed.items()}}
            log_l = batched.log_likelihood_ratio(pts)
            print(f'marginalised log L at {path}: max {log_l.max():.2f}, median {np.median(log_l):.2f}', flush=True)
            np.savez(os.path.join(outdir, f'evaluate_{i}.npz'), path=path, approx=args.approx, log_l=log_l,
                     **{k: np.asarray(post[k], float) for k in ['chirp_mass', 'mass_ratio', 'chi_1', 'chi_2',
                                                               'chi_eff', 'luminosity_distance', 'theta_jn',
                                                               'log_likelihood', 'log_prior']})
        raise SystemExit(0)
    label = f'{label}_{args.sampler}'
    common = dict(outdir=outdir, label=label, use_ratio=True, injection_parameters=injection)
    if args.sampler == 'nessai':  # the script's nessai settings (pe_1437_fixed)
        sampler = BatchedNessai(batched, likelihood, priors, **common, seed=args.seed, flow_class='gwflowproposal',
                                nlive=1000, min_samples=1000, stopping=0.1, pytorch_threads=4)
    else:
        sampler = BatchedPocoMC(batched, likelihood, priors, **common, random_state=args.seed,
                                n_effective=args.n_effective, n_active=args.n_effective // 2, n_total=5000)
    result = _run_sampler(likelihood, priors, sampler=sampler, outdir=outdir, label=label,
                               injection_parameters=injection,
                               conversion_function=batched.generate_all_bbh_parameters)
    result.plot_corner(parameters=['chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'luminosity_distance',
                                   'theta_jn', 'psi', 'ra', 'dec'])
    print(f'{label}: ln BF {result.log_bayes_factor:.2f} +- {result.log_evidence_err:.2f}, '
          f'{result.num_likelihood_evaluations} evaluations, {len(result.posterior)} samples, '
          f'sampling {result.sampling_time:.0f} s', flush=True)
    for k in ['chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'chi_eff', 'luminosity_distance', 'theta_jn']:
        lo, med, hi = np.percentile(result.posterior[k], [5, 50, 95])
        print(f'  {k:20s} {med:9.3f}  [{lo:9.3f}, {hi:9.3f}]   injected {result.injection_parameters.get(k, np.nan):9.3f}')
    raise SystemExit(0)  # skip the script's nessai-era plots


_run_sampler = bilby.run_sampler
if __name__ == '__main__':  # importable by bench_waveforms.py
    bilby.run_sampler = batched_run_sampler
    _SXSInjection = bri.SXSInjection
    bri.SXSInjection = lambda sxs_id: _SXSInjection(sxs_id, args.sxs_h5)
    if args.hybridize:  # the script's own DANSur, the reference in check()
        bri.DANSur = lambda *a, **k: DANSur(*a, hybridize=True, **k)
    bri.main()
