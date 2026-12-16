"""Batched pocoMC (GPU) PE of an SXS injection, as set up by scripts/bilby_run_injection.py.

Runs that script's main() unchanged (same PSDs, injection, priors and, for the same --seed,
noise) and intercepts its bilby.run_sampler call: the likelihood is rebuilt with time and
distance marginalisation, bilby_batched marginalises the orbital phase on the GPU, and pocoMC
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
if '--arm' in sys.argv and sys.argv[sys.argv.index('--arm') + 1] in ('cpu', 'cpu_sampled'):
    # nessai forks its pool after the set-up has run DANSur (numba's parallel taper, torch); with GNU OpenMP thread
    # pools already started in the parent the forked workers abort, so keep numba off OpenMP (as pe_1437_fixed did)
    os.environ['NUMBA_THREADING_LAYER'] = 'workqueue'
import numpy as np

REPO = '/lustre/ific.uv.es/ml/uv098/osvaldogramaxo/DANSur_HM_release'
sys.path.insert(0, f'{REPO}/scripts')
import gwsurrogate  # noqa: E402  (before torch)
import bilby_run_injection as bri  # noqa: E402
import bilby  # noqa: E402
import torch  # noqa: E402
from bilby_batched import BatchedLikelihood, BatchedNessai, BatchedPocoMC  # noqa: E402
from dansur.batched_waveform import dansur_modes  # noqa: E402
from dansur.surrogate.sur_utils import DANSur  # noqa: E402
from gwtools import Msuninsec  # noqa: E402

torch.set_num_threads(4)  # pocoMC sets its own thread count from pytorch_threads (passed below; its default is 1)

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
parser.add_argument('--arm', default='thesis', choices=['thesis', 'matched', 'cpu', 'cpu_sampled', 'is'],
                    help="thesis: batched, orbital phase marginalised, time_upsampling='auto', jitter_time=False (default). "
                         "matched: batched with exactly bilby's likelihood (time + distance marginalised, time jitter, phase "
                         "sampled, time_upsampling=1). cpu: standard bilby + nessai on CPU with that same likelihood "
                         "(n_pool --workers), phase sampled [cpu_sampled]; cpu: the thesis's marginalisations (time, distance, exact "
                         "orbital phase) on CPU with standard bilby + nessai and cpu_hm_likelihood.HMOrbitalPhaseLikelihood "
                         "(with --check-only: validate it against bilby and the thesis likelihood instead of sampling)")
parser.add_argument('--sampler-seed', type=int, default=None, help="the sampler's seed (default --seed)")
parser.add_argument('--nlive', type=int, default=None, help='nessai live points (default 1000)')
parser.add_argument('--is-posterior', default=None, help="arm 'is': a bilby result whose posterior shapes the proposal")
parser.add_argument('--is-n', type=int, default=1_000_000, help="arm 'is': number of proposal draws")
parser.add_argument('--is-inflate', type=float, default=1.5, help="arm 'is': factor on the mixture components' widths")
parser.add_argument('--is-resample', type=int, default=0,
                    help="arm 'is': also draw this many reference posterior samples by importance resampling and reconstruct "
                         "the marginalised phase, time and distance for them (batched.reconstruct_marginalised)")
parser.add_argument('--inessai', action='store_true',
                    help="with --sampler nessai: nessai's importance nested sampler (i-nessai) with its own defaults "
                         "(--nlive if given), instead of the standard sampler's settings")
parser.add_argument('--volume-fraction', type=float, default=None,
                    help="nessai's latent-volume fraction of the flow proposal (constant_volume_mode; nessai's default 0.95)")
args, _ = parser.parse_known_args()
if args.arm in ('cpu', 'cpu_sampled'):
    # nessai forks its pool after the set-up has run DANSur's network; with GNU OpenMP thread teams already
    # started in the parent, the forked workers abort ("fork() called from a process already using GNU OpenMP")
    torch.set_num_threads(1)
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
    seed = args.seed if args.sampler_seed is None else args.sampler_seed
    if args.arm == 'cpu_sampled':
        return _cpu_run_sampler(likelihood, priors, outdir, label, injection, seed)
    if args.arm == 'cpu':
        return _cpu_hm_run_sampler(likelihood, priors, outdir, label, injection, seed)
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

    # time + distance marginalised (bilby); orbital phase marginalised (bilby_batched) in the thesis arm
    priors, likelihood = _td_likelihood(likelihood, priors, injection, jitter_time=args.arm == 'matched')
    if args.arm == 'matched':  # exactly bilby's likelihood: phase sampled, bilby's time grid with jitter
        batched = BatchedLikelihood(likelihood, waveform, device=args.device, time_upsampling=1,
                                    orbital_phase_marginalization=False)
    else:
        batched = BatchedLikelihood(likelihood, waveform, device=args.device, time_upsampling='auto',
                                    orbital_phase_marginalization=True)
    if args.arm == 'is':
        _is_evidence(batched, priors, outdir)
        raise SystemExit(0)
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
        if args.inessai:  # i-nessai's own defaults: the standard sampler's settings do not apply to it
            extra = {} if args.nlive is None else dict(nlive=args.nlive)
            sampler = BatchedNessai(batched, likelihood, priors, **common, seed=seed, importance_nested_sampler=True,
                                    pytorch_threads=4, **extra)
        else:
            sampler = BatchedNessai(batched, likelihood, priors, **common, seed=seed, **NESSAI, pytorch_threads=4)
    else:
        sampler = BatchedPocoMC(batched, likelihood, priors, **common, random_state=seed, pytorch_threads=4,
                                n_effective=args.n_effective, n_active=args.n_effective // 2, n_total=5000)
    result = _run_sampler(likelihood, priors, sampler=sampler, outdir=outdir, label=label,
                               injection_parameters=injection,
                               conversion_function=batched.generate_all_bbh_parameters)
    _report(result, label)


NESSAI = dict(flow_class='gwflowproposal', nlive=1000, min_samples=1000, stopping=0.1)  # the script's (pe_1437_fixed)
if args.nlive is not None:
    NESSAI.update(nlive=args.nlive)
if args.volume_fraction is not None:
    NESSAI.update(volume_fraction=args.volume_fraction)
if os.environ.get('PILOT_SMOKE'):  # a short run, to test the set-up only
    NESSAI.update(nlive=100, min_samples=100, stopping=50.0)


def _td_likelihood(likelihood, priors, injection, jitter_time):
    """bilby's GravitationalWaveTransient with time and distance marginalised, geocent_time prior +-0.1 s."""
    priors = bilby.gw.prior.BBHPriorDict(dictionary=dict(priors))
    gps = injection['geocent_time']
    priors['geocent_time'] = bilby.core.prior.Uniform(gps - 0.1, gps + 0.1, name='geocent_time')
    likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
        likelihood.interferometers, likelihood.waveform_generator, priors=priors,
        time_marginalization=True, distance_marginalization=True, jitter_time=jitter_time)
    return priors, likelihood


def _cpu_run_sampler(likelihood, priors, outdir, label, injection, seed):
    """The CPU reference: standard bilby + nessai (n_pool = --workers) with the matched arm's likelihood."""
    torch.set_num_threads(1)  # one thread per pool worker
    priors, likelihood = _td_likelihood(likelihood, priors, injection, jitter_time=True)
    label = f'{label}_{args.sampler}'
    injection = dict(injection, time_jitter=0.0)  # bilby converts the injection with the (jittered) likelihood too
    result = _run_sampler(likelihood, priors, sampler='nessai', outdir=outdir, label=label, injection_parameters=injection,
                          use_ratio=True, seed=seed, npool=args.workers, pytorch_threads=1, **NESSAI,
                          conversion_function=bilby.gw.conversion.generate_all_bbh_parameters)
    _report(result, label)


def _cpu_hm_run_sampler(likelihood, priors, outdir, label, injection, seed):
    """The CPU reference with the thesis's marginalisations: standard bilby + nessai (npool --workers) with
    HMOrbitalPhaseLikelihood (time, distance and exact orbital phase marginalised); bilby's own reconstruction of
    time and distance, after the likelihood draws the phase."""
    import copy
    from cpu_hm_likelihood import HMOrbitalPhaseLikelihood, dansur_mode_groups
    torch.set_num_threads(1)
    modes = ast.literal_eval(args.modes) if args.modes else MODES
    mode_groups = dansur_mode_groups(DANSur(modes_list=modes, device='cpu', hybridize=args.hybridize))
    base = bilby.gw.prior.BBHPriorDict(dictionary=dict(priors))
    gps = injection['geocent_time']
    base['geocent_time'] = bilby.core.prior.Uniform(gps - 0.1, gps + 0.1, name='geocent_time')
    priors = copy.deepcopy(base)
    hm = HMOrbitalPhaseLikelihood(likelihood.interferometers, likelihood.waveform_generator, priors, mode_groups)
    if args.check_only:
        _validate_cpu_hm(hm, likelihood, base, priors, injection, modes)
        raise SystemExit(0)
    label = f'{label}_{args.sampler}'
    result = _run_sampler(hm, priors, sampler='nessai', outdir=outdir, label=label, injection_parameters=injection,
                          use_ratio=True, seed=seed, npool=args.workers, pytorch_threads=1, **NESSAI,
                          conversion_function=bilby.gw.conversion.generate_all_bbh_parameters)
    _report(result, label)


def _validate_cpu_hm(hm, likelihood, base, priors, injection, modes):
    """HMOrbitalPhaseLikelihood against (1) bilby's time + distance marginalised likelihood at fixed phase, on
    bilby's time grid; (2) for (2,2)-only models, bilby's own phase marginalisation, exact for (2,2); (3) the thesis
    likelihood (bilby_batched, CPU, time_upsampling='auto', orbital phase marginalised); (4) itself on finer grids."""
    import copy
    import glob
    rng = np.random.default_rng(0)
    res = sorted(glob.glob('/lustre/ific.uv.es/ml/uv098/osvaldogramaxo/DANSur_HM_runs/thesis_hybrid_gpu/'
                           '*/bilby/outdir_*/*_result.json'))
    sampled = [k for k in base if k not in ('luminosity_distance', 'geocent_time', 'phase')
               and not isinstance(base[k], (float, int, bilby.core.prior.Constraint))]
    post = None
    for path in res:  # posterior points of the matching thesis analysis (same model and modes)
        r = bilby.core.result.read_in_result(path)
        if all(k in r.posterior for k in sampled) and abs(r.injection_parameters['chirp_mass'] - injection['chirp_mass']) < 1e-6 \
                and (('(2, 2)]' in path) == (modes == [(2, 2)])):
            post = r.posterior
            print('posterior points from', path, flush=True)
            break
    fixed = {k: float(priors[k]) for k in ('luminosity_distance', 'geocent_time')}  # bilby fixed them for sampling
    points = [dict({k: float(post[k].iloc[i]) for k in sampled}, **fixed) for i in rng.choice(len(post), 8, replace=False)] \
        if post is not None else []
    draws = base.sample_subset_constrained(sampled, 4)
    points += [dict({k: float(draws[k][i]) for k in sampled}, **fixed) for i in range(4)]
    phases = rng.uniform(0, 2 * np.pi, len(points))

    def make(**kw):
        pr = copy.deepcopy(base)
        return bilby.gw.likelihood.GravitationalWaveTransient(likelihood.interferometers, likelihood.waveform_generator,
                                                              priors=pr, time_marginalization=True, jitter_time=False,
                                                              distance_marginalization=True, **kw)
    td = make()
    hm.time_upsampling = 1
    d1 = [hm.log_likelihood_ratio_at_phase(ph, p)[0] - td.log_likelihood_ratio(dict(p, phase=ph)) for p, ph in zip(points, phases)]
    print(f'(1) vs bilby, time + distance at fixed phase, bilby grid: max |diff| {np.max(np.abs(d1)):.2e}', flush=True)
    if modes == [(2, 2)]:
        tdp = make(phase_marginalization=True)
        d2 = [hm.log_likelihood_ratio(p) - tdp.log_likelihood_ratio(dict(p, phase=0.0)) for p in points]
        print(f'(2) vs bilby phase marginalisation ((2,2) only, exact), bilby grid: max |diff| {np.max(np.abs(d2)):.2e}', flush=True)
    hm.time_upsampling = 'auto'
    own = np.array([hm.log_likelihood_ratio(p) for p in points])
    batched = BatchedLikelihood(td, dansur_modes(DANSur(modes_list=modes, device='cpu', hybridize=args.hybridize)),
                                device='cpu', time_upsampling='auto', orbital_phase_marginalization=True)
    thesis = batched.log_likelihood_ratio({k: np.array([p[k] for p in points]) for k in points[0]})
    print(f'(3) vs the thesis likelihood (bilby_batched, CPU): diff {np.array2string(own - thesis, precision=2)}; '
          f'log L {own.min():.1f} .. {own.max():.1f}', flush=True)
    hm.time_upsampling, hm.phase_points_per_snr = 64, 128
    fine = np.array([hm.log_likelihood_ratio(p) for p in points])
    print(f'(4) vs itself on finer grids (time x64, phase 128 / SNR): max |diff| {np.max(np.abs(own - fine)):.2e}', flush=True)
    hm.time_upsampling, hm.phase_points_per_snr = 'auto', 32
    import time as _time
    t0 = _time.perf_counter()
    for p in points[:4]:
        hm.log_likelihood_ratio(p)
    print(f'cost: {1e3 * (_time.perf_counter() - t0) / 4:.0f} ms per call (CPU, one thread)', flush=True)


def _is_evidence(batched, priors, outdir, n_components=12, prior_share=0.15):
    """Sampler-free ln Bayes factor of the thesis likelihood (time, distance and orbital phase marginalised) by importance
    sampling: draws from q = (1 - prior_share) GMM + prior_share prior, with the GMM fitted to --is-posterior's samples in
    the sampled parameters and its covariances scaled by --is-inflate^2; w = L_ratio prior / q, so
    BF = mean(w) exactly in expectation, for any q that covers the prior support (the prior share guarantees it).
    The constrained prior is normalised by the fraction of unconstrained draws passing the constraints."""
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(args.sampler_seed or 0)
    batched_priors = priors  # as bilby's likelihood fixed them (distance and time marginalised)
    fixed = {k: float(v.peak if isinstance(v, bilby.core.prior.DeltaFunction) else v) for k, v in batched_priors.items()
             if isinstance(v, (float, int, bilby.core.prior.DeltaFunction))}
    keys = [k for k, v in batched_priors.items() if k not in fixed and not isinstance(v, bilby.core.prior.Constraint)
            and k != 'phase']
    print('sampled parameters:', keys, '| fixed:', fixed, flush=True)
    # prior normalisation over the constraints
    n_norm = 2_000_000
    raw = {k: batched_priors[k].sample(n_norm) for k in keys}
    frac = float(np.mean(batched_priors.evaluate_constraints(raw)))
    ln_frac = np.log(frac)

    def ln_prior(x):
        lp = batched_priors.ln_prob(x, axis=0, normalized=False)
        return np.where(np.isfinite(lp), lp - ln_frac, -np.inf)
    post = bilby.core.result.read_in_result(args.is_posterior).posterior
    X = np.column_stack([np.asarray(post[k], float) for k in keys])
    mu, sd = X.mean(0), X.std(0)  # fit on standardised parameters: their scales differ by orders of magnitude
    gmm = GaussianMixture(n_components, covariance_type='full', random_state=0, reg_covar=1e-6).fit((X - mu) / sd)
    means = mu + gmm.means_ * sd
    covs = gmm.covariances_ * np.outer(sd, sd) * args.is_inflate ** 2
    comps = [multivariate_normal(m, c, allow_singular=False) for m, c in zip(means, covs)]
    n = args.is_n
    n_prior = rng.binomial(n, prior_share)
    which = rng.choice(len(comps), size=n - n_prior, p=gmm.weights_)
    gmm_draws = np.vstack([comps[j].rvs(int((which == j).sum()), random_state=rng).reshape(-1, len(keys))
                           for j in range(len(comps)) if (which == j).any()])
    prior_draws = batched_priors.sample_subset_constrained(keys, n_prior)
    draws = np.concatenate([gmm_draws, np.column_stack([np.asarray(prior_draws[k], float) for k in keys])])
    x = {k: draws[:, i] for i, k in enumerate(keys)}
    lp = ln_prior(x)
    ln_gmm = logsumexp(np.stack([np.log(w) + c.logpdf(draws) for w, c in zip(gmm.weights_, comps)]), axis=0)
    ln_q = np.logaddexp(np.log(1 - prior_share) + ln_gmm, np.where(np.isfinite(lp), np.log(prior_share) + lp, -np.inf))
    inside = np.isfinite(lp)
    print(f'{n} draws ({n_prior} from the prior), {inside.sum()} inside the prior support; constraint fraction {frac:.5f}',
          flush=True)
    ln_l = np.full(n, -np.inf)
    pts = {**{k: v[inside] for k, v in x.items()}, **{k: np.full(inside.sum(), v) for k, v in fixed.items()}}
    pts['phase'] = np.zeros(inside.sum())  # marginalised; ignored
    import time as _time
    t0 = _time.perf_counter()
    ln_l[inside] = batched.log_likelihood_ratio(pts)
    dt = _time.perf_counter() - t0
    ln_w = np.where(inside, ln_l + lp - ln_q, -np.inf)
    ln_bf = logsumexp(ln_w) - np.log(n)
    w = np.exp(ln_w - ln_w.max())
    ess = w.sum() ** 2 / (w ** 2).sum()
    err = np.std(w) / np.sqrt(n) / np.mean(w)  # standard error of mean(w), relative = error in ln BF
    boot = [logsumexp(ln_w[rng.integers(0, n, n)]) - np.log(n) for _ in range(200)]
    print(f'IS ln BF {ln_bf:.4f} +- {err:.4f} (bootstrap sd {np.std(boot):.4f}); ESS {ess:.0f} of {n}; '
          f'max weight share {w.max() / w.sum():.2e}; likelihood {inside.sum() / dt:.0f} points/s', flush=True)
    post = {}
    if args.is_resample:  # reference posterior samples, with the marginalised parameters reconstructed
        p = np.exp(ln_w - ln_w.max())
        idx = rng.choice(n, size=args.is_resample, replace=True, p=p / p.sum())
        sel = {**{k: x[k][idx] for k in keys}, **{k: np.full(len(idx), v) for k, v in fixed.items()}}
        sel['phase'] = np.zeros(len(idx))
        rec = batched.reconstruct_marginalised(sel, rng=rng)
        post = {f'post_{k}': np.asarray(v) for k, v in {**sel, **rec}.items()}
        for k in ('luminosity_distance', 'phase', 'chi_1', 'mass_ratio', 'chirp_mass', 'theta_jn', 'psi'):
            lo, med, hi = np.percentile(post[f'post_{k}'], [5, 50, 95])
            print(f'  reference posterior {k:20s} {med:10.4f} [{lo:10.4f}, {hi:10.4f}]', flush=True)
        print(f'  ({len(np.unique(idx))} distinct draws among {len(idx)} resampled)', flush=True)
    np.savez(os.path.join(outdir, f'is_inflate{args.is_inflate}_seed{args.sampler_seed}.npz'), ln_w=ln_w, ln_l=ln_l,
             ln_prior=lp, ln_q=ln_q, keys=keys, draws=draws.astype(np.float32), ln_bf=ln_bf, err=err, ess=ess,
             constraint_fraction=frac, **post)


def _report(result, label):
    try:
        result.plot_corner(parameters=['chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'luminosity_distance',
                                       'theta_jn', 'psi', 'ra', 'dec'])
    except Exception as e:  # noqa: BLE001  (e.g. too few samples): the result file is already saved
        print('corner plot failed:', e, flush=True)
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
