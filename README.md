# bilby_batched

Batched gravitational-wave likelihoods for [bilby](https://git.ligo.org/lscsoft/bilby),
evaluated in [PyTorch](https://pytorch.org) on CPU or GPU, and samplers that use them.

`BatchedLikelihood` computes the same log-likelihood ratio as bilby's
`GravitationalWaveTransient`, for thousands of parameter points per call, from a waveform
model that can generate those points as a batch. It follows bilby's time and distance
marginalisation, and can also marginalise over the orbital phase exactly for models with
higher modes (bilby's own phase marginalisation is exact only for the (2,2) mode).
`BatchedNessai` and `BatchedPocoMC` run [nessai](https://github.com/mj-will/nessai) and
[pocoMC](https://github.com/minaskar/pocomc) with it through `bilby.run_sampler`, and the
likelihood's `generate_all_bbh_parameters` does bilby's post-processing in batches too.

## Install

```bash
pip install "bilby-batched[nessai]"   # or [pocomc], or no extra for the likelihood only
```

To install the latest version from GitHub instead:

```bash
pip install "bilby-batched[nessai] @ git+https://github.com/osvaldogramaxo/bilby-batched"
```

## The waveform

The likelihood needs a batched version of the waveform generator's
`time_domain_source_model`: a function `waveform(parameters, times) -> {m: H_m}`.

- `parameters` is a dict of numpy arrays of length n: the sampled parameters after the
  generator's `parameter_conversion`.
- `times` is the generator's `time_array`.
- Each `H_m` is a complex torch tensor of shape (n, len(times)) on the likelihood's
  device, such that

  &nbsp;&nbsp;&nbsp;&nbsp;h₊ − i h× = Σ_m H_m exp(−i m φ),&nbsp;&nbsp;&nbsp;φ = `parameters['phase']`,

  with the merger at `times[0]`, as bilby expects of a time-domain model.

For an aligned-spin model with higher modes, H_m = Σ_l ₋₂Y_lm(θ_jn, π/2) h_lm. A model whose
dependence on the phase is not of this form can return `{0: h₊ − i h×}` at the given phase
and use the likelihood without orbital-phase marginalisation.

With a frequency-domain generator (`frequency_domain_source_model`), the waveform is
`waveform(parameters, frequencies) -> {m: (P_m, C_m)}` instead, on the generator's
`frequency_array`, such that h̃₊ = Σ_m P_m exp(−i m φ) and h̃× = Σ_m C_m exp(−i m φ), in bilby's
normalisation (`{0: (h̃₊, h̃×)}` at the given phase otherwise).

### LAL waveforms

`bilby_batched.waveforms` builds these for bilby's `lal_binary_black_hole`, from the generator's
`waveform_arguments`, evaluating LAL one point at a time (optionally over a `multiprocessing` pool):

- `lal_modes(waveform_arguments, pool=...)`: the modes of an aligned-spin approximant with higher
  modes that LAL can return mode by mode (e.g. IMRPhenomXHM), so the orbital phase can be
  marginalised exactly. They reproduce bilby's polarisations for the same `waveform_arguments`.
- `pointwise(lal_binary_black_hole, waveform_arguments, pool=...)`: any approximant, precessing ones
  included, at the sampled phase (without orbital-phase marginalisation). `pointwise` works for any
  bilby source model.

`lal_modes` takes ~5–10 ms per point for IMRPhenomXHM (4 s at 2048 Hz), so a pool of 8–16 processes
keeps pace with the batched likelihood on a GPU.

`bilby_batched.selfcheck` has a toy example (`toy_source` and its batched `toy_waveform`).
[DANSur_HM](https://github.com/osvaldogramaxo/DANSur_HM) is a real one: pass
`dansur.batched_waveform.dansur_modes(DANSur(device=..., hybridize=True))`, where `hybridize`
continues the templates before the network's ~4000 M window with an IMRPhenomT(HM) inspiral.
See `examples/dansur_injection.py`. `examples/nrhybsur_injection.py` does the same for NRHybSur3dq8 through
gwsurrogate, which evaluates one waveform at a time on the CPU: its batched waveform spreads each batch over
a pool of processes. `examples/phenomxhm_injection.py` uses IMRPhenomXHM through `lal_modes`.

## Usage

```python
import bilby
from bilby_batched import BatchedLikelihood, BatchedNessai

likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
    interferometers, waveform_generator, priors=priors,
    time_marginalization=True, distance_marginalization=True, jitter_time=False)
batched = BatchedLikelihood(likelihood, waveform, device="cuda",
                            orbital_phase_marginalization=True, time_upsampling="auto")
log_l = batched.log_likelihood_ratio(priors.sample(4096))   # array of shape (4096,)

sampler = BatchedNessai(batched, likelihood, priors, outdir=outdir, label=label, nlive=1000,
                        use_ratio=True, flow_class="gwflowproposal")
result = bilby.run_sampler(likelihood, priors, sampler=sampler, outdir=outdir, label=label,
                           conversion_function=batched.generate_all_bbh_parameters)
```

`BatchedPocoMC(batched, likelihood, priors, n_effective=512, n_active=256, ...)` is used the
same way; its keyword arguments go to `pocomc.Sampler` and its `run()`.
`BatchedNessai(..., importance_nested_sampler=True)` runs nessai's importance nested sampler.

- **bilby's likelihood** sets up the marginalisations (and fixes the marginalised parameters
  in `priors`); bilby still uses it for everything except the sampling.
- **Orbital phase:** with `orbital_phase_marginalization=True`, the strain is built once per
  point and the phase integrated on a grid of ~16 × SNR points. The samplers fix `phase`
  in the priors, and `generate_all_bbh_parameters` draws it afterwards.
- **Time:** bilby sums over arrival times every 2 / sampling_frequency (~1 ms at 2048 Hz),
  much coarser than the time resolution of a loud signal, so the result varies by tens in
  log L with bilby's `time_jitter`. `time_upsampling="auto"` refines that grid by the
  matched-filter SNR (per batch), so the sum converges and `jitter_time=False` can be used;
  the default (1) reproduces bilby.
- **Post-processing:** `generate_all_bbh_parameters` is a bilby `conversion_function` that
  draws the marginalised parameters from their conditional posteriors (the arrival time on a
  grid 64 times finer than bilby's) and computes the per-detector log likelihoods and
  matched-filter and optimal SNRs, all in batches; bilby's own version evaluates the
  waveform point by point.
- `chunk_size` (default 512) sets how many points are evaluated together; lower it if GPU
  memory runs out.

Not supported: calibration models, bilby's `phase_marginalization`, and reference frames or time
references other than the sky frame and geocentre.

## Checks

```bash
python -m bilby_batched.selfcheck [cpu|cuda]
```

compares the batched likelihood with bilby's for each combination of time and distance
marginalisation, the reconstructed SNRs, per-detector log likelihoods and time and distance
draws with bilby's, and the orbital phase marginalisation with brute-force integration over
the phase. It runs a toy time-domain waveform (everything agrees to ~1e-12 in log L), then
IMRPhenomXHM through `lal_modes` against bilby's own `lal_binary_black_hole`, and through
`pointwise`. `selfcheck.run(source_model, waveform)`
runs the same checks for any aligned-spin BBH model. `examples/dansur_check.py [cpu|cuda] [--hybridize]` runs them for DANSur_HM.

## Examples and the sampler comparison

- `examples/dansur_injection.py`: injection and recovery with DANSur_HM, with nessai, i-nessai or pocoMC.
- `examples/dansur_check.py`: the checks above for DANSur_HM.
- `examples/nrhybsur_injection.py`: injection and recovery with NRHybSur3dq8 (gwsurrogate); `--check` runs the
  checks above for it, after comparing its mode sum with gwsurrogate's own waveform.
- `examples/phenomxhm_injection.py`: injection and recovery with IMRPhenomXHM (LAL, `lal_modes`).
- `comparison/`: a comparison of samplers on the batched likelihood (plan, pilot runs and results).

The DANSur and NRHybSur3dq8 examples need DANSur_HM or gwsurrogate installed; bilby_batched itself
depends on neither.

## Performance

With DANSur_HM, 3 detectors and 4 s of data at 2048 Hz, a V100 evaluates ~6000 points/s
with time and distance marginalisation and ~2200 points/s with orbital phase too, against
~20/s for bilby one point at a time. On an injection with all three marginalised, pocoMC
(512 particles) needed 65k likelihood evaluations and 5 min of sampling on a V100, nessai
310k evaluations and 10 min; post-processing 4–5k samples takes seconds.

## License

MIT

## Releasing

`.github/workflows/release.yml` builds the package, runs `python -m bilby_batched.selfcheck cpu` on the built
wheel, and publishes to PyPI when a version tag is pushed:

```bash
# bump `version` in pyproject.toml, commit, then
git tag v0.1.0 && git push origin v0.1.0
```

The tag must match the version in `pyproject.toml`, or the release stops before publishing.

One-time set-up (PyPI trusted publishing, no API token): on PyPI, *Your projects → Publishing → Add a pending
publisher*, with project `bilby-batched`, owner `osvaldogramaxo`, repository `bilby-batched`, workflow
`release.yml` and environment `pypi`. On GitHub, create the environment `pypi` under *Settings → Environments*;
adding yourself as a required reviewer there makes every release wait for your approval.
