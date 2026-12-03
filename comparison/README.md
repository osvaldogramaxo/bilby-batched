# Sampler comparison

A comparison of sampler-based parameter estimation methods for gravitational waves, all run on the
same data, priors and batched likelihood (bilby_batched) and hardware. It measures accuracy against
reference posteriors, calibration across many injections, evidence and cost. The full plan is
the "GW sampler comparison plan" document (https://claude.ai/artifact/3yUxcbtj1nrS1d46RfhJfB).

- **Stage 1:** 4 hard injections (SXS:BBH:1437, an equal-mass low-spin control, a near face-on case, a
  short high-mass case), 8 samplers × 3 seeds.
- **Stage 2:** 150 injections from the prior, about 4 samplers, and a z test on all 9 sampled parameters.

| Sampler | Status |
|---|---|
| nessai, pocoMC | working (`bilby_batched.BatchedNessai`, `BatchedPocoMC`) |
| i-nessai | `BatchedNessai(..., importance_nested_sampler=True)` |
| dynesty, nautilus, bilby_mcmc | to do: batched adapters |
| flowMC, sharpy | to do: need a JAX waveform and likelihood with gradients |

## Pilot: SXS:BBH:1437 (`pilot_sxs1437/`)

`run.py` reproduces DANSur_HM's `scripts/bilby_run_injection.py` set-up (same PSDs, injection, priors and,
for the same `--seed`, noise) and replaces its `bilby.run_sampler` with a batched pocoMC or nessai run.
It can use DANSur_HM (`--approx DANSur`, `--modes`, `--hybridize`) or NRHybSur3dq8 on CPU workers
(`--approx NRHybSur3dq8_gwsurrogate --workers N`). It also takes `--f-min` and `--n-effective`,
`--check-only`, and `--evaluate` to score existing posteriors under another model.

- `run.sh <run.py args>` builds a fresh environment from the DANSur_HM and bilby_batched trees, then runs
  `run.py` in the current directory. The script deletes its outdir, so use a fresh directory per run.
- `pack.sh N <args>` runs N copies on one GPU. `pack_both.sh <args>` runs one copy, then two, on the
  same GPU, to measure the gain from packing.
- On HTCondor, use `transfer_executable = False` or set `PILOT_DIR` to this folder: the scripts find
  each other relative to it.

Results so far (outputs in `DANSur_HM_runs/sxs_1437_pocomc/`):

- **Agreement:** with the inspiral continuation (`--hybridize`), DANSur_HM matches NRHybSur3dq8 under
  nessai to 0.09 in ln B, and to 0.04 Msun in chirp mass and 0.008 in q and chi_eff at the 90% bounds.
- **Speed:** end to end, DANSur_HM is 3.1x faster than NRHybSur3dq8 with nessai and 2.8x with pocoMC.
- **Packing:** two analyses on one V100 give 1.35x more analyses per GPU-hour.
- **nessai's insertion test:** all three nessai runs show the same small tilt in insertion indices,
  slightly under-sampling the shell near the likelihood threshold. More seeds, or a wider proposal
  (`volume_fraction`), would settle it.
