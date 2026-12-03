"""
bilby samplers that evaluate the likelihood in batches with a bilby_batched.BatchedLikelihood:
BatchedNessai (needs ``nessai``) and BatchedPocoMC (needs ``pocomc``).
"""
import numpy as np
from bilby.core.sampler.base_sampler import Sampler
from bilby.core.sampler.nessai import Nessai


def _fix_marginalised(batched_likelihood, likelihood, priors, kwargs):
    """Prior and kwargs set-up shared by the batched sampler wrappers."""
    if batched_likelihood.orbital_phase_marginalization:
        priors['phase'] = 0.0
    # bilby's likelihood fixes marginalised parameters as floats; run_sampler turns those
    # into DeltaFunctions only after the sampler would have been built, and the sampler
    # ignores floats, so convert them here
    priors.convert_floats_to_delta_functions()
    # as run_sampler would; the check against a cached result in outdir needs it
    kwargs.setdefault('meta_data', dict(likelihood=likelihood.meta_data))


class BatchedNessai(Nessai):
    """
    bilby's nessai sampler, with the likelihood evaluated in batches by a
    BatchedLikelihood (needs the ``nessai`` package). Pass an instance as the
    sampler to bilby.run_sampler, with the same priors object in both calls:

        sampler = BatchedNessai(batched, likelihood, priors, outdir=outdir, label=label, nlive=1000)
        result = bilby.run_sampler(likelihood, priors, sampler=sampler, outdir=outdir, label=label)

    `likelihood` is the GravitationalWaveTransient the BatchedLikelihood was built
    from; bilby uses it for everything except the sampling (setup checks, noise evidence,
    reconstructing marginalised parameters and SNRs in conversions). With orbital phase
    marginalisation, 'phase' is fixed in `priors` (as bilby does for its marginalisations)
    and conversion_function=batched.generate_all_bbh_parameters draws it afterwards.
    See the README for a full example.

    importance_nested_sampler=True runs nessai's importance nested sampler (i-nessai)
    instead; it then takes i-nessai's kwargs rather than the standard sampler's.
    """

    external_sampler_name = 'nessai'  # bilby checks this module is importable

    def __init__(self, batched_likelihood, likelihood, priors, importance_nested_sampler=False, **kwargs):
        self.batched_likelihood = batched_likelihood
        self.importance = importance_nested_sampler
        _fix_marginalised(batched_likelihood, likelihood, priors, kwargs)
        super().__init__(likelihood, priors, **kwargs)

    # bilby's wrapper only knows the standard sampler's kwargs, weights and run kwargs
    @property
    def default_kwargs(self):
        kwargs = super().default_kwargs
        if not self.importance:
            return kwargs
        from nessai.utils.settings import get_all_kwargs
        standard, importance = get_all_kwargs(), get_all_kwargs(importance_nested_sampler=True)
        importance.update({k: v for k, v in kwargs.items() if k in importance or k not in standard})
        for k in ['save', 'signal_handling']:
            importance.pop(k, None)
        importance['importance_nested_sampler'] = True
        return importance

    @property
    def run_kwargs_list(self):
        if not self.importance:
            return super().run_kwargs_list
        from nessai.utils.settings import get_run_kwargs_list
        return [k for k in get_run_kwargs_list(importance_nested_sampler=True) if k != 'save']

    def get_posterior_weights(self):
        if not self.importance:
            return super().get_posterior_weights()
        log_w = self.fs.nested_samples['logL'] + self.fs.nested_samples['logW']
        return np.exp(log_w - np.logaddexp.reduce(log_w))

    def _translate_kwargs(self, kwargs):
        super()._translate_kwargs(kwargs)
        kwargs['n_pool'] = None  # batches run in this process; a worker pool would fork CUDA

    def get_nessai_model(self):
        model = super().get_nessai_model()

        def log_likelihood(x, **_):
            parameters = dict(self.parameters)  # includes fixed (delta-function) parameters
            parameters.update({k: x[k] for k in self.search_parameter_keys})
            log_l = self.batched_likelihood.log_likelihood_ratio(parameters)
            return log_l if self.use_ratio else log_l + self.likelihood.noise_log_likelihood()

        model.log_likelihood = log_likelihood
        # Declare it vectorised: nessai's own check needs batch == single to 1e-15,
        # which float32 GPU results don't meet, and would silently fall back to one point at a time
        model.vectorised_likelihood = True
        return model


class BatchedPocoMC(Sampler):
    """
    pocoMC (preconditioned Monte Carlo: sequential Monte Carlo with a normalising flow)
    with the likelihood evaluated in batches by a BatchedLikelihood (needs the
    ``pocomc`` package). Used like BatchedNessai:

        sampler = BatchedPocoMC(batched, likelihood, priors, outdir=outdir, label=label)
        result = bilby.run_sampler(likelihood, priors, sampler=sampler, outdir=outdir, label=label)

    Keyword arguments go to pocomc.Sampler or its run() (e.g. n_effective, n_active,
    n_total, n_evidence, random_state). The evidence is pocoMC's importance-sampling
    estimate from the final flow (or its SMC estimate if n_evidence=0). The flow trains
    on the CPU; the batches of n_active points go to the likelihood's device.
    See the README for a full example.
    """

    external_sampler_name = 'pocomc'
    sampling_seed_key = 'random_state'
    _fixed = dict(prior=None, likelihood=None, n_dim=None, vectorize=None, periodic=None, reflective=None,
                  likelihood_args=None, likelihood_kwargs=None, blobs_dtype=None, pool=None, progress=None)

    def __init__(self, batched_likelihood, likelihood, priors, **kwargs):
        self.batched_likelihood = batched_likelihood
        _fix_marginalised(batched_likelihood, likelihood, priors, kwargs)
        super().__init__(likelihood, priors, **kwargs)

    @staticmethod
    def _signature_defaults(function):
        import inspect
        return {k: p.default for k, p in inspect.signature(function).parameters.items() if k != 'self'}

    @property
    def default_kwargs(self):
        import pocomc
        kwargs = {**self._signature_defaults(pocomc.Sampler.__init__),
                  **self._signature_defaults(pocomc.Sampler.run)}
        return {k: v for k, v in kwargs.items() if k not in self._fixed}

    def run_sampler(self):
        import pocomc
        from bilby.core.result import rejection_sample
        keys, priors = self.search_parameter_keys, self.priors
        run_keys = self._signature_defaults(pocomc.Sampler.run)
        run_kwargs = {k: v for k, v in self.kwargs.items() if k in run_keys}
        init_kwargs = {k: v for k, v in self.kwargs.items() if k not in run_keys}
        init_kwargs.setdefault('output_dir', f'{self.outdir}/{self.label}_pocomc')

        class Prior:  # what pocomc needs of a prior, from bilby's
            dim = len(keys)
            bounds = np.array([[priors[k].minimum, priors[k].maximum] for k in keys])

            @staticmethod
            def logpdf(x):
                return priors.ln_prob({k: x[:, i] for i, k in enumerate(keys)}, axis=0)

            @staticmethod
            def rvs(size=1):
                samples = priors.sample_subset_constrained(keys, size)  # respects Constraint priors
                return np.column_stack([samples[k] for k in keys])

        def log_likelihood(x):
            parameters = dict(self.parameters)  # includes fixed (delta-function) parameters
            parameters.update({k: x[:, i] for i, k in enumerate(keys)})
            log_l = self.batched_likelihood.log_likelihood_ratio(parameters)
            return log_l if self.use_ratio else log_l + self.likelihood.noise_log_likelihood()

        boundary = [priors[k].boundary for k in keys]
        sampler = pocomc.Sampler(
            Prior(), log_likelihood, vectorize=True,
            periodic=[i for i, b in enumerate(boundary) if b == 'periodic'] or None,
            reflective=[i for i, b in enumerate(boundary) if b == 'reflective'] or None, **init_kwargs)
        sampler.run(**run_kwargs)

        x, weights, log_l, _ = sampler.posterior()
        posterior = rejection_sample(np.column_stack([x, log_l]), weights)
        self.result.samples = posterior[:, :-1]
        self.result.log_likelihood_evaluations = posterior[:, -1]
        self.result.log_evidence, self.result.log_evidence_err = sampler.evidence()
        self.result.num_likelihood_evaluations = sampler.calls
        return self.result
