"""
Batched log-likelihood ratio of bilby's GravitationalWaveTransient, evaluated in torch on
CPU or GPU for a waveform model that generates many parameter points at once.

Reproduces, for many parameter points in one call,

    bilby.gw.likelihood.GravitationalWaveTransient(
        interferometers, waveform_generator, priors=priors,
        time_marginalization=..., distance_marginalization=...,
    ).log_likelihood_ratio()

optionally also marginalised over the orbital phase (exactly, for higher modes); and the
post-processing of the samples in batches too (reconstructing the marginalised parameters,
per-detector log likelihoods and SNRs).

Check against bilby:  python -m bilby_batched.selfcheck [cpu|cuda]
"""
import numpy as np
import torch
from bilby.core.prior import DeltaFunction
from bilby.gw.utils import greenwich_mean_sidereal_time

_C = 299792458.0  # speed of light, as in bilby_cython


def _harmonics(ks, phi):
    """Weights of the orbital-phase basis, (..., 2K): cos(k phi), sin(k phi) for each k in ks."""
    return torch.stack([f(k * phi) for k in ks for f in (torch.cos, torch.sin)], -1)


def _categorical(log_p, rng):
    """Index drawn from each row of unnormalised log probabilities (torch, (n, K)), as numpy."""
    cdf = torch.softmax(log_p, dim=-1).cumsum(dim=-1).cpu().numpy()
    return np.minimum((cdf < rng.random(len(cdf))[:, None] * cdf[:, -1:]).sum(axis=1), cdf.shape[1] - 1)


class _TorchBicubicSpline:
    """bilby's BoundedRectBivariateSpline (the distance-marginalisation table: a cubic
    scipy RectBivariateSpline, with a fill value outside its bounds) evaluated in torch."""

    def __init__(self, spline, device):
        tx, ty, c = spline.tck
        assert tuple(spline.degrees) == (3, 3)
        self.tx = torch.as_tensor(tx, device=device)
        self.ty = torch.as_tensor(ty, device=device)
        self.c = torch.as_tensor(c, device=device)  # coefficient (i, j) at i * (len(ty) - 4) + j
        self.ny = len(ty) - 4
        self.bounds = spline.x_min, spline.x_max, spline.y_min, spline.y_max
        self.fill = float(spline.fill_value)

    @staticmethod
    def _basis(t, x):
        """Index of the first of the 4 cubic B-splines nonzero at x, and their values (de Boor)."""
        l = (torch.searchsorted(t, x.contiguous(), right=True) - 1).clamp(3, len(t) - 5)
        left = [None] + [x - t[l + 1 - j] for j in (1, 2, 3)]
        right = [None] + [t[l + j] - x for j in (1, 2, 3)]
        N = [torch.ones_like(x)]
        for j in (1, 2, 3):
            saved, new = 0.0, []
            for r in range(j):
                temp = N[r] / (right[r + 1] + left[j - r])
                new.append(saved + right[r + 1] * temp)
                saved = left[j - r] * temp
            N = new + [saved]
        return l - 3, N

    def __call__(self, x, y):
        ix, nx = self._basis(self.tx, x)
        iy, ny = self._basis(self.ty, y)
        out = 0.0
        for i in range(4):
            row = (ix + i) * self.ny + iy
            for j in range(4):
                out = out + nx[i] * ny[j] * self.c[row + j]
        x_min, x_max, y_min, y_max = self.bounds
        return torch.where((x < x_min) | (x > x_max) | (y < y_min) | (y > y_max), self.fill, out)


class BatchedLikelihood:
    """
    Log-likelihood ratio of bilby's GravitationalWaveTransient for many parameter points at once.

    likelihood: the equivalent bilby GravitationalWaveTransient (with a time- or frequency-domain
        waveform generator) and the marginalisations wanted: time_marginalization and/or
        distance_marginalization (with priors); bilby's phase_marginalization (exact
        only for the (2,2) mode) is not supported. Time, distance, settings and lookup
        table are taken from it, so the batched values match its log_likelihood_ratio.
    waveform: the batched equivalent of the generator's time_domain_source_model, as
        waveform(parameters, times) -> {m: H_m}. parameters is a dict of numpy arrays of
        length n (the sampled ones after the generator's parameter_conversion), times
        the generator's time_array; each H_m is complex, (n, len(times)), a torch tensor
        on `device` (or anything torch.as_tensor takes), such that
            h_plus - i h_cross = sum_m H_m exp(-i m parameters['phase'])
        with the merger at times[0] as bilby expects of a time-domain model. For an
        aligned-spin model with higher modes, H_m = sum_l Y_lm(theta_jn, pi/2) h_lm.
        A model whose phase dependence is not of this form can return {0: h_plus - i h_cross}
        evaluated at parameters['phase'] (without orbital_phase_marginalization).
        With a frequency-domain generator, the batched frequency_domain_source_model instead:
        waveform(parameters, frequencies) -> {m: (P_m, C_m)}, frequencies the generator's
        frequency_array, P_m and C_m complex (n, len(frequencies)), such that
            h~_plus = sum_m P_m exp(-i m phase),   h~_cross = sum_m C_m exp(-i m phase)
        in bilby's normalisation and time convention ({0: (h~_plus, h~_cross)} at the phase
        otherwise). bilby_batched.waveforms has these for LAL approximants.
    device: where the likelihood is evaluated, e.g. 'cpu' or 'cuda'.
    orbital_phase_marginalization: also marginalise over the orbital phase, exactly for
        higher modes: the strain is a trigonometric polynomial in the phase (above), so
        it is built once per point and the phase is integrated on a grid of
        ~phase_points_per_snr * SNR points. The 'phase' parameter is then ignored;
        the samplers in bilby_batched.samplers fix it in the priors.
    time_upsampling: with time marginalisation, sum over arrival times on a grid this many
        times finer than bilby's (spacing 2 / sampling_frequency, ~1 ms at 2048 Hz), or
        'auto': the power of 2 >= the matched-filter SNR (per chunk, up to 64). bilby's grid
        is far coarser than the time resolution of a loud signal (the marginalised likelihood
        then depends strongly on time_jitter); upsampled, the sum converges and
        jitter_time=False can be used. 1 (default) reproduces bilby.
    peak_window: with time upsampling U >= 16 (loud points), evaluate the fine time grid only
        within +-2 of bilby's grid steps (~2 ms) of each point's own peak, where everything
        within exp(-40) of the integral lies at these SNRs (the peak is ~2 ms / SNR wide).
        A point with another maximum on bilby's grid that comes close is done on the full grid.
    chunk_size: points evaluated together; lower it if GPU memory runs out.

    log_likelihood_ratio(parameters) takes a dict of equal-length arrays with the
    usual bilby keys (e.g. from PriorDict.sample(N)) and returns an array of shape (N,).
    """

    def __init__(self, likelihood, waveform, device='cpu', chunk_size=512,
                 orbital_phase_marginalization=False, phase_points_per_snr=16, time_upsampling=1,
                 peak_window=True):
        if likelihood.phase_marginalization:
            raise NotImplementedError("bilby's phase_marginalization is exact only for the (2,2) mode; "
                                      "use orbital_phase_marginalization=True instead")
        if getattr(likelihood, 'calibration_marginalization', False):
            raise NotImplementedError('calibration marginalisation is not supported')
        if getattr(likelihood, 'reference_frame', 'sky') != 'sky' or \
                'geocent' not in getattr(likelihood, 'time_reference', 'geocent'):
            raise NotImplementedError('only reference_frame="sky" and time_reference="geocenter"')
        self.likelihood = likelihood
        self.waveform_generator = likelihood.waveform_generator
        self.waveform = waveform
        self.frequency_domain = self.waveform_generator.frequency_domain_source_model is not None
        self.device = torch.device(device)
        self.chunk_size = chunk_size
        self.orbital_phase_marginalization = orbital_phase_marginalization
        self.phase_points_per_snr = phase_points_per_snr
        self.peak_window = peak_window
        dev = self.device

        self.time_marginalization = likelihood.time_marginalization
        self.jitter_time = self.time_marginalization and likelihood.jitter_time
        if self.time_marginalization:
            # bilby's time grid (spacing 2 / sampling_frequency), restricted to the prior (with room for the jitter)
            prior, dt = likelihood.priors['geocent_time'], likelihood._delta_tc
            self._tidx = np.flatnonzero((likelihood._times >= prior.minimum - dt) &
                                        (likelihood._times <= prior.maximum + dt))
            self.time_upsampling = time_upsampling if time_upsampling == 'auto' else int(time_upsampling)
        self.distance_marginalization = likelihood.distance_marginalization
        if self.distance_marginalization:
            self._ref_dist = likelihood._ref_dist
            self._distance_spline = _TorchBicubicSpline(likelihood._interp_dist_margd_loglikelihood, dev)

        self._ifos = []
        for ifo in likelihood.interferometers:
            if type(ifo.calibration_model).__name__ != 'Recalibrate':
                raise NotImplementedError('calibration models are not supported')
            mask = ifo.frequency_mask
            psd = ifo.power_spectral_density_array[mask]
            d = dict(
                name=ifo.name,
                mask=torch.as_tensor(mask, device=dev),
                f=torch.as_tensor(ifo.frequency_array[mask], device=dev),
                data_over_psd=torch.as_tensor(ifo.frequency_domain_strain[mask] / psd, device=dev),
                inv_psd=torch.as_tensor(1 / psd, device=dev),
                norm=4 / ifo.strain_data.duration,
                start_time=ifo.strain_data.start_time,
                vertex=ifo.geometry.vertex,
                detector_tensor=ifo.geometry.detector_tensor,
            )
            if self.time_marginalization:
                # bilby: fft over all frequencies but the last of signal * conj(data) / psd
                n_fft = len(mask) - 1
                full_index = np.flatnonzero(mask)
                keep = full_index < n_fft
                d.update(n_fft=n_fft, fft_index=torch.as_tensor(full_index[keep], device=dev),
                         fft_keep=torch.as_tensor(keep, device=dev),
                         f_keep=torch.as_tensor(ifo.frequency_array[full_index[keep]], device=dev),
                         conj_data_over_psd=d['data_over_psd'].conj())
            self._ifos.append(d)

    def log_likelihood_ratio(self, parameters):
        return self._evaluate(parameters, draw_phase=None)

    def sample_orbital_phase(self, parameters, rng=None):
        """Draw the orbital phase of each point from its conditional posterior given the
        other parameters (marginalised over time/distance as configured)."""
        return self._evaluate(parameters, draw_phase=np.random.default_rng(rng))

    def reconstruct_marginalised(self, parameters, rng=None):
        """
        bilby's likelihood-based post-processing of posterior samples, in batches: draws the
        marginalised parameters (orbital phase, then arrival time, then distance, each from
        its conditional posterior given the others, as bilby's
        generate_posterior_sample_from_marginalized_likelihood), then gives per detector
        <ifo>_log_likelihood (at the drawn phase, marginalised over time/distance as
        configured, as compute_per_detector_log_likelihood), <ifo>_matched_filter_snr
        (complex) and <ifo>_optimal_snr at the drawn parameters. The arrival time is drawn
        on a grid 64 times finer than bilby's time-marginalisation grid. Returns a dict of arrays.
        """
        rng = np.random.default_rng(rng)
        out = {}
        if self.orbital_phase_marginalization:
            out['phase'] = self._evaluate(parameters, draw_phase=rng)
            parameters = dict(parameters, phase=out['phase'])
        p = self._prepare(parameters)
        chunks = [self._reconstruct_chunk({k: v[i:i + self.chunk_size] for k, v in p.items()}, rng)
                  for i in range(0, len(p['geocent_time']), self.chunk_size)]
        return {**out, **{k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}}

    def generate_all_bbh_parameters(self, samples, likelihood=None, priors=None, **kwargs):
        """conversion_function for bilby.run_sampler: bilby.gw.conversion.generate_all_bbh_parameters,
        with its likelihood-based steps done in batches by reconstruct_marginalised."""
        from bilby.core.prior import Uniform
        from bilby.gw.conversion import generate_all_bbh_parameters
        if isinstance(samples, dict):
            # run_sampler also converts the injection parameters, passing the likelihood: that
            # would replace the injected time/distance/phase with draws, so leave it out
            return generate_all_bbh_parameters(samples, priors=priors, **kwargs)
        samples = samples.copy()
        parameters = {k: np.asarray(samples[k]) for k in samples.keys()}
        for key, prior in (priors or {}).items():  # fixed parameters (geocent_time, luminosity_distance, ...)
            if key not in parameters and isinstance(prior, (int, float, DeltaFunction)):
                parameters[key] = np.full(len(samples), getattr(prior, 'peak', prior))
        for key, value in self.reconstruct_marginalised(parameters).items():
            samples[key] = value
        if priors is not None:
            # as bilby, give the marginalised parameters their priors back (otherwise the
            # fixed values would also overwrite the draws); the orbital phase one is uniform
            for key in self.likelihood._marginalized_parameters:
                priors[key] = self.likelihood.priors[key]
            if self.orbital_phase_marginalization:
                priors['phase'] = Uniform(0, 2 * np.pi, name='phase', boundary='periodic')
        return generate_all_bbh_parameters(samples, priors=priors, **kwargs)

    def _prepare(self, parameters):
        """Parameters converted by the waveform generator, as equal-length arrays"""
        p = {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in parameters.items()}
        if self.jitter_time:
            p['geocent_time'] = p['geocent_time'] + p['time_jitter']
        p, _ = self.waveform_generator.parameter_conversion(p)
        if self.orbital_phase_marginalization:
            p.setdefault('phase', 0.0)
        # copies: nessai passes strided views into structured arrays, which torch can't wrap
        return dict(zip(p, (np.array(v) for v in np.broadcast_arrays(*p.values()))))

    def _evaluate(self, parameters, draw_phase):
        p = self._prepare(parameters)
        n = len(p['geocent_time'])
        out = np.empty(n)
        for i in range(0, n, self.chunk_size):
            sl = slice(i, i + self.chunk_size)
            out[sl] = self._chunk({k: v[sl] for k, v in p.items()}, draw_phase)
        return out

    @torch.inference_mode()
    def _polarisations(self, p, basis):
        """FFT of (h+, hx), (n, J, F): the orbital-phase basis (J = 2 len(ks)) if basis, else
        (J = 1) at p['phase']. Returns ks, hp, hc."""
        dev = self.device
        fd = self.frequency_domain
        wfg = self.waveform_generator
        Hp, Hn = {}, {}
        for m, h in self.waveform(p, wfg.frequency_array if fd else wfg.time_array).items():
            h = tuple(torch.as_tensor(x, device=dev) for x in h) if fd else torch.as_tensor(h, device=dev)
            (Hp if m >= 0 else Hn)[abs(m)] = h
        ks = sorted(set(Hp) | set(Hn))
        # grouping +-k: (h+, hx) = sum_k cos(k phi) basis_ck + sin(k phi) basis_sk
        plus, cross = [], []
        for k in ks:
            if fd:  # P_k e^{-ik phi} + P_-k e^{ik phi} = (P_k + P_-k) cos k phi - i (P_k - P_-k) sin k phi, likewise C
                (pp, cp), (pn, cn) = Hp.pop(k, (0, 0)), Hn.pop(k, (0, 0))
                plus += [pp + pn, -1j * (pp - pn)]
                cross += [cp + cn, -1j * (cp - cn)]
            else:  # h+ - i hx = sum_m H_m exp(-i m phi)
                hp, hn = Hp.pop(k, 0), Hn.pop(k, 0)
                S, D = hp + hn, hp - hn
                plus += [S.real, D.imag]
                cross += [-S.imag, D.real]
        if basis:
            plus, cross = torch.stack(plus, 1), torch.stack(cross, 1)  # (n, J, T), J = 2 len(ks)
        else:
            w = _harmonics(ks, torch.as_tensor(p['phase'], device=dev))  # (n, J)
            plus = sum(w[:, j, None] * b for j, b in enumerate(plus))[:, None]
            cross = sum(w[:, j, None] * b for j, b in enumerate(cross))[:, None]
        if fd:
            return ks, plus, cross
        fs = wfg.sampling_frequency
        return ks, torch.fft.rfft(plus) / fs, torch.fft.rfft(cross) / fs

    def _detector_signals(self, p, hp, hc):
        """Yields (ifo, signal (n, J, F within the mask)) for each detector: the projection
        and time shift of bilby's Interferometer."""
        dev = self.device
        gmst = np.fmod(greenwich_mean_sidereal_time(p['geocent_time']), 2 * np.pi)
        phi, theta, psi = p['ra'] - gmst, np.pi / 2 - p['dec'], p['psi']
        cphi, sphi, cth, sth, cpsi, spsi = (np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta),
                                            np.cos(psi), np.sin(psi))
        mv = np.stack([-cth * cphi * spsi + sphi * cpsi, -cth * sphi * spsi - cphi * cpsi, sth * spsi], -1)
        nv = np.stack([-cth * cphi * cpsi - sphi * spsi, -cth * sphi * cpsi + cphi * spsi, sth * cpsi], -1)
        e_plus = mv[:, :, None] * mv[:, None, :] - nv[:, :, None] * nv[:, None, :]
        e_cross = mv[:, :, None] * nv[:, None, :] + nv[:, :, None] * mv[:, None, :]
        src = np.stack([sth * cphi, sth * sphi, cth], -1)
        for ifo in self._ifos:
            f_plus = torch.as_tensor(np.einsum('ij,nij->n', ifo['detector_tensor'], e_plus), device=dev)
            f_cross = torch.as_tensor(np.einsum('ij,nij->n', ifo['detector_tensor'], e_cross), device=dev)
            delay = (-src @ ifo['vertex']) / _C
            shift = torch.as_tensor((p['geocent_time'] - ifo['start_time']) + delay, device=dev)
            mask = ifo['mask']
            signal = hp[:, :, mask] * f_plus[:, None, None] + hc[:, :, mask] * f_cross[:, None, None]
            yield ifo, signal * torch.exp(-1j * 2 * np.pi * shift[:, None, None] * ifo['f'])

    @staticmethod
    def _fft_product(ifo, signal):
        """bilby's time-marginalisation integrand of a detector signal (n, J, F)"""
        return ifo, (ifo['norm'] * signal * ifo['conj_data_over_psd'])[:, :, ifo['fft_keep']]

    def _time_shifted(self, products, offset):
        """Re <e_j(t)|d> summed over (ifo, product) pairs, on bilby's time grid (within the
        prior) shifted by offset seconds: (n, J, T)"""
        out = 0.0
        for ifo, product in products:
            integrand = torch.zeros(*product.shape[:2], ifo['n_fft'], dtype=product.dtype, device=product.device)
            integrand[:, :, ifo['fft_index']] = \
                product if offset == 0 else product * torch.exp(-2j * np.pi * offset * ifo['f_keep'])
            out = out + torch.fft.fft(integrand)[:, :, self._tidx].real
        return out

    def _upsampled(self, products, Z, U):
        """Z (n, J, T) on bilby's grid extended to U times finer, (n, J, T U) ordered (t, offset)"""
        offsets = np.arange(U) * self.likelihood._delta_tc / U
        return Z if U == 1 else torch.stack([Z] + [self._time_shifted(products, o) for o in offsets[1:]], -1).flatten(-2)

    WINDOW = 2  # half-width of the peak window, in bilby's time steps

    def _window_centres(self, ks, G, Z, bound2):
        """Each point's peak on bilby's grid, the best log L reached at 64 orbital phases (a value some
        cell attains), and whether it needs the full grid: a column outside its window whose upper bound
        (bound2 / 2, over all phases) comes within 40 + 10% of that value, or a window leaving the grid.
        The 10% covers what the bound can gain between bilby's grid points."""
        K, T = self.WINDOW, Z.shape[2]
        W = _harmonics(ks, torch.linspace(0, 2 * np.pi, 65, dtype=torch.float64, device=Z.device)[:-1])
        hh = torch.einsum('pj,njk,pk->np', W, G, W)
        reach = (torch.einsum('pj,njt->npt', W, Z) - hh[:, :, None] / 2).amax(dim=1)   # (n, T)
        centre = reach.argmax(dim=1)
        floor = reach.gather(1, centre[:, None])
        outside = (torch.arange(T, device=Z.device)[None, :] - centre[:, None]).abs() > K
        full = ((bound2 / 2 >= floor - 40 - 0.1 * floor.abs()) & outside).any(dim=1)
        full |= (centre < K) | (centre >= T - K)
        return centre, full.cpu().numpy()

    def _windowed(self, p, products, centre, U):
        """Z (n, J, C) and log weights (n, C) on the fine grid (U per bilby step) of each point's window,
        columns ordered as in _upsampled. A shared (F, C) matrix of time shifts applied to each point's
        integrand, after a per-point shift to its window: one matrix product instead of U - 1 FFTs."""
        n, K, dt = len(centre), self.WINDOW, self.likelihood._delta_tc
        start = centre - K                                                    # first bilby column of the window
        tau = torch.as_tensor((np.arange(-K, K + 1)[:, None] + np.arange(U)[None, :] / U).ravel() * dt + K * dt,
                              device=self.device)                            # (C,), from the window's start
        k0 = torch.as_tensor(self._tidx, device=self.device)[start]          # its fft index, (n,)
        Z = 0.0
        for ifo, product in products:
            ramp = torch.exp(-2j * np.pi * k0[:, None].double() * ifo['fft_index'][None, :].double() / ifo['n_fft'])
            shifts = torch.exp(-2j * np.pi * ifo['f_keep'][:, None] * tau[None, :])  # (F, C)
            Z = Z + ((product * ramp[:, None, :]) @ shifts).real                 # (n, J, C)
        _, log_w = self._time_grid(p, U, n)                                       # (n, T U)
        cols = (start * U)[:, None] + torch.arange(tau.shape[0], device=self.device)[None, :]
        return Z, log_w.gather(1, cols)

    def _time_grid(self, p, U, n):
        """Arrival times of the columns of _upsampled (numpy, (1 or n, T U)) and their log
        weights prior(t) * spacing, (n, T U)"""
        dt = self.likelihood._delta_tc
        # bilby pairs fft index k with _times[k] (one grid step later than the shift)
        times = (self.likelihood._times[self._tidx][:, None] + np.arange(U)[None, :] * dt / U).ravel()[None, :]
        if self.jitter_time:
            times = times + p['time_jitter'][:, None]
        with np.errstate(divide='ignore'):
            log_w = np.log(self.likelihood.priors['geocent_time'].prob(times) * dt / U)
        return times, torch.as_tensor(np.broadcast_to(log_w, (n, times.shape[-1])), device=self.device)

    def _cell_log_l(self, dh, hh, scale):
        """log L at fixed phase and time from Re <h|d> and <h|h> (broadcast), marginalised over distance if configured"""
        if not self.distance_marginalization:
            return dh - hh / 2
        scale = scale.reshape(-1, *[1] * (dh.ndim - 1))
        dh, hh = torch.broadcast_tensors(dh, hh)
        return self._distance_spline(dh * scale, hh * scale * scale)

    @torch.inference_mode()
    def _chunk(self, p, draw_phase=None):
        dev = self.device
        n = len(p['geocent_time'])
        ks, hp, hc = self._polarisations(p, basis=self.orbital_phase_marginalization)

        # Per detector: G[n, j, k] = Re <e_j|e_k> and Re <e_j|d>, the latter as a function of
        # the time shift (FFT) if time is marginalised
        G, Z, products = 0.0, 0.0, []
        for ifo, signal in self._detector_signals(p, hp, hc):
            G = G + ifo['norm'] * torch.einsum('njf,nkf->njk', signal.conj() * ifo['inv_psd'], signal).real
            if self.time_marginalization:
                products.append(self._fft_product(ifo, signal))
            else:
                Z = Z + ifo['norm'] * (signal.conj() * ifo['data_over_psd']).sum(-1).real[:, :, None]
            del signal
        del hp, hc

        # sup over all weights w of (w.Z)^2 / (w G w^T), by Cauchy-Schwarz (Z lies in the range of G):
        # for every phase at once, it bounds both the matched-filter SNR^2 and 2 (<d|h> - <h|h> / 2)
        G_pinv = torch.linalg.pinv(G, hermitian=True)

        # matched-filter SNR of each point (max over bilby's time grid and 64 phases) and template SNR
        Z = self._time_shifted(products, 0.0) if self.time_marginalization else Z
        coarse = _harmonics(ks, torch.linspace(0, 2 * np.pi, 65, dtype=torch.float64, device=dev)[:-1]) \
            if self.orbital_phase_marginalization else torch.ones(1, 1, dtype=torch.float64, device=dev)
        hh_coarse = torch.einsum('pj,njk,pk->np', coarse, G, coarse).clamp_min(1e-300)
        snr_mf = (torch.einsum('pj,njt->npt', coarse, Z) / hh_coarse.sqrt()[:, :, None]).amax(dim=(1, 2))
        snr_mf = snr_mf.clamp_min(0).cpu().numpy()
        snr_opt = hh_coarse.amax(dim=1).sqrt().cpu().numpy()

        # Grids from each point's own SNR (a chunk-wide maximum would let one loud point refine
        # the grids of all the others); points with the same grids are integrated together
        U = np.ones(n, dtype=int)
        if self.time_marginalization:
            if self.time_upsampling == 'auto':  # the time peak is ~2 ms / SNR wide: a spacing of ~1 ms / (SNR / 2) resolves it
                U = np.clip(2 ** np.ceil(np.log2(np.maximum(snr_mf / 2, 1.0))), 1, 64).astype(int)
            else:
                U[:] = self.time_upsampling
            if not self.orbital_phase_marginalization:
                U[:] = U.max()  # cheap without phase grids: one group (per-point grids only add overhead)
        n_phi = np.ones(n, dtype=int)
        if self.orbital_phase_marginalization:
            # the integrand is periodic and ~1/(2 SNR) wide in the phase, so the trapezoid rule
            # converges exponentially once the spacing resolves it
            snr = snr_mf if self.distance_marginalization else np.maximum(snr_mf, snr_opt)  # the distance follows the data
            n_phi = np.clip(2 ** np.ceil(np.log2(np.maximum(self.phase_points_per_snr * snr, 1.0))), 64, 8192).astype(int)
        # each group has a fixed overhead: move groups of < 32 points to the cheapest finer one
        levels = sorted(set(zip(U.tolist(), n_phi.tolist())), key=lambda l: l[0] * l[1])
        for u, m in levels:
            here = (U == u) & (n_phi == m)
            finer = [(u2, m2) for u2, m2 in levels if (u2, m2) != (u, m) and u2 >= u and m2 >= m
                     and ((U == u2) & (n_phi == m2)).any()]
            if 0 < here.sum() < 32 and finer:
                U[here], n_phi[here] = min(finer, key=lambda l: l[0] * l[1])
        out = np.empty(n)
        for u, m in sorted(set(zip(U.tolist(), n_phi.tolist()))):
            idx = np.flatnonzero((U == u) & (n_phi == m))
            i = torch.as_tensor(idx, device=dev)
            out[idx] = self._integrate({k: v[idx] for k, v in p.items()}, ks, G[i], G_pinv[i], Z[i],
                                       [(ifo, product[i]) for ifo, product in products], u, m, draw_phase)
        return out

    def _integrate(self, p, ks, G, G_pinv, Z, products, U, n_phi, draw_phase, window=None):
        """The rest of _chunk for points sharing a time upsampling U and n_phi phases."""
        dev = self.device
        n = len(p['geocent_time'])

        def snr2(Z):
            return torch.einsum('njt,njk,nkt->nt', Z, G_pinv, Z).clamp_min(0)

        if window is None:
            window = self.time_marginalization and self.peak_window and U >= 16
        if window:
            centre, full = self._window_centres(ks, G, Z, snr2(Z))
            if full.any():  # those points on the full grid, the rest windowed
                out = np.empty(n)
                for sel, w in ((full, False), (~full, True)):
                    if sel.any():
                        i = np.flatnonzero(sel)
                        t = torch.as_tensor(i, device=dev)
                        out[i] = self._integrate({k: v[i] for k, v in p.items()}, ks, G[t], G_pinv[t], Z[t],
                                                 [(ifo, pr[t]) for ifo, pr in products], U, n_phi, draw_phase, w)
                return out
            Z, log_w = self._windowed(p, products, centre, U)
            del products
        elif self.time_marginalization:
            Z = self._upsampled(products, Z, U)
            del products
            _, log_w = self._time_grid(p, U, n)
        else:
            log_w = torch.zeros(n, 1, dtype=torch.float64, device=dev)

        if self.orbital_phase_marginalization:
            phase = torch.linspace(0, 2 * np.pi, n_phi + 1, dtype=torch.float64, device=dev)[:-1]
            W = _harmonics(ks, phase)  # (n_phi, J)
        else:
            W = torch.ones(1, 1, dtype=torch.float64, device=dev)
        hh = torch.einsum('pj,njk,pk->np', W, G, W)  # (n, n_phi)

        scale = torch.as_tensor(p['luminosity_distance'], device=dev) / self._ref_dist \
            if self.distance_marginalization else None

        # Prune what cannot contribute: a floor below each point's total (its exact value at one
        # cell), and upper bounds per time sample (over all phases) and per cell; what lies 40
        # below the floor adds < exp(-40) each
        column_bound = snr2(Z) / 2 + log_w  # (n, T)
        t_best = column_bound.argmax(dim=1)
        z_best = Z.gather(2, t_best[:, None, None].expand(-1, Z.shape[1], 1))  # (n, J, 1)
        floor = (self._cell_log_l(torch.einsum('pj,njt->npt', W, z_best), hh[:, :, None], scale)[:, :, 0].amax(dim=1)
                 + log_w.gather(1, t_best[:, None])[:, 0])
        keep_t = column_bound >= (floor - 40)[:, None]
        # Points whose peaks lie at different times keep different columns: their union can be far wider
        # than any one point's set. So the few points that keep many columns go separately, and the rest
        # use their own columns (padded to the largest count) when that beats the union.
        k = keep_t.sum(dim=1)
        light = k <= max(64.0, 4 * float(k.double().median()))
        log_l = torch.empty(n, n_phi, dtype=torch.float64, device=dev)
        for sel in (light, ~light):
            i = sel.nonzero()[:, 0]
            if len(i) == 0:
                continue
            kt, zs, lw = keep_t[i], Z[i], log_w[i]
            columns = kt.any(dim=0).nonzero()[:, 0]
            k_max = int(kt.sum(dim=1).max())
            if k_max < 0.5 * len(columns):
                order = torch.argsort(kt.to(torch.int8), dim=1, descending=True, stable=True)[:, :k_max]
                zs = zs.gather(2, order[:, None, :].expand(-1, zs.shape[1], -1))
                lw = torch.where(kt.gather(1, order), lw.gather(1, order), -np.inf)
            else:
                zs, lw = zs[:, :, columns], torch.where(kt, lw, -np.inf)[:, columns]
            log_l[i] = self._phase_time_sum(W, zs, hh[i], lw, floor[i], None if scale is None else scale[i])

        if not self.orbital_phase_marginalization:
            return log_l[:, 0].cpu().numpy()
        if draw_phase is None:
            return (torch.logsumexp(log_l, dim=1) - np.log(n_phi)).cpu().numpy()
        idx = _categorical(log_l, draw_phase)
        return np.mod(phase.cpu().numpy()[idx] + (draw_phase.random(n) - 0.5) * 2 * np.pi / n_phi, 2 * np.pi)

    def _phase_time_sum(self, W, Z, hh, log_w, floor, scale):
        """log sum over the time columns of L(phase, t) w(t), for every phase of W: (n, n_phi)"""
        n = Z.shape[0]
        block = max(1, int(1.6e7 // (n * max(Z.shape[-1], 1))))  # keep the (n, block, T) arrays ~100 MB
        log_l = []
        for i in range(0, W.shape[0], block):
            dh = torch.einsum('pj,njt->npt', W[i:i + block], Z)
            hb = hh[:, i:i + block, None]
            if self.distance_marginalization:
                bound = torch.nan_to_num(dh.clamp_min(0) ** 2 / (2 * hb), nan=-np.inf) + log_w[:, None, :]
                keep = bound >= (floor - 40)[:, None, None]
                cells = torch.full_like(dh, -np.inf)
                s = scale[:, None, None].expand_as(dh)
                cells[keep] = self._distance_spline((dh * s)[keep], (hb * s * s).expand_as(dh)[keep])
            else:
                cells = dh - hb / 2
            log_l.append(torch.logsumexp(cells + log_w[:, None, :], dim=-1))
        return torch.cat(log_l, dim=1)

    @torch.inference_mode()
    def _reconstruct_chunk(self, p, rng):
        """See reconstruct_marginalised; p has every parameter, the orbital phase drawn already."""
        dev = self.device
        n = len(p['geocent_time'])
        _, hp, hc = self._polarisations(p, basis=False)
        signals = [(ifo, s) for ifo, s in self._detector_signals(p, hp, hc)]  # (n, 1, F) each
        scale = torch.as_tensor(p['luminosity_distance'], device=dev) / self._ref_dist \
            if self.distance_marginalization else None

        def inner_products(signals):  # complex <h|d> and <h|h> per detector, (I, n)
            dh = torch.stack([ifo['norm'] * (s[:, 0].conj() * ifo['data_over_psd']).sum(-1) for ifo, s in signals])
            hh = torch.stack([ifo['norm'] * (s[:, 0].abs() ** 2 * ifo['inv_psd']).sum(-1) for ifo, s in signals])
            return dh, hh

        out = {}
        if self.time_marginalization:
            # Arrival time on a grid 64 times finer than bilby's (~15 us at 2048 Hz, finer than
            # bilby's own 16384 Hz reconstruction), marginalised over distance if configured
            U = 64
            series = [self._upsampled([pr], self._time_shifted([pr], 0.0), U)[:, 0]
                      for pr in (self._fft_product(ifo, s) for ifo, s in signals)]  # (n, T U) each
            times, log_w = self._time_grid(p, U, n)
            _, hh = inner_products(signals)
            for (ifo, _), z, h in zip(signals, series, hh):
                out[f"{ifo['name']}_log_likelihood"] = \
                    torch.logsumexp(self._cell_log_l(z, h[:, None], scale) + log_w, -1).cpu().numpy()
            idx = _categorical(self._cell_log_l(sum(series), hh.sum(0)[:, None], scale) + log_w, rng)
            # the arrival time itself (with any time_jitter included), as bilby stores it: one
            # grid step before the time the likelihood pairs with each shift
            times = np.broadcast_to(times, (n, times.shape[-1]))[np.arange(n), idx] - self.likelihood._delta_tc
            p = dict(p, geocent_time=times + (rng.random(n) - 0.5) * self.likelihood._delta_tc / U)
            out['geocent_time'] = p['geocent_time']
            signals = list(self._detector_signals(p, hp, hc))
        dh, hh = inner_products(signals)
        if not self.time_marginalization:
            for (ifo, _), d, h in zip(signals, dh, hh):
                out[f"{ifo['name']}_log_likelihood"] = self._cell_log_l(d.real, h, scale).cpu().numpy()

        if self.distance_marginalization:
            # bilby's grid of distances and prior; the template scales as 1 / distance
            grid = torch.as_tensor(self.likelihood._distance_array, device=dev)
            with np.errstate(divide='ignore'):
                log_prior = torch.as_tensor(np.log(self.likelihood.distance_prior_array), device=dev)
            r = torch.as_tensor(p['luminosity_distance'], device=dev)[:, None] / grid  # (n, D)
            idx = _categorical(dh.sum(0).real[:, None] * r - hh.sum(0)[:, None] * r * r / 2 + log_prior, rng)
            spacing = float(grid[1] - grid[0])
            distance = self.likelihood._distance_array[idx] + (rng.random(n) - 0.5) * spacing
            distance = np.clip(distance, grid[0].item(), grid[-1].item())
            ratio = torch.as_tensor(p['luminosity_distance'] / distance, device=dev)
            dh, hh = dh * ratio, hh * ratio ** 2
            out['luminosity_distance'] = distance

        for (ifo, _), d, h in zip(signals, dh, hh):
            out[f"{ifo['name']}_matched_filter_snr"] = (d / h.sqrt()).cpu().numpy()
            out[f"{ifo['name']}_optimal_snr"] = h.sqrt().cpu().numpy()
        return out


