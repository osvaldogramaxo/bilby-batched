"""
CPU reference likelihood for the thesis comparison: bilby's GravitationalWaveTransient, evaluated one point at a time
in numpy, marginalised over arrival time, luminosity distance and, exactly for aligned-spin higher-mode models, the
orbital phase. It is independent of bilby_batched's implementation and uses bilby's own pieces wherever possible:
the detector response (get_detector_response), the time-marginalisation FFT, grid and time prior, and the
distance-marginalisation lookup table (distance_marginalized_likelihood). For reconstruction it draws the phase
itself, then calls bilby's own time and distance draws at that phase.

Adapted from octavio_sequoia/parameter_estimation_pipeline/hm_phase_likelihood.py (time + exact orbital phase),
adding distance marginalisation, a refined time grid and the phase reconstruction.

Orbital phase: for aligned spins h+ - i hx = sum_m H_m exp(-i m phi). Grouping +-k, the polarisations are
    h+ = sum_k cos(k phi) Re(H_k + H_-k) + sin(k phi) Im(H_k - H_-k),
    hx = sum_k -cos(k phi) Im(H_k + H_-k) + sin(k phi) Re(H_k - H_-k),
so with basis waveforms e_j (cos and sin parts per k), <d|h>(phi, t) = w(phi) . Z(t) and <h|h>(phi) = w G w^T.
The phase integral uses the trapezoid rule on n_phi points (exponentially convergent for a periodic integrand).
Time: bilby's grid (spacing 2 / fs), refined by `time_upsampling` sub-step offsets: the template is shifted
by o = u dt / U through exp(-2 pi i f o) and the FFT repeated; time u pairs with bilby's _times + o.
Cells whose upper bound max(<d|h>, 0)^2 / (2 <h|h>) + log w_t lies more than `prune` below the value at the best
cell are skipped (each would add < exp(-prune)).
"""
import numpy as np
from bilby.core.utils import nfft
from bilby.gw.likelihood import GravitationalWaveTransient
from scipy.special import logsumexp


class HMOrbitalPhaseLikelihood(GravitationalWaveTransient):
    """
    mode_groups(times, parameters) -> {m: H_m} (complex numpy arrays on `times`), with
    h+ - i hx = sum_m H_m exp(-i m phi) and the merger at times[0], for the converted parameters of one point.
    phase_points_per_snr: n_phi = 2^ceil(log2(this * SNR)), clipped to [128, 8192].
    time_upsampling: 'auto' (2^ceil(log2(SNR)), up to 64) or an int; 1 is bilby's grid.
    'phase' is fixed to 0 in `priors` (it is marginalised); time and distance are fixed by bilby as usual.
    """

    def __init__(self, interferometers, waveform_generator, priors, mode_groups, phase_points_per_snr=32,
                 time_upsampling='auto', prune=40.0):
        priors['phase'] = 0.0
        super().__init__(interferometers, waveform_generator, priors=priors, time_marginalization=True,
                         distance_marginalization=True, phase_marginalization=False, jitter_time=False)
        self._marginalized_parameters.append('phase')  # so bilby's conversion keeps the reconstructed phase
        self.mode_groups = mode_groups
        self.phase_points_per_snr = phase_points_per_snr
        self.time_upsampling = time_upsampling
        self.prune = prune

    def _point(self, parameters):
        return dict(self.parameters if parameters is None else parameters)

    def _basis(self, parameters):
        """Frequency-domain basis polarisations {plus, cross} and their (kind, k) phase weights."""
        wg = self.waveform_generator
        converted, _ = wg.parameter_conversion(dict(parameters))
        Hp, Hn = {}, {}
        for m, h in self.mode_groups(wg.time_array, converted).items():
            (Hp if m >= 0 else Hn)[abs(m)] = np.asarray(h, dtype=complex)
        comps, kinds = [], []
        for k in sorted(set(Hp) | set(Hn)):
            hp, hn = Hp.get(k, 0), Hn.get(k, 0)
            S, D = hp + hn, hp - hn
            for kind, plus, cross in (('cos', S.real, -S.imag), ('sin', D.imag, D.real)):
                if k == 0 and kind == 'sin':
                    continue
                A, _ = nfft(np.ascontiguousarray(plus), wg.sampling_frequency)
                B, _ = nfft(np.ascontiguousarray(cross), wg.sampling_frequency)
                comps.append({'plus': A, 'cross': B})
                kinds.append((kind, k))
        return comps, kinds

    @staticmethod
    def _weights(kinds, phi):
        phi = np.atleast_1d(phi)
        return np.stack([np.cos(k * phi) if kind == 'cos' else np.sin(k * phi) for kind, k in kinds], -1)

    def _grids(self, parameters, phi=None):
        """log L marginalised over time and distance, at each phase of the grid (or at the given phases)."""
        comps, kinds = self._basis(parameters)
        parameters = dict(parameters)
        parameters.update(self.get_sky_frame_parameters(parameters))
        norm = 4 / self.waveform_generator.duration
        prior, dt = self.priors['geocent_time'], self._delta_tc
        tmask = (self._times >= prior.minimum - dt) & (self._times <= prior.maximum)
        J = len(comps)
        G = np.zeros((J, J))
        integrands = []
        for ifo in self.interferometers:
            E = np.array([self._compute_full_waveform(c, ifo, parameters=parameters) for c in comps])  # (J, F)
            mask, psd = ifo.frequency_mask, ifo.power_spectral_density_array
            Em = E[:, mask] / np.sqrt(psd[mask])
            G += norm * (Em.conj() @ Em.T).real
            integrands.append(E[:, :-1] * ifo.frequency_domain_strain.conjugate()[:-1] / psd[:-1])
        f = self.interferometers[0].frequency_array[:-1]

        def Z_at(offset):  # Re <e_j|d> for the template shifted by offset, on bilby's grid: (J, T)
            shift = 1.0 if offset == 0 else np.exp(-2j * np.pi * offset * f)
            return sum((norm * np.fft.fft(P * shift, axis=1)).real[:, tmask] for P in integrands)

        Z0 = Z_at(0.0)
        W64 = self._weights(kinds, np.linspace(0, 2 * np.pi, 64, endpoint=False))
        hh64 = np.einsum('pj,jk,pk->p', W64, G, W64).clip(1e-300)
        snr = max(float(((W64 @ Z0) / np.sqrt(hh64)[:, None]).max()), 1.0)
        if self.time_upsampling == 'auto':
            U = int(min(64, 2 ** np.ceil(np.log2(snr))))
        else:
            U = int(self.time_upsampling)
        offsets = np.arange(U) * dt / U
        Z = np.stack([Z0] + [Z_at(o) for o in offsets[1:]], -1).reshape(J, -1)  # (J, T U), ordered (t, offset)
        times = (self._times[tmask][:, None] + offsets[None, :]).ravel()
        with np.errstate(divide='ignore'):
            log_w = np.log(prior.prob(times) * dt / U)

        if phi is None:
            n_phi = int(np.clip(2 ** np.ceil(np.log2(self.phase_points_per_snr * snr)), 128, 8192))
            phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
        W = self._weights(kinds, phi)
        hh = np.einsum('pj,jk,pk->p', W, G, W)  # (n_phi,)
        dh = W @ Z  # (n_phi, T U)
        bound = np.maximum(dh, 0) ** 2 / (2 * hh[:, None]) + log_w[None, :]
        i, t = np.unravel_index(np.argmax(bound), bound.shape)
        floor = float(np.ravel(self.distance_marginalized_likelihood(dh[i:i + 1, t], hh[i:i + 1], parameters=parameters))[0]) + log_w[t]
        keep = bound >= floor - self.prune
        cells = np.full(dh.shape, -np.inf)
        cells[keep] = np.ravel(self.distance_marginalized_likelihood(
            dh[keep], np.broadcast_to(hh[:, None], dh.shape)[keep], parameters=parameters)) + \
            np.broadcast_to(log_w[None, :], dh.shape)[keep]
        return phi, logsumexp(cells, axis=1), dict(snr=snr, U=U, n_phi=len(phi), kept=int(keep.sum()))

    def log_likelihood_ratio(self, parameters=None):
        phi, log_l, _ = self._grids(self._point(parameters))
        return float(logsumexp(log_l) - np.log(len(phi)))

    def log_likelihood_ratio_at_phase(self, phase, parameters=None):
        """Marginalised over time and distance only, at the given phase(s): for checks against bilby."""
        return self._grids(self._point(parameters), phi=np.atleast_1d(phase))[1]

    def generate_posterior_sample_from_marginalized_likelihood(self, parameters=None):
        """Draw the orbital phase from its conditional posterior (marginalised over time and distance), then let
        bilby draw time and distance at that phase."""
        parameters = self._point(parameters)
        phi, log_l, _ = self._grids(parameters)
        p = np.exp(log_l - log_l.max())
        rng = np.random.default_rng()
        j = rng.choice(len(phi), p=p / p.sum())
        parameters['phase'] = float(np.mod(phi[j] + (rng.random() - 0.5) * 2 * np.pi / len(phi), 2 * np.pi))
        return super().generate_posterior_sample_from_marginalized_likelihood(parameters=parameters)


def dansur_mode_groups(model):
    """mode_groups for DANSur through dansur.batched_waveform.dansur_modes (one point, on the model's device)."""
    from dansur.batched_waveform import dansur_modes
    waveform = dansur_modes(model)
    keys = ['mass_1', 'mass_2', 'chi_1', 'chi_2', 'luminosity_distance', 'theta_jn']

    def mode_groups(times, parameters):
        p = {k: np.atleast_1d(np.asarray(parameters[k], dtype=float)) for k in keys}
        return {m: h[0].cpu().numpy() for m, h in waveform(p, times).items()}
    return mode_groups
