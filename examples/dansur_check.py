"""
bilby_batched.selfcheck with DANSur_HM: the batched likelihood with dansur_modes against bilby's
GravitationalWaveTransient with DANSur's bilby source model, dansur_binary_black_hole.
This also checks that DANSur's two template paths (bilby_source.model_gen_func and
batched_waveform.dansur_modes) place the templates identically.

    python examples/dansur_check.py [cpu|cuda] [--hybridize]

--hybridize turns on DANSur's IMRPhenomT(HM) inspiral continuation in both paths. Needs DANSur_HM
(https://github.com/osvaldogramaxo/DANSur_HM) with dansur.batched_waveform.
"""
import sys

import torch
from dansur.batched_waveform import dansur_modes
from dansur.bilby_source import _default_model, dansur_binary_black_hole
from dansur.surrogate import DANSur

from bilby_batched.selfcheck import run

device = next((a for a in sys.argv[1:] if not a.startswith('--')), 'cpu')
hybridize = '--hybridize' in sys.argv
_default_model().hybridize = hybridize  # the bilby source model's own DANSur instance
model = DANSur(device=device, hybridize=hybridize)
# The float32 network rounds differently for different batch sizes (relative ~1e-5 on some CPU
# builds, enough to move log L of poor templates by ~0.1), so on CPU evaluate it one row at a
# time: the comparisons then test everything else to round-off
if device == 'cpu':
    network = model._sur_dimless

    def one_row_at_a_time(x):
        unique, inverse = torch.unique(x, dim=0, return_inverse=True)
        return torch.cat([network(unique[i:i + 1]) for i in range(len(unique))])[inverse]
    model._sur_dimless = one_row_at_a_time
run(dansur_binary_black_hole, dansur_modes(model), device=device, tol=1e-8 if device == 'cpu' else 1e-3)
