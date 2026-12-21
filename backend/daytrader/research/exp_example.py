"""Template for a research track's experiments. Copy to exp_<track>.py (e.g. exp_r1.py).

from datetime import date
from ..strategies import VWAPReversion
from ..strategies.vwap_reversion import VWAPParams
from .experiments import Experiment, register

register(Experiment(
    "r1-example",
    "Hypothesis: ... (write it BEFORE running)",
    strategies=lambda: [VWAPReversion(VWAPParams(min_stretch_atr=4.0))],
))
"""
