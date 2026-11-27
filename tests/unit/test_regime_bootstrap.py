"""regime_bootstrap (hand-built models, no hmmlearn needed) and the simulator's
fallback from regime-aware to stationary resampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import velox.app.simulation as simulation
from velox.app.simulation import SimulationRequest, run_simulation
from velox.ingest import load_trades
from velox.presets import load_preset
from velox.sim.regime import InsufficientData, RegimeModel
from velox.sim.resample import regime_bootstrap

FIX = Path(__file__).parent.parent / "fixtures"


def _model(states, transmat) -> RegimeModel:
    states = np.asarray(states)
    transmat = np.asarray(transmat, dtype=float)
    n = transmat.shape[0]
    return RegimeModel(n_states=n, states=states, means=np.arange(n, dtype=float),
                       transmat=transmat, start_prob=np.full(n, 1 / n), log_likelihood=0.0)


# historical days 0-3 are regime 0, days 4-9 regime 1
LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])


def _regimes(idx):
    return LABELS[idx]


def test_shape_bounds_and_determinism():
    m = _model(LABELS, [[0.9, 0.1], [0.2, 0.8]])
    a = regime_bootstrap(m, 50, 30, rng=np.random.default_rng(1))
    b = regime_bootstrap(m, 50, 30, rng=np.random.default_rng(1))
    assert a.shape == (50, 30) and a.dtype == np.int64
    assert a.min() >= 0 and a.max() < len(LABELS)
    np.testing.assert_array_equal(a, b)


def test_absorbing_regimes_keep_every_path_in_its_starting_regime():
    m = _model(LABELS, np.eye(2))
    r = _regimes(regime_bootstrap(m, 400, 25, rng=np.random.default_rng(2)))
    assert (r == r[:, :1]).all()
    # paths start in proportion to how often each regime occurred historically (4 : 6)
    assert r[:, 0].mean() == pytest.approx(0.6, abs=0.07)


def test_switching_regimes_alternate_every_day():
    m = _model(LABELS, [[0.0, 1.0], [1.0, 0.0]])
    r = _regimes(regime_bootstrap(m, 100, 20, rng=np.random.default_rng(3)))
    assert (np.diff(r, axis=1) != 0).all()


def test_transition_frequencies_match_the_matrix():
    T = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
    labels = np.array([0, 0, 1, 1, 1, 2, 2, 0, 1, 2])
    m = _model(labels, T)
    r = labels[regime_bootstrap(m, 4000, 40, rng=np.random.default_rng(4))]
    counts = np.zeros((3, 3))
    np.add.at(counts, (r[:, :-1].ravel(), r[:, 1:].ravel()), 1)
    np.testing.assert_allclose(counts / counts.sum(axis=1, keepdims=True), T, atol=0.01)


def test_days_are_drawn_uniformly_within_their_regime():
    m = _model(LABELS, [[0.5, 0.5], [0.5, 0.5]])
    idx = regime_bootstrap(m, 4000, 20, rng=np.random.default_rng(5))
    freq = np.bincount(idx.ravel(), minlength=len(LABELS)) / idx.size
    # regime 0 (4 days) and regime 1 (6 days) each get half the draws, split evenly
    np.testing.assert_allclose(freq[:4], 0.5 / 4, atol=0.005)
    np.testing.assert_allclose(freq[4:], 0.5 / 6, atol=0.005)


def test_a_regime_without_days_is_rejected():
    m = _model(np.zeros(10, dtype=int), [[0.5, 0.5], [0.5, 0.5]])
    with pytest.raises(ValueError, match="no historical days"):
        regime_bootstrap(m, 10, 5, rng=np.random.default_rng(0))


# ─── fallback inside run_simulation ──────────────────────────────────────────

REQ = dict(challenge_fee=49, n_paths=200, seed=5, k_min=0.5, k_max=1.5, k_step=0.5,
           haircuts=[0.5], max_eval_days=30, funded_days=10, n_samples=0)


@pytest.mark.parametrize("error", [InsufficientData("too few days"),
                                   ImportError("needs velox[regime]")])
def test_regime_falls_back_to_the_stationary_bootstrap(monkeypatch, error):
    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(simulation, "fit_regimes", fail)
    log = load_trades(FIX / "futures_journal.csv", timezone="America/Chicago")
    spec = load_preset("topstep-50k")
    got = run_simulation(log, spec, SimulationRequest(**REQ, resampler="regime"))
    want = run_simulation(log, spec, SimulationRequest(**REQ, resampler="stationary"))
    assert got.config.resampler == "stationary"
    assert any("Regime-aware resampling unavailable" in w and str(error) in w
               for w in got.warnings)
    # the fallback consumes the same random stream, so it IS the stationary run
    assert got.grid == want.grid


def test_regime_resampler_runs_on_enough_history():
    pytest.importorskip("hmmlearn")
    log = load_trades(FIX / "futures_journal.csv", timezone="America/Chicago")  # 90 days
    r = run_simulation(log, load_preset("topstep-50k"),
                       SimulationRequest(**REQ, resampler="regime"))
    assert r.config.resampler == "regime"
    assert not any("Regime-aware" in w for w in r.warnings)
