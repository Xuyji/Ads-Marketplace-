"""The real-data code, checked on small made-up data where the answer is known."""
import numpy as np
import pandas as pd
import pytest

from adlab import criteo


def make_trial(n):
    """f0 drives the visit rate; f2 decides who the ad moves. Average effect: 0.05."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(n, 12)), columns=criteo.FEATURES)
    d["treatment"] = (rng.random(n) < .85).astype("int8")
    d["exposure"] = d.treatment * (rng.random(n) < .1 + .5 * (d.f0 > 0))
    p0 = np.where(d.f0 > 0, .25, .05)
    d["visit"] = (rng.random(n) < p0 + d.treatment * .1 * (d.f2 > 0)).astype("int8")
    return d


@pytest.fixture(scope="module")
def trial():
    return make_trial(60_000)


@pytest.fixture(scope="module")
def big():
    return make_trial(800_000)  # only 15% are controls, and the boosted models need enough of them


def test_both_estimates_recover_the_known_effect(trial):
    y, t = trial.visit.to_numpy(dtype="float64"), trial.treatment.to_numpy() == 1
    simple, adjusted = criteo.difference(y, t), criteo.aipw_known_share(trial, y, t)
    for r in (simple, adjusted):
        assert abs(r["estimate"] - .05) < 4 * r["se"]
    assert adjusted["se"] < simple["se"]  # adjustment removes noise, not bias


def test_balance_flags_a_broken_randomization(trial):
    assert criteo.balance(trial, 30_000)["max_abs_smd"] < .05
    broken = trial[(trial.treatment == 1) | (trial.f0 > 0)]
    assert not criteo.balance(broken, 25_000)["intact"]


def test_comparing_exposed_users_is_biased(trial):
    r = criteo.exposure_comparison(trial, "visit")
    assert r["exposed_in_control"] == 0
    assert r["naive_exposed_vs_not"]["ci_lo"] > .06  # true effect 0.05; exposed users visit more anyway


def test_qini_rewards_the_right_order(trial):
    terms = criteo.gain_terms(trial.visit.to_numpy(dtype="float64"), trial.treatment.to_numpy() == 1)

    def area(score):
        return criteo.qini(terms[criteo.order_by(score)], np.ones(len(terms)))

    best = area((trial.f2 > 0).to_numpy(dtype="float64"))
    assert best == pytest.approx(.05 / 4, abs=.004)  # triangle: half the users hold all the gain
    assert area(-(trial.f2 > 0).to_numpy(dtype="float64")) == pytest.approx(-best, abs=.004)
    assert abs(area(np.zeros(len(terms)))) < .004


def test_targeting_prefers_uplift_over_visit_rate(big):
    r = criteo.targeting(big, "visit", draws=40, workers=2)
    assert r["gain_over_simple"]["ci_lo"] > 0
    assert r["share_of_gain"]["uplift model (T-learner)"]["top 50%"] > .75


def test_planted_bias_hurts_the_naive_estimate_most(big):
    errors = criteo.planted_bias(big, .05, n_samples=3, size=200_000, n_model=200_000)
    err = criteo.grade(errors).set_index(["features", "method"]).mean_error.abs()
    seen = err["all 12 features"]
    assert seen["Naive difference"] > .03
    assert seen["AIPW, cross-fitted (DR)"] < seen["Naive difference"] / 5


def test_modelled_share_fixes_uneven_assignment(big):
    """Users with f0 > 0 visit more. Treat them more often and the simple difference is wrong."""
    drop = (big.treatment == 0) & (big.f0 > 0) & (np.random.default_rng(1).random(len(big)) < .4)
    d = big[~drop].reset_index(drop=True)
    y, t = d.visit.to_numpy(dtype="float64"), d.treatment.to_numpy() == 1
    assert criteo.difference(y, t)["ci_lo"] > .06
    assert abs(criteo.imbalance_z(d)["f0"]) > 20
    r = criteo.modelled_share(d, ("visit",))["visit"]
    for who in ("everyone", "treated"):
        assert abs(r[who]["estimate"] - .05) < 4 * r[who]["se"]
    assert r["psi"].mean() == r["everyone"]["estimate"]


def test_holm():
    assert criteo.holm([.04, .01]) == pytest.approx([.04, .02])
