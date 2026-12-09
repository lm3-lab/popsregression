"""Tests of the joint (multi-output) ellipsoid posterior."""

import numpy as np
import pytest
from scipy.integrate import dblquad

from popsregression import POPSEllipseRegression, POPSRegression
from popsregression._ellipse import _EllipsoidPosterior
from popsregression._joint_ellipse import (
    _JointEllipsoidPosterior,
    joint_ball_constants,
    joint_pops_hypercube,
)
from popsregression._projected_ball import ball_constants

FAST = dict(rho_schedule=(1e-1, 1e-2, 1e-3), max_iter=300, tol=1e-9)


def _data(n=60, n_features=3, n_targets=2, seed=0):
    """Misspecified multi-output data with correlated residuals."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-1, 1, size=(n, n_features))
    K = rng.randn(n_targets, n_features)
    common = np.sin(3 * X[:, 0])
    Y = X @ K.T + 0.3 * common[:, None] * np.linspace(1.0, -0.5, n_targets)
    Y[:, -1] += 0.05 * np.cos(5 * X[:, 1])
    return X, Y


def test_ball_constants_reduce_to_scalar():
    for P in (2, 5, 40):
        assert np.allclose(joint_ball_constants(P, 1), ball_constants(P))


def test_joint_density_is_normalized():
    """The 2-d projected-ball density integrates to one over its support."""
    k, log_c = joint_ball_constants(7, 2)
    V = np.array([[2.0, 0.6], [0.6, 0.5]])
    L = np.linalg.cholesky(V)
    det = np.linalg.det(V)

    def density(t2, t1):
        w = np.linalg.solve(L, [t1, t2])
        q = 1.0 - w @ w
        return np.exp(log_c) / np.sqrt(det) * q**k if q > 0 else 0.0

    a1, a2 = np.sqrt(V[0, 0]), np.sqrt(V[1, 1])
    total = dblquad(density, -a1, a1, -a2, a2, epsabs=1e-7)[0]
    assert abs(total - 1.0) < 1e-5


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_single_output_matches_scalar_engine(fit_intercept):
    """With one output the joint engine is the scalar ellipsoid engine."""
    X, Y = _data(n_targets=1)
    y = Y[:, 0]
    opts = dict(rank=4, fit_intercept=fit_intercept, random_state=3, **FAST)
    scalar = _EllipsoidPosterior(**opts).fit(X, y)
    joint = _JointEllipsoidPosterior(**opts).fit(X, Y)
    assert joint._ball_dim == scalar._projection_dim
    assert np.allclose(joint.coef_[0], scalar.coef_, rtol=1e-8, atol=1e-10)
    assert np.allclose(joint.objective_, scalar.objective_, rtol=1e-5, atol=1e-7)
    Xt = np.random.RandomState(9).uniform(-1.2, 1.2, size=(25, X.shape[1]))
    _, V = joint.pushforward(Xt)
    v_scalar = scalar._squared_widths(*scalar._whitened_design(Xt)) + scalar.delta**2
    assert np.allclose(V[:, 0, 0], v_scalar, rtol=1e-4)


def test_joint_hypercube_stacks_per_output_corrections():
    X, Y = _data(n_targets=3)
    cube = joint_pops_hypercube(X, Y, np.ones(X.shape[0]))
    stacked = []
    for j in range(Y.shape[1]):
        pops = POPSRegression().fit(X, Y[:, j])
        assert np.allclose(cube["coef"][j], pops.coef_, rtol=1e-8)
        stacked.append(pops.pointwise_corrections_)
    stacked = np.hstack(stacked)
    regenerated = np.hstack(
        [cube["scales"][:, j, None] * (X @ cube["maps"][j]) for j in range(Y.shape[1])]
    )
    assert np.allclose(regenerated, stacked, rtol=1e-7, atol=1e-12)
    # Every selected stacked correction lies inside the joint box.
    projected = stacked[cube["selected"]] @ cube["support"]
    assert np.all(projected >= cube["low"] - 1e-10)
    assert np.all(projected <= cube["high"] + 1e-10)


def test_joint_fit_covers_training_points():
    X, Y = _data(n_targets=3)
    model = POPSEllipseRegression(rank=8, random_state=0, **FAST).fit(X, Y)
    assert model.coverage_fraction_ >= 0.95
    assert model.n_targets_ == 3
    assert model.coef_.shape == (3, X.shape[1])


def test_joint_shapes_and_marginals():
    X, Y = _data(n_targets=2)
    model = POPSEllipseRegression(rank=6, fit_intercept=True, random_state=0, **FAST)
    model.fit(X, Y)
    Xt = X[:7]
    mean, std, hi, lo = model.predict(Xt, return_std=True, return_bounds=True)
    for a in (mean, std, hi, lo):
        assert a.shape == (7, 2)
    cov = model.predict_covariance(Xt)
    assert cov.shape == (7, 2, 2)
    assert np.allclose(np.sqrt(np.diagonal(cov, axis1=1, axis2=2)), std)
    V = model.predict_covariance(Xt, return_shape=True)
    assert np.allclose(np.sqrt(np.diagonal(V, axis1=1, axis2=2)), hi - mean)
    lower, upper = model.predict_interval(Xt, level=0.9)
    assert lower.shape == (7, 2) and np.all(lower < mean) and np.all(mean < upper)
    assert np.all(upper <= hi + 1e-12)
    cdf = model.predict_cdf(Xt, upper)
    assert np.allclose(cdf, 0.95, atol=1e-8)
    assert model.predict_logpdf(Xt, Y[:7]).shape == (7,)
    assert np.all(np.isneginf(model.predict_logpdf(Xt, mean + 10 * (hi - mean))))
    assert np.allclose(model.predict_region_level(Xt, mean), 0.0)
    assert -1.0 < model.score(X, Y) <= 1.0


def test_joint_samples_match_the_pushforward():
    """Parameter draws lie in the support and have the predicted covariance."""
    X, Y = _data(n_targets=2)
    model = POPSEllipseRegression(rank=6, fit_intercept=True, random_state=0, **FAST)
    model.fit(X, Y)
    Xt = X[:5]
    K, offsets = model.sample(20000, random_state=1, return_offset=True)
    assert K.shape == (20000, 2, X.shape[1] + 1)
    assert offsets.shape == (20000, 2)
    outputs = np.einsum("nf,sjf->njs", Xt, K[:, :, :-1])
    outputs = outputs + K[:, :, -1].T[None] + offsets.T[None]
    draws = model.sample_predictions(Xt, 20000, random_state=1)
    assert np.allclose(outputs, draws, rtol=1e-8, atol=1e-10)
    mean = model.predict(Xt)
    V = model.predict_covariance(Xt, return_shape=True)
    for i in range(Xt.shape[0]):
        r = draws[i] - mean[i][:, None]
        m2 = np.einsum("js,jl,ls->s", r, np.linalg.inv(V[i]), r)
        assert m2.max() <= 1.0 + 1e-8
    centered = draws - draws.mean(axis=2, keepdims=True)
    empirical = np.einsum("njs,nls->njl", centered, centered) / draws.shape[2]
    cov = model.predict_covariance(Xt)
    assert np.allclose(empirical, cov, rtol=0.1, atol=0.05 * np.abs(cov).max())


def test_joint_ellipsoid_captures_output_correlation():
    """Perfectly correlated outputs give a (nearly) rank-one joint predictive."""
    X, Y = _data(n_targets=1)
    Y2 = np.hstack([Y, 2.0 * Y])
    model = POPSEllipseRegression(rank=6, delta=1e-6, random_state=0, **FAST)
    model.fit(X, Y2)
    cov = model.predict_covariance(X[:10])
    corr = cov[:, 0, 1] / np.sqrt(cov[:, 0, 0] * cov[:, 1, 1])
    assert np.all(corr > 0.99)


def test_per_output_delta_and_errors():
    X, Y = _data(n_targets=2)
    model = POPSEllipseRegression(delta=np.array([1e-3, 2e-3]), rank=4, **FAST)
    model.fit(X, Y)
    assert np.allclose(model.joint_engine_._delta2, [1e-6, 4e-6])
    with pytest.raises(ValueError):
        POPSEllipseRegression(delta=np.array([1e-3, 0.0]), **FAST).fit(X, Y)
    with pytest.raises(NotImplementedError):
        POPSEllipseRegression(regularization="empirical-bayes").fit(X, Y)
    with pytest.raises(NotImplementedError):
        POPSEllipseRegression(regularization="PAC", y_bounds=(-9, 9)).fit(X, Y)


def test_refit_with_one_output_clears_joint_state():
    X, Y = _data(n_targets=2)
    model = POPSEllipseRegression(rank=4, **FAST).fit(X, Y)
    model.fit(X, Y[:, 0])
    assert not hasattr(model, "n_targets_")
    assert model.predict(X[:3]).shape == (3,)
    with pytest.raises(ValueError):
        model.predict_covariance(X[:3])
