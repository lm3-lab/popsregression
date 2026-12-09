"""
Joint (multi-output) POPS ellipsoid engine.

A linear model with several outputs that share their features,

    y = K x,    K in R^{n_targets x n_features},

has the parameter vector ``theta = vec(K)`` (output-major: entry ``(j, f)``
of ``K`` is entry ``j * n_features + f`` of ``theta``) of dimension ``P =
n_targets * n_features``. The posterior is uniform on one ellipsoid in that
joint space,

    {(theta, a) : (theta - mu)^T B^{-1} (theta - mu) + sum_j a_j^2 / delta_j^2 <= 1},

where ``a`` is an output-offset vector (the width floor). At an input ``x``
the model output is ``A(x) theta + a`` with ``A(x) = I (x) x^T``, of shape
``(n_targets, P)``, so its pushforward is the projection of a uniform ball
of dimension ``P_ball`` (``P + n_targets`` when ``delta > 0``) onto
``n_targets`` dimensions: the multivariate projected-ball density

    p(t) = C / sqrt(det V) * (1 - (t - m)^T V^{-1} (t - m))^k,

with mean ``m = A mu``, shape ``V = A B A^T + diag(delta^2)``,
``k = (P_ball - n_targets) / 2`` and
``C = Gamma(P_ball/2 + 1) / (pi^(n_targets/2) Gamma(k + 1))``.
For one output it is the scalar projected ball of
:mod:`~popsregression._projected_ball`.

The per-datum loss is its smooth-barrier negative log,

    l_i = 0.5 log det V_i - log C - k L_rho(1 - r_i^T V_i^{-1} r_i),

with the vector residual ``r_i = y_i - A_i mu``. The barrier enforces the
joint POPS covering condition ``r_i^T V_i^{-1} r_i < 1``, which holds if and
only if the ellipsoid intersects the pointwise optimal parameter set
``{theta : A_i theta = y_i}`` of training point ``i``: the joint ellipsoid
has to contain a model that fits all outputs of the point at once, which the
product of per-output ellipsoids does not require.

The baseline ``B0`` is the covariance of the joint POPS hypercube: the box,
in the PCA basis, around the stacked per-output pointwise corrections
``vec(Delta_i)`` of every training point, as in the joint POPS hypercube of
the MPC experiments. ``B = B0 + U U^T`` in whitened coordinates, with a
low-rank factor ``U`` of shape ``(P, rank)``; the pushforward shape is formed
per point as ``S0_i + H_i H_i^T + diag(delta^2)`` with ``H_i = A_i U``, so no
dense ``(P, P)`` matrix enters the fit unless ``prior_kl=True``.
"""

# Authors: Thomas D Swinburne <tswin@umich.edu>
#          Danny Perez <danny_perez@lanl.gov>
# SPDX-License-Identifier: BSD-3-Clause

import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import betainc, gammaln

from ._base import (
    BaseEstimator,
    check_is_fitted,
    check_option,
    check_random_state,
    check_sample_weight,
    check_scalar,
    check_X,
)
from ._bayes import as_nan, bayesian_ridge
from ._ellipse import _prior_kl, _whitening
from ._optimize import lbfgs
from ._pops import POPSRegression, _correction_factors, _from_whitened, prior_shape
from ._pops import prior_whitening
from ._projected_ball import jx_smooth_log

# Largest number of array elements a chunked NumPy pass materializes at once.
_CHUNK_ELEMENTS = 2**22


def check_X_Y(X, Y):
    """Validated ``(X, Y)`` with a two-dimensional, finite target matrix."""
    X = check_X(X)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2:
        raise ValueError(f"Y must be two-dimensional, got shape {Y.shape}.")
    if Y.shape[0] != X.shape[0]:
        raise ValueError(
            f"X and Y have inconsistent lengths: {X.shape[0]} and {Y.shape[0]}."
        )
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y contains NaN or infinite values.")
    return X, Y


def joint_ball_constants(ball_dim, n_targets):
    """``(k, log C)`` of the ``n_targets``-dimensional projection of a ball.

    The projection of the uniform distribution on the unit ball of dimension
    ``ball_dim`` onto ``n_targets`` coordinates has density ``C (1 -
    |u|^2)^k`` on the unit ball, with ``k = (ball_dim - n_targets) / 2`` and
    ``C = Gamma(ball_dim/2 + 1) / (pi^(n_targets/2) Gamma(k + 1))``. For
    ``n_targets = 1`` these are the constants of
    :func:`~popsregression._projected_ball.ball_constants`.
    """
    if ball_dim < n_targets:
        raise ValueError(
            f"ball dimension {ball_dim} is smaller than the number of outputs "
            f"{n_targets}."
        )
    k = 0.5 * (ball_dim - n_targets)
    log_c = gammaln(0.5 * ball_dim + 1.0) - 0.5 * n_targets * np.log(np.pi)
    return float(k), float(log_c - gammaln(k + 1.0))


def jx_joint_ball_loss(r, V, rho, k, log_c):
    """Smooth-barrier negative log multivariate projected-ball density.

    ``r`` is the residual vector of one datum, ``V`` its (positive definite)
    pushforward shape matrix.
    """
    L = jnp.linalg.cholesky(V)
    log_det = 2.0 * jnp.sum(jnp.log(jnp.diagonal(L)))
    w = jax.scipy.linalg.solve_triangular(L, r, lower=True)
    return 0.5 * log_det - log_c - k * jx_smooth_log(1.0 - w @ w, rho)


_batched_loss = jax.vmap(jx_joint_ball_loss, in_axes=(0, 0, None, None, None))


def _shapes(Z, S0, U, n_targets, delta2):
    """Pushforward shape matrices ``S0_i + H_i H_i^T + diag(delta^2)``."""
    n_dim = Z.shape[1]
    H = jnp.einsum("nf,jfm->njm", Z, U.reshape(n_targets, n_dim, -1))
    return S0 + jnp.einsum("njm,nlm->njl", H, H) + jnp.diag(delta2)


def _joint_nll(center, U, Z, Y, S0, weights, delta2, rho, k, log_c):
    """Weighted smooth-barrier negative log likelihood of the joint ellipsoid."""
    V = _shapes(Z, S0, U, center.shape[0], delta2)
    return weights @ _batched_loss(Y - Z @ center.T, V, rho, k, log_c)


@partial(jax.jit, static_argnames=("optimize_center",))
def _fit_joint_ellipsoid(
    center,
    U,
    Z,
    Y,
    S0,
    weights,
    delta2,
    rhos,
    k,
    log_c,
    tol,
    max_iter,
    optimize_center,
    prior=None,
    factor_transform=None,
):
    """Continuation L-BFGS over the barrier schedule ``rhos``.

    ``center`` has shape ``(n_targets, n_dim)`` and ``U`` shape ``(P,
    rank)``. ``prior`` is ``None`` or the arguments ``(precision, B0,
    scale)`` of :func:`~popsregression._ellipse._prior_kl`.
    """
    n_center = center.size
    shape = center.shape
    n_param, rank = U.shape
    x0 = jnp.concatenate([center.ravel(), U.ravel()]) if optimize_center else U.ravel()

    def split(x):
        factor = x[-n_param * rank :].reshape(n_param, rank)
        if factor_transform is not None:
            factor = factor_transform @ factor
        c = x[:n_center].reshape(shape) if optimize_center else center
        return c, factor

    def stage(x, rho):
        def loss(x):
            c, factor = split(x)
            value = _joint_nll(c, factor, Z, Y, S0, weights, delta2, rho, k, log_c)
            if prior is not None:
                value = value + _prior_kl(factor, *prior)
            return value

        x, value, n_iter = lbfgs(jax.value_and_grad(loss), x, max_iter=max_iter, tol=tol)
        return x, (value, n_iter)

    x, (values, n_iter) = jax.lax.scan(stage, x0, rhos)
    center, U = split(x)
    return center, U, values[-1], n_iter


@jax.jit
def _pushforward(Z, S0, center, U, delta2, y_offset):
    """Pushforward means ``(n, n_targets)`` and shapes ``(n, n_targets, n_targets)``."""
    return Z @ center.T + y_offset, _shapes(Z, S0, U, center.shape[0], delta2)


@jax.jit
def _mahalanobis(R, V):
    """``r_i^T V_i^{-1} r_i`` and ``log det V_i`` of a batch."""
    L = jnp.linalg.cholesky(V)
    W = jax.scipy.linalg.solve_triangular(L, R[..., None], lower=True)[..., 0]
    return jnp.sum(W * W, axis=-1), 2.0 * jnp.sum(
        jnp.log(jnp.diagonal(L, axis1=-2, axis2=-1)), axis=-1
    )


def _row_chunks(n_rows, elements_per_row):
    """Consecutive row slices holding at most ``_CHUNK_ELEMENTS`` elements."""
    size = max(1, _CHUNK_ELEMENTS // max(1, int(elements_per_row)))
    for start in range(0, n_rows, size):
        yield slice(start, min(start + size, n_rows))


def joint_pops_hypercube(design, Y, weights, prior_precision=None, n_features=None):
    """Joint POPS hypercube of the stacked per-output pointwise corrections.

    Every output ``j`` is fitted exactly as :class:`POPSRegression` fits it
    (its own Bayesian ridge evidence fit, leverage-regularized pointwise
    corrections ``d_ij``). The corrections of all outputs of training point
    ``i`` are stacked into ``vec(Delta_i) = (d_i1, ..., d_in)`` (output
    major): the move of the whole parameter matrix after which the model fits
    every output of point ``i``. One box is fitted to these vectors with the
    selection rule, eigenvalue threshold and bounds of
    :class:`POPSRegression`. The stacked matrix is never formed: the
    corrections are regenerated chunk by chunk from ``d_ij = s_ij Q_j^T
    x_i``.

    Parameters
    ----------
    design : ndarray of shape (n_samples, n_design)
        Design, intercept column included if any.
    Y : ndarray of shape (n_samples, n_targets)
        Targets.
    weights : ndarray of shape (n_samples,)
        Sample weights.
    prior_precision : array-like, default=None
        Prior shape of the Bayesian ridge fits (see :class:`POPSRegression`).
    n_features : int, default=None
        Number of feature columns of ``design`` (without the intercept);
        ``None`` means all columns.

    Returns
    -------
    dict
        ``coef`` (n_targets, n_design), ``lambdas`` (n_targets,) the prior
        scales of the fits, ``support`` (P, n_modes) and ``low``, ``high``
        (n_modes,) of the box, ``selected`` (n_samples,) and the per-output
        ``scales`` (n_samples, n_targets) and ``maps`` (n_targets, n_design,
        n_design) that regenerate the corrections.
    """
    n_samples, n_design = design.shape
    n_targets = Y.shape[1]
    n_features = n_design if n_features is None else n_features
    pops = POPSRegression(prior_precision=prior_precision)
    threshold = float(pops._validate())
    hyper = jnp.array([pops.alpha_1, pops.alpha_2, pops.lambda_1, pops.lambda_2])
    T = prior_whitening(prior_precision, n_design, n_features)
    Xw = design if T is None else (design * T if T.ndim == 1 else design @ T)

    coef = np.empty((n_targets, n_design))
    lambdas = np.empty(n_targets)
    scales = np.empty((n_samples, n_targets))
    maps = np.empty((n_targets, n_design, n_design))
    active = weights > 0
    for j in range(n_targets):
        fit = bayesian_ridge(
            Xw,
            Y[:, j],
            weights,
            as_nan(pops.alpha_init),
            as_nan(pops.lambda_init),
            hyper,
            float(pops.tol),
            int(pops.max_iter),
        )
        # The scale s_ij of the correction d_ij = s_ij Q_j^T x_i, exactly as
        # in :class:`POPSRegression`.
        _, _, scale, _ = _correction_factors(
            Xw, Y[:, j : j + 1], weights, fit, float(pops.leverage_regularization)
        )
        scales[:, j] = np.asarray(scale)[:, 0]
        inverse_gram = 1.0 / (np.asarray(fit.S) ** 2 + float(fit.lam) / float(fit.alpha))
        TV = _from_whitened(T, np.asarray(fit.V))
        maps[j] = (TV * inverse_gram) @ TV.T
        coef[j] = _from_whitened(T, np.asarray(fit.coef)[:, None])[:, 0]
        lambdas[j] = float(fit.lam)

    def stacked(rows):
        """Stacked corrections ``vec(Delta_i)`` of a row slice."""
        X_rows = design[rows]
        return np.concatenate(
            [scales[rows, j, None] * (X_rows @ maps[j]) for j in range(n_targets)],
            axis=1,
        )

    n_param = n_targets * n_design
    norm2 = np.empty(n_samples)
    for rows in _row_chunks(n_samples, n_param):
        block = stacked(rows)
        norm2[rows] = np.einsum("ij,ij->i", block, block)
    mean_norm2 = norm2[active].mean()
    keep = active & (norm2 >= threshold**2 * mean_norm2)
    if not np.any(keep):
        keep = active

    gram = np.zeros((n_param, n_param))
    for rows in _row_chunks(n_samples, n_param):
        block = stacked(rows)[keep[rows]]
        gram += block.T @ block
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    modes = eigenvalues > pops.mode_threshold * eigenvalues.max()
    support = eigenvectors[:, modes]
    low = np.full(support.shape[1], np.inf)
    high = np.full(support.shape[1], -np.inf)
    for rows in _row_chunks(n_samples, n_param):
        projected = stacked(rows)[keep[rows]] @ support
        if projected.shape[0]:
            np.minimum(low, projected.min(axis=0), out=low)
            np.maximum(high, projected.max(axis=0), out=high)
    return {
        "coef": coef,
        "lambdas": lambdas,
        "support": support,
        "low": low,
        "high": high,
        "selected": keep,
        "scales": scales,
        "maps": maps,
    }


class _JointEllipsoidPosterior(BaseEstimator):
    """Uniform joint-ellipsoid POPS posterior of a multi-output linear model.

    Internal engine of ``POPSEllipseRegression`` for a target matrix ``Y`` of
    shape ``(n_samples, n_targets)``; see the module docstring for the model
    and the loss. The parameters have the meaning of those of
    :class:`~popsregression._ellipse._EllipsoidPosterior`, with two
    differences: ``delta`` may be a scalar or one positive radius per output
    (the output-offset ellipsoid is ``sum_j a_j^2 / delta_j^2 <= 1``), and
    the empirical-Bayes layer is not available.

    Attributes
    ----------
    coef_ : ndarray of shape (n_targets, n_features)
        Ellipsoid center ``mu`` as a coefficient matrix ``K``.
    intercept_ : ndarray of shape (n_targets,)
    center_whitened_ : ndarray of shape (n_targets, n_dim)
    U_ : ndarray of shape (n_targets * n_dim, rank_)
        Low-rank factor in whitened, output-major coordinates.
    objective_ : float
        Final mean weighted per-datum loss.
    coverage_fraction_ : float
        Fraction of training points with ``r_i^T V_i^{-1} r_i < 1``.
    n_iter_, stage_iterations_, rank_, prior_kl_ :
        As for the scalar engine.
    hypercube_ : dict
        The joint POPS hypercube of the baseline (``baseline='pops'``).
    """

    def __init__(
        self,
        *,
        rank=32,
        delta=1e-3,
        baseline="pops",
        baseline_ridge=1e-6,
        whiten_ridge=1e-8,
        mode_threshold=1e-8,
        rho_schedule=(1e-1, 1e-2, 1e-3, 1e-4),
        tol=1e-8,
        max_iter=500,
        fit_intercept=False,
        prior_precision=None,
        prior_kl=False,
        weights=None,
        optimize_center=False,
        random_state=None,
    ):
        self.rank = rank
        self.delta = delta
        self.baseline = baseline
        self.baseline_ridge = baseline_ridge
        self.whiten_ridge = whiten_ridge
        self.mode_threshold = mode_threshold
        self.rho_schedule = rho_schedule
        self.tol = tol
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept
        self.prior_precision = prior_precision
        self.prior_kl = prior_kl
        self.weights = weights
        self.optimize_center = optimize_center
        self.random_state = random_state

    def _validate(self, n_targets):
        check_scalar("rank", self.rank, low=1)
        check_option("baseline", self.baseline, {"pops", "ridge", "zero"})
        check_scalar("baseline_ridge", self.baseline_ridge, low=0.0)
        check_scalar("whiten_ridge", self.whiten_ridge, low=0.0, low_open=True)
        check_scalar("mode_threshold", self.mode_threshold, low=0.0, low_open=True)
        check_scalar("tol", self.tol, low=0.0, low_open=True)
        check_scalar("max_iter", self.max_iter, low=1)
        if self.prior_precision is not None and self.baseline != "pops":
            raise ValueError("prior_precision requires baseline='pops'.")
        if self.prior_kl and self.baseline != "pops":
            raise ValueError("prior_kl requires baseline='pops'.")
        delta = np.asarray(self.delta, dtype=float)
        if delta.ndim == 0:
            check_scalar("delta", float(delta), low=0.0)
            delta = np.full(n_targets, float(delta))
        elif delta.shape != (n_targets,) or not np.all(delta > 0):
            raise ValueError(
                "delta must be a non-negative scalar or a vector of "
                f"{n_targets} positive radii, got {self.delta!r}."
            )
        rho_schedule = np.atleast_1d(np.asarray(self.rho_schedule, dtype=float))
        if rho_schedule.ndim != 1 or rho_schedule.size == 0:
            raise ValueError("rho_schedule must be a non-empty 1d sequence.")
        if np.any(rho_schedule <= 0):
            raise ValueError("rho_schedule entries must be positive.")
        if not np.any(delta > 0) and rho_schedule.min() <= 1e-8:
            warnings.warn(
                (
                    "delta=0 with rho_schedule reaching ~0 can make the "
                    "log-barrier diverge on exactly-covered points; use a "
                    "positive delta or a larger final rho."
                ),
                UserWarning,
            )
        return rho_schedule, delta

    def fit(self, X, Y):
        """Fit the joint ellipsoid by continuation L-BFGS.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        Y : array-like of shape (n_samples, n_targets)

        Returns
        -------
        self : object
        """
        X, Y = check_X_Y(X, Y)
        n_samples, self.n_features_in_ = X.shape
        self.n_targets_ = n_targets = Y.shape[1]
        rho_schedule, delta = self._validate(n_targets)
        sample_weight = check_sample_weight(self.weights, n_samples)
        rng = check_random_state(0 if self.random_state is None else self.random_state)

        self._with_intercept = bool(self.fit_intercept)
        if self._with_intercept:
            self._x_offset = X.mean(axis=0)
            self._y_offset = Y.mean(axis=0)
        else:
            self._x_offset = np.zeros(X.shape[1])
            self._y_offset = np.zeros(n_targets)
        Xc = X - self._x_offset
        Yc = Y - self._y_offset
        W, sqrt_G = _whitening(Xc, float(self.whiten_ridge), float(self.mode_threshold))
        self._whiten_W, self._sqrt_G = np.asarray(W), np.asarray(sqrt_G)

        _, Z = self._whitened_design(X)
        n_dim = Z.shape[1]
        self._n_dim = n_dim
        self._n_param = n_param = n_targets * n_dim
        self._delta2 = delta**2
        self._ball_dim = n_param + n_targets * int(np.any(delta > 0))
        self.rank_ = rank = min(int(self.rank), n_param)

        S0, center = self._setup_baseline(Xc, Yc, Z, sample_weight)
        U0 = 1e-3 * rng.randn(n_param * rank).reshape(n_param, rank)
        prior = self._shape_prior() if self.prior_kl else None
        factor_transform = None
        if prior is not None:
            evals, evecs = np.linalg.eigh(prior[0])
            evals = np.maximum(evals, np.finfo(float).tiny)
            factor_transform = evecs * np.sqrt(prior[2] / evals)
            U0 = np.eye(n_param, rank)
        k, log_c = joint_ball_constants(self._ball_dim, n_targets)
        data = (jnp.asarray(Z), Yc, jnp.asarray(S0), sample_weight, self._delta2)
        center, U, value, stage_iterations = _fit_joint_ellipsoid(
            center,
            U0,
            *data,
            rho_schedule,
            k,
            log_c,
            float(self.tol),
            int(self.max_iter),
            optimize_center=bool(self.optimize_center),
            prior=prior,
            factor_transform=factor_transform,
        )
        self.prior_kl_ = None
        if prior is not None:
            self.prior_kl_ = float(_prior_kl(U, *prior))
            value = float(value) - self.prior_kl_

        self.center_whitened_ = np.asarray(center)
        self.U_ = np.asarray(U)
        self.stage_iterations_ = np.asarray(stage_iterations)
        self.n_iter_ = int(self.stage_iterations_.sum())
        self.coef_, self.intercept_ = self._to_original(self.center_whitened_)
        self.objective_ = float(value) / n_samples

        inside = np.empty(n_samples, dtype=bool)
        for rows in _row_chunks(n_samples, n_targets * (n_targets + rank)):
            mean, V = _pushforward(
                Z[rows], S0[rows], center, U, self._delta2, np.zeros(n_targets)
            )
            m2, _ = _mahalanobis(Yc[rows] - mean, V)
            inside[rows] = np.asarray(m2) < 1.0
        self.coverage_fraction_ = float(inside.mean())
        return self

    # ------------------------------------------------------------------
    # baseline
    # ------------------------------------------------------------------

    def _design_matrix(self, Xc):
        if self._with_intercept:
            return np.hstack([Xc, np.ones((Xc.shape[0], 1))])
        return Xc

    def _setup_baseline(self, Xc, Yc, Z, sample_weight):
        """Baseline shape matrices ``S0_i`` and the whitened warm-start center."""
        self._baseline_factor = None
        n_targets = Yc.shape[1]
        if self.baseline == "pops":
            design = self._design_matrix(Xc)
            cube = joint_pops_hypercube(
                design, Yc, sample_weight, self.prior_precision, Xc.shape[1]
            )
            self.hypercube_ = cube
            self._prior_scales = cube["lambdas"]
            support, low, high = cube["support"], cube["low"], cube["high"]
            mid = 0.5 * (low + high)
            std = (high - low) / np.sqrt(12.0)
            # Covariance (about zero) of the joint hypercube posterior:
            # S diag(var) S^T + (S mid)(S mid)^T = F F^T, in design
            # coordinates, output-major.
            self._baseline_factor = np.hstack([support * std, (support @ mid)[:, None]])
            mu0 = cube["coef"]
            if self._with_intercept:
                center = np.hstack([mu0[:, :-1] @ self._sqrt_G.T, mu0[:, -1:]])
            else:
                center = mu0 @ self._sqrt_G.T
        else:
            center = (Z.T @ (sample_weight[:, None] * Yc)).T / sample_weight.sum()
        return self._baseline_shapes(Xc, Z, n_targets), np.asarray(center, dtype=float)

    def _baseline_shapes(self, Xc, Z, n_targets=None):
        """Baseline pushforward shapes ``S0(x) = A(x) B0 A(x)^T``."""
        n_targets = self.n_targets_ if n_targets is None else n_targets
        n = Z.shape[0]
        if self.baseline == "zero":
            return np.zeros((n, n_targets, n_targets))
        if self.baseline == "ridge":
            z2 = self.baseline_ridge * np.einsum("ij,ij->i", Z, Z)
            return z2[:, None, None] * np.eye(n_targets)[None]
        design = self._design_matrix(Xc)
        F3 = self._baseline_factor.reshape(n_targets, design.shape[1], -1)
        S0 = np.empty((n, n_targets, n_targets))
        for rows in _row_chunks(n, n_targets * F3.shape[2]):
            G = np.einsum("nf,jfq->njq", design[rows], F3)
            S0[rows] = np.einsum("njq,nlq->njl", G, G)
        return S0

    def _blockdiag_whitened(self, per_block):
        """Block-diagonal ``(P, P)`` matrix from one ``(n_dim, n_dim)`` block per output."""
        P = self._n_param
        n_dim = self._n_dim
        out = np.zeros((P, P))
        for j, block in enumerate(per_block):
            out[j * n_dim : (j + 1) * n_dim, j * n_dim : (j + 1) * n_dim] = block
        return out

    def _shape_prior(self):
        """``(M, B0_t, d + 2)`` of the KL term, in whitened coordinates."""
        n_dim = self._n_dim
        if self.rank_ < self._n_param:
            warnings.warn(
                (
                    f"prior_kl with rank={self.rank_} < {self._n_param}: B can be "
                    "singular off the baseline's span, where log det B is then "
                    "set by a jitter. Use rank >= n_targets * n_features."
                ),
                UserWarning,
            )
        shape = prior_shape(self.prior_precision, n_dim, self.n_features_in_)
        J = np.eye(n_dim)
        n_features = self._whiten_W.shape[0]
        J[:n_features, :n_features] = self._whiten_W
        block = J.T @ shape @ J
        M = self._blockdiag_whitened([lam * block for lam in self._prior_scales])
        return 0.5 * (M + M.T), self.baseline_B0_, self._ball_dim + 2.0

    # ------------------------------------------------------------------
    # coordinates
    # ------------------------------------------------------------------

    def _whitened_design(self, X):
        Xc = X - self._x_offset
        Z = Xc @ self._whiten_W
        if self._with_intercept:
            Z = np.hstack([Z, np.ones((Z.shape[0], 1))])
        return Xc, Z

    def _to_original(self, C):
        """Coefficient matrices and intercepts of whitened centers ``C``.

        ``C`` has shape ``(..., n_targets, n_dim)``; returns ``coef`` of shape
        ``(..., n_targets, n_features)`` and ``intercept`` of shape ``(...,
        n_targets)``.
        """
        if self._with_intercept:
            coef = C[..., :-1] @ self._whiten_W.T
            intercept = C[..., -1] + self._y_offset - coef @ self._x_offset
            return coef, intercept
        return C @ self._whiten_W.T, np.zeros(C.shape[:-1])

    def _whitened_to_original_rows(self, M):
        """Map whitened parameter rows ``(n_dim, m)`` of one output to original."""
        if self._with_intercept:
            return np.vstack([self._whiten_W @ M[:-1], M[-1:]])
        return self._whiten_W @ M

    @property
    def baseline_B0_(self):
        """Dense baseline ``B0_t`` of shape ``(P, P)``, whitened, output-major."""
        check_is_fitted(self, "_baseline_factor")
        P = self._n_param
        if self.baseline == "zero":
            return np.zeros((P, P))
        if self.baseline == "ridge":
            return self.baseline_ridge * np.eye(P)
        n_targets = self.n_targets_
        F3 = self._baseline_factor.reshape(n_targets, self._n_dim, -1)
        if self._with_intercept:
            Ft = np.concatenate(
                [np.concatenate([self._sqrt_G @ f[:-1], f[-1:]]) for f in F3]
            )
        else:
            Ft = np.concatenate([self._sqrt_G @ f for f in F3])
        return Ft @ Ft.T

    @property
    def ellipsoid_B_(self):
        """Dense shape matrix ``B`` of ``vec(K)`` in original coordinates.

        Output-major ``(P, P)``; with ``fit_intercept=True`` every output
        block has one more coordinate, the intercept of the centered affine
        design ``[x - x_mean, 1]``. The parameter covariance is ``B / (d +
        2)`` with ``d`` the ball dimension.
        """
        check_is_fitted(self)
        n_targets, n_dim = self.n_targets_, self._n_dim
        U3 = self.U_.reshape(n_targets, n_dim, -1)
        A = np.concatenate([self._whitened_to_original_rows(u) for u in U3])
        B = A @ A.T
        if self.baseline == "pops":
            F = self._baseline_factor
            B = B + F @ F.T
        elif self.baseline == "ridge":
            W2 = self._whiten_W @ self._whiten_W
            if self._with_intercept:
                W2_aug = np.zeros((n_dim, n_dim))
                W2_aug[:-1, :-1] = W2
                W2_aug[-1, -1] = 1.0
                W2 = W2_aug
            B = B + self.baseline_ridge * self._blockdiag_whitened([W2] * n_targets)
        return B

    # ------------------------------------------------------------------
    # prediction and sampling
    # ------------------------------------------------------------------

    def pushforward(self, X):
        """Means ``(n, n_targets)`` and shapes ``V = A B A^T + diag(delta^2)``.

        ``V`` has shape ``(n, n_targets, n_targets)``; the predictive
        covariance is ``V / (d + 2)`` with ``d`` the ball dimension.
        """
        check_is_fitted(self)
        X = check_X(X, self.n_features_in_)
        Xc, Z = self._whitened_design(X)
        n = X.shape[0]
        n_targets = self.n_targets_
        means = np.empty((n, n_targets))
        shapes = np.empty((n, n_targets, n_targets))
        for rows in _row_chunks(n, n_targets * (n_targets + self.rank_)):
            m, V = _pushforward(
                Z[rows],
                self._baseline_shapes(Xc[rows], Z[rows]),
                self.center_whitened_,
                self.U_,
                self._delta2,
                self._y_offset,
            )
            means[rows], shapes[rows] = np.asarray(m), np.asarray(V)
        return means, shapes

    def predict(self, X):
        check_is_fitted(self)
        _, Z = self._whitened_design(check_X(X, self.n_features_in_))
        return Z @ self.center_whitened_.T + self._y_offset

    def sample_whitened(self, n_samples, rng):
        """Uniform draws of ``(theta, a)``: whitened ``(n, n_targets, n_dim)``, offsets ``(n, n_targets)``."""
        n_targets, n_dim, P = self.n_targets_, self._n_dim, self._n_param
        evals, evecs = np.linalg.eigh(self.baseline_B0_ + self.U_ @ self.U_.T)
        L = evecs * np.sqrt(np.maximum(evals, 0.0))
        d = self._ball_dim
        g = rng.randn(d, n_samples)
        g *= rng.uniform(size=n_samples) ** (1.0 / d) / np.linalg.norm(g, axis=0)
        theta = self.center_whitened_.ravel()[:, None] + L @ g[:P]
        theta = theta.T.reshape(n_samples, n_targets, n_dim)
        if d > P:
            offsets = (np.sqrt(self._delta2)[:, None] * g[P:]).T
        else:
            offsets = np.zeros((n_samples, n_targets))
        return theta, offsets

    def sample(self, n_samples, random_state=None):
        """Coefficient matrices ``(n, n_targets, n_features (+1))`` and offsets.

        With ``fit_intercept=True`` the intercepts are appended as the last
        column. Each draw's model is ``x -> K x (+ intercept) + a``.
        """
        check_is_fitted(self)
        rng = check_random_state(random_state)
        theta, offsets = self.sample_whitened(n_samples, rng)
        coef, intercept = self._to_original(theta)
        if self._with_intercept:
            coef = np.concatenate([coef, intercept[..., None]], axis=-1)
        return coef, offsets


def joint_region_level(m2, ball_dim, n_targets):
    """Probability mass of the joint predictive inside ``r^T V^{-1} r <= m2``.

    For the projection of a uniform ball of dimension ``ball_dim`` onto
    ``n_targets`` coordinates, ``|u|^2`` is ``Beta(n_targets / 2, k + 1)``
    distributed with ``k = (ball_dim - n_targets) / 2``.
    """
    k = 0.5 * (ball_dim - n_targets)
    return betainc(0.5 * n_targets, k + 1.0, np.clip(m2, 0.0, 1.0))
