"""JAX targets and independent reference draws for numerical experiments."""

from dataclasses import dataclass, field
from functools import lru_cache
from math import exp, isfinite, lgamma, log, log1p, pi, sqrt
from numbers import Integral, Real

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betainc, betaln, gammaln, logsumexp
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq
from scipy.special import stdtr, stdtrit
from scipy.stats import t


def _log1p_square(x):
    """Evaluate log(1 + x**2) without overflowing the square in the tails."""
    large = jnp.abs(x) > 1
    small_x = jnp.where(large, 0, x)
    large_x = jnp.where(large, jnp.abs(x), 1)
    return jnp.where(
        large,
        2 * jnp.log(large_x) + jnp.log1p((1 / large_x) ** 2),
        jnp.log1p(small_x**2),
    )


@dataclass(frozen=True)
class FernandezSteelSkewT:
    """Product of independent, identically distributed Fernandez--Steel t laws.

    All distribution parameters are finite real scalars. ``dof``, ``skewness``
    and ``scale`` are positive; ``dimension`` is a positive integer. Location
    is the marginal mode, and scale is not the marginal standard deviation.
    Skewness one recovers Student t; values above one give right skewness.

    For z = (x - location) / scale, the marginal density is
    2 / (scale * (skewness + 1 / skewness)) times t_dof(z * skewness)
    on the left of the mode, and t_dof(z / skewness) on the right.
    See Fernandez and Steel (1998), doi:10.1080/01621459.1998.10474117.

    The log density is C1 with a Lipschitz first derivative. For skewness
    other than one its second derivative is undefined at the mode. The
    fourth marginal moment exists exactly when dof > 4; smaller positive
    dof values remain valid sampling targets. Coordinates have independent
    t magnitudes, rather than a shared multivariate-t denominator.

    Construct outside jit. Pass ``target.log_density`` to the sampler and
    reverse-KL fitter, and use ``target.sample`` for forward-KL reference
    data. Precision is chosen by the caller; construction changes no JAX
    settings. Scalar fields keep bound methods hashable for sampler caches.
    """

    dimension: int
    dof: float
    skewness: float
    location: float = 0.0
    scale: float = 1.0
    _log_normalizer: float = field(init=False, repr=False, compare=False)
    _positive_probability: float = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if (
            isinstance(self.dimension, bool)
            or not isinstance(self.dimension, Integral)
            or self.dimension < 1
        ):
            raise ValueError("dimension must be a positive integer")
        object.__setattr__(self, "dimension", int(self.dimension))
        for name in ("dof", "skewness", "location", "scale"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite real scalar")
            if name != "location" and value <= 0:
                raise ValueError(f"{name} must be strictly positive")
            object.__setattr__(self, name, float(value))

        log_skewness = log(self.skewness)
        # Stable even when skewness**2 or its reciprocal would overflow.
        log_skew_sum = abs(log_skewness) + log1p(exp(-2 * abs(log_skewness)))
        log_normalizer = (
            log(2)
            - log(self.scale)
            - log_skew_sum
            + lgamma((self.dof + 1) / 2)
            - lgamma(self.dof / 2)
            - 0.5 * (log(self.dof) + log(pi))
        )
        object.__setattr__(self, "_log_normalizer", log_normalizer)
        object.__setattr__(
            self, "_positive_probability", exp(log_skewness - log_skew_sum)
        )

    def marginal_quantile(self, probability: float) -> float:
        """Scalar marginal inverse CDF for 0 < probability < 1, outside JAX.

        Invert the appropriate Student-t half of the Fernandez--Steel law.
        Use lower-tail probabilities on both sides to avoid cancellation near
        one. No simulation or target density evaluations are needed.
        """
        if (
            isinstance(probability, bool)
            or not isinstance(probability, Real)
            or not isfinite(probability)
            or not 0 < probability < 1
        ):
            raise ValueError("probability must be finite and strictly between 0 and 1")
        log_skewness = log(self.skewness)
        log_skew_sum = abs(log_skewness) + log1p(exp(-2 * abs(log_skewness)))
        left_mass = exp(-log_skewness - log_skew_sum)
        if probability == left_mass:
            return self.location
        if probability < left_mass:
            value = stdtrit(self.dof, probability / (2 * left_mass))
            return float(self.location + self.scale / self.skewness * value)
        value = stdtrit(self.dof, (1 - probability) / (2 * self._positive_probability))
        return float(self.location - self.scale * self.skewness * value)

    def marginal_cdf(self, x, *, coordinate=None):
        """Exact marginal CDF on NumPy arrays, including infinite endpoints.

        Coordinates are identically distributed; ``coordinate`` is accepted
        for compatibility with the experiment's probability-scale diagnostics.
        This host-side diagnostic is not intended for JAX transformations.
        """
        if coordinate is not None and (
            not isinstance(coordinate, Integral) or not 0 <= coordinate < self.dimension
        ):
            raise ValueError("coordinate must index a target dimension")
        z = (np.asarray(x, dtype=np.float64) - self.location) / self.scale
        log_skewness = log(self.skewness)
        log_skew_sum = abs(log_skewness) + log1p(exp(-2 * abs(log_skewness)))
        left_mass = exp(-log_skewness - log_skew_sum)
        # Use the survival probability on the right to avoid subtracting two
        # CDF values close to one. Only evaluate each half on its own domain.
        left_z = np.minimum(z, 0) * self.skewness
        right_z = -np.maximum(z, 0) / self.skewness
        return np.where(
            z <= 0,
            2 * left_mass * stdtr(self.dof, left_z),
            1 - 2 * self._positive_probability * stdtr(self.dof, right_z),
        )

    def log_density(self, x: jax.Array) -> jax.Array:
        """Normalized joint log density: one position (dimension,) -> scalar.

        Compatible with jit, vmap and grad. Float32 and float64 inputs retain
        their precision. Use vmap for batches, as the sampler does for chains.
        """
        x = jnp.asarray(x)
        if x.shape != (self.dimension,):
            raise ValueError(f"x must have shape ({self.dimension},)")
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            raise TypeError("x must be real")
        x = x.astype(jnp.result_type(x, 1.0))
        z = (x - self.location) / self.scale
        q = z * jnp.where(z < 0, self.skewness, 1 / self.skewness)
        log_kernel = _log1p_square(q / sqrt(self.dof))
        return jnp.sum(self._log_normalizer - (self.dof + 1) / 2 * log_kernel)

    def sample(self, key: jax.Array, num_samples: int, *, dtype=float) -> jax.Array:
        """Exact i.i.d. reference draws with shape (num_samples, dimension).

        Split the supplied key into independent magnitude and sign keys.
        Callers manage continuation keys. Under jit, num_samples and dtype
        must be static. The default dtype follows JAX's precision setting.
        """
        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, Integral)
            or num_samples < 0
        ):
            raise ValueError("num_samples must be a nonnegative integer")
        magnitude_key, sign_key = jax.random.split(key)
        shape = (int(num_samples), self.dimension)
        magnitude = jnp.abs(jax.random.t(magnitude_key, self.dof, shape, dtype=dtype))
        positive = jax.random.bernoulli(
            sign_key, jnp.asarray(self._positive_probability, magnitude.dtype), shape
        )
        signed = jnp.where(
            positive, self.skewness * magnitude, -magnitude / self.skewness
        )
        return self.location + self.scale * signed


# Mathematical targets also used by liusf15/sub-cauchy-sampler.
# MIT License
# Copyright (c) 2025 Sifan Liu
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _sample_count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("num_samples must be a nonnegative integer")
    return int(value)


@jax.custom_jvp
def student_t_logcdf(x, df):
    """Student-t log CDF with the exact x derivative, including at zero.

    Use the lower-tail incomplete beta directly, avoiding subtraction from one.
    If betainc underflows, its positive power series supplies the log value.
    df is a fixed distribution parameter, not a differentiation variable.
    """
    a = df / 2
    z = df / (df + x * x)
    # betainc's endpoint derivative is singular; the custom JVP avoids it.
    ib = betainc(a, 0.5, z)

    def log_series(_):
        n = jnp.arange(128, dtype=x.dtype)
        terms = (
            jnp.log(a)
            - jnp.log(a + n)
            + gammaln(n + 0.5)
            - gammaln(0.5)
            - gammaln(n + 1)
            + n * jnp.log(z)
        )
        return a * jnp.log(z) - jnp.log(a) - betaln(a, 0.5) + logsumexp(terms)

    log_ib = jax.lax.cond(ib > 0, lambda _: jnp.log(ib), log_series, None)
    log_tail = log_ib - jnp.log(2.0)
    return jnp.where(x <= 0, log_tail, jnp.log1p(-jnp.exp(log_tail)))


@student_t_logcdf.defjvp
def _student_t_logcdf_jvp(primals, tangents):
    x, df = primals
    x_dot, _ = tangents
    value = student_t_logcdf(x, df)
    log_pdf = (
        gammaln((df + 1) / 2)
        - gammaln(df / 2)
        - 0.5 * jnp.log(df * jnp.pi)
        - (df + 1) / 2 * jnp.log1p(x * x / df)
    )
    return value, jnp.exp(log_pdf - value) * x_dot


def _skew_t_cdf(x, df, alpha):
    """Deterministic univariate Azzalini--Capitanio CDF, outside JAX.

    Average the skew-normal CDF over its gamma scale mixture (Azzalini and
    Capitanio, 2003, section 4.2, arxiv:0911.2342). Substituting s=tan(theta)
    in Owen's integral gives T_df(x) minus
    integral_0^atan(alpha) (1 + x^2/(df*cos(theta)^2))^(-df/2) dtheta / pi.
    Use the closed form for df=1 and vector quadrature otherwise.
    """
    x = np.asarray(x, dtype=np.float64)
    result = stdtr(df, x)
    if alpha == 0:
        return result
    if df == 1:
        with np.errstate(over="ignore"):
            denominator = np.hypot(1, x * np.hypot(1, alpha))
        return np.clip(result - np.arctan2(alpha, denominator) / np.pi, 0, 1)
    result = np.array(result, copy=True)
    flat_x, flat_result = x.reshape(-1), result.reshape(-1)
    angle = np.arctan(alpha)
    # Bound quadrature temporaries even for millions of draws.
    for start in range(0, flat_x.size, 65_536):
        values = flat_x[start : start + 65_536]
        finite = np.isfinite(values)
        if not np.any(finite):
            continue
        with np.errstate(divide="ignore"):
            log_square = 2 * np.log(np.abs(values[finite])) - np.log(df)
        correction, _ = quad_vec(
            lambda theta: np.exp(
                -df / 2 * np.logaddexp(0, log_square - 2 * np.log(np.cos(theta)))
            ),
            0,
            angle,
            epsabs=1e-11,
            epsrel=1e-11,
            norm="max",
        )
        chunk = flat_result[start : start + 65_536]
        chunk[finite] -= correction / np.pi
    return np.clip(result, 0, 1)


@lru_cache(maxsize=256)
def _skew_t_quantile(probability, df, alpha):
    if alpha == 0:
        return float(t.ppf(probability, df))
    if alpha < 0:
        return -_skew_t_quantile(1 - probability, df, -alpha)

    def cdf(x):
        return quad(
            lambda u: (
                2
                * t.pdf(u, df)
                * t.cdf(alpha * u * np.sqrt((df + 1) / (df + u * u)), df + 1)
            ),
            -np.inf,
            x,
            epsabs=1e-10,
        )[0]

    bound = max(1.0, abs(t.ppf(min(probability, 1 - probability) / 2, df)))
    while cdf(-bound) > probability or cdf(bound) < probability:
        bound *= 2
    return float(brentq(lambda x: cdf(x) - probability, -bound, bound))


@dataclass(frozen=True, eq=False)
class SkewMultivariateStudentT:
    """Azzalini--Capitanio multivariate skew t in the paper's parametrization.

    The scale matrix is scale_tril @ scale_tril.T, not the covariance. All
    coordinates share one chi-square denominator. With Omega = L @ L.T and
    omega = diag(sqrt(diag(Omega))), the underlying skew-normal density is
    2 * normal_pdf(z; 0, Omega) * Phi(alpha.T @ inv(omega) @ z).
    Thus alpha acts on marginally standardized coordinates. The equivalent
    skew vector in Cholesky-whitened coordinates is L.T @ inv(omega) @ alpha.
    """

    loc: object
    scale_tril: object
    df: float
    alpha: object

    def __post_init__(self):
        loc, factor, alpha = map(np.asarray, (self.loc, self.scale_tril, self.alpha))
        if loc.ndim != 1 or loc.size < 1:
            raise ValueError("loc must be a nonempty vector")
        if factor.shape != (loc.size, loc.size) or alpha.shape != loc.shape:
            raise ValueError("scale_tril and alpha must match loc's dimension")
        if not all(
            np.isfinite(v).all() and np.isrealobj(v) for v in (loc, factor, alpha)
        ):
            raise ValueError("target arrays must be finite and real")
        if np.any(np.diag(factor) <= 0) or np.any(np.triu(factor, 1) != 0):
            raise ValueError(
                "scale_tril must be lower triangular with positive diagonal"
            )
        if isinstance(self.df, bool) or not isfinite(self.df) or self.df <= 0:
            raise ValueError("df must be finite and strictly positive")
        for name, value in (("loc", loc), ("scale_tril", factor), ("alpha", alpha)):
            object.__setattr__(self, name, jnp.asarray(value, dtype=float))

    @classmethod
    def standard(
        cls, dimension=100, dof=5.0, alpha_scale=100.0, location=0.0, scale=1.0
    ):
        dimension = _positive_integer(dimension, "dimension")
        if not all(isfinite(v) for v in (alpha_scale, location, scale)) or scale <= 0:
            raise ValueError(
                "alpha_scale and location must be finite; scale must be positive"
            )
        alpha = np.zeros(dimension)
        alpha[0] = alpha_scale
        if dimension > 1:
            alpha[1] = -alpha_scale
        return cls(np.full(dimension, location), scale * np.eye(dimension), dof, alpha)

    @property
    def dimension(self):
        return self.loc.size

    @property
    def _whitened_alpha(self):
        factor = np.asarray(self.scale_tril)
        scales = np.linalg.norm(factor, axis=1)
        return factor.T @ (np.asarray(self.alpha) / scales)

    @property
    def _delta(self):
        """Latent skew-normal displacement in Cholesky-whitened coordinates."""
        alpha = self._whitened_alpha
        return alpha / np.sqrt(1 + np.dot(alpha, alpha))

    def marginal_quantile(self, probability):
        if (
            isinstance(probability, bool)
            or not isfinite(probability)
            or not 0 < probability < 1
        ):
            raise ValueError("probability must be strictly between zero and one")
        factor = np.asarray(self.scale_tril)
        scales = np.linalg.norm(factor, axis=1)
        delta = factor @ self._delta / scales
        alpha = delta / np.sqrt(1 - delta**2)
        return np.asarray(self.loc) + scales * np.array(
            [_skew_t_quantile(probability, self.df, float(a)) for a in alpha]
        )

    def marginal_cdf(self, x, *, coordinate=None):
        """Marginal probabilities for positions (..., d), or one coordinate.

        These are the target marginal CDFs, with the marginal skewness induced
        by the full scale factor and skew vector. No whitening or empirical
        ranks are used. Computation uses host float64 without changing x.
        """
        values = np.asarray(x, dtype=np.float64)
        factor = np.asarray(self.scale_tril)
        scales = np.linalg.norm(factor, axis=1)
        delta = factor @ self._delta / scales
        alpha = delta / np.sqrt(1 - delta**2)
        location = np.asarray(self.loc)
        if coordinate is not None:
            if (
                not isinstance(coordinate, Integral)
                or not 0 <= coordinate < self.dimension
            ):
                raise ValueError("coordinate must index a target coordinate")
            z = (values - location[coordinate]) / scales[coordinate]
            return _skew_t_cdf(z, self.df, float(alpha[coordinate]))
        if values.ndim == 0 or values.shape[-1] != self.dimension:
            raise ValueError(f"x must have final dimension {self.dimension}")
        result = np.empty(values.shape, dtype=np.float64)
        for index in range(self.dimension):
            result[..., index] = self.marginal_cdf(values[..., index], coordinate=index)
        return result

    def log_density(self, x):
        x = jnp.asarray(x)
        if x.shape != (self.dimension,):
            raise ValueError(f"x must have shape ({self.dimension},)")
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            raise TypeError("x must be real")
        x = x.astype(jnp.result_type(x, 1.0))
        factor = self.scale_tril.astype(x.dtype)
        z = jax.scipy.linalg.solve_triangular(
            factor, x - self.loc.astype(x.dtype), lower=True
        )
        norm2 = jnp.dot(z, z)
        df = jnp.asarray(self.df, x.dtype)
        log_t = (
            gammaln((df + self.dimension) / 2)
            - gammaln(df / 2)
            - self.dimension / 2 * jnp.log(df * jnp.pi)
            - jnp.log(jnp.diag(factor)).sum()
            - (df + self.dimension) / 2 * jnp.log1p(norm2 / df)
        )
        standardized = (x - self.loc.astype(x.dtype)) / jnp.linalg.norm(factor, axis=1)
        argument = jnp.dot(self.alpha.astype(x.dtype), standardized) * jnp.sqrt(
            (df + self.dimension) / (df + norm2)
        )
        return jnp.log(2.0) + log_t + student_t_logcdf(argument, df + self.dimension)

    def sample(self, key, num_samples, *, dtype=float):
        count = _sample_count(num_samples)
        u_key, v_key, g_key = jax.random.split(key, 3)
        alpha = jnp.asarray(self._whitened_alpha, dtype=dtype)
        norm = jnp.linalg.norm(alpha)
        unit = alpha / jnp.where(norm > 0, norm, 1)
        delta = alpha / jnp.sqrt(1 + norm**2)
        v = jax.random.normal(v_key, (count, self.dimension), dtype)
        # sqrt(1-||delta||^2) = 1/sqrt(1+||alpha||^2), without cancellation.
        v = v - (1 - 1 / jnp.sqrt(1 + norm**2)) * (v @ unit)[:, None] * unit
        z = v + jnp.abs(jax.random.normal(u_key, (count, 1), dtype)) * delta
        w = 2 * jax.random.gamma(g_key, self.df / 2, (count, 1), dtype) / self.df
        return (
            self.loc.astype(dtype) + (z / jnp.sqrt(w)) @ self.scale_tril.astype(dtype).T
        )


@jax.custom_jvp
def _noncentered_beta(z, log_scale, log_max):
    log_abs = jnp.log(jnp.maximum(jnp.abs(z), jnp.finfo(z.dtype).tiny))
    beta = jnp.sign(z) * jnp.exp(jnp.minimum(log_abs + log_scale, log_max))
    return jnp.where(z == 0, 0, beta)


@_noncentered_beta.defjvp
def _noncentered_beta_jvp(primals, tangents):
    z, log_scale, log_max = primals
    z_dot, scale_dot, _ = tangents
    beta = _noncentered_beta(z, log_scale, log_max)
    active = (
        jnp.log(jnp.maximum(jnp.abs(z), jnp.finfo(z.dtype).tiny)) + log_scale < log_max
    )
    derivative = jnp.exp(jnp.minimum(log_scale, log_max)) * z_dot + beta * scale_dot
    return beta, jnp.where(active, derivative, 0)


def build_logistic_design(n=50, coefficients=20, data_seed=2025, *, dtype=float):
    """Reference design: intercept, standardized N(0,1) covariates / 2,
    and perfectly separated labels y = (X[:, 1] > 0).
    """
    n = _positive_integer(n, "observations")
    coefficients = _positive_integer(coefficients, "coefficients")
    if n < 2 or coefficients < 2:
        raise ValueError("observations and coefficients must be at least two")
    x = jax.random.normal(jax.random.key(data_seed), (n, coefficients - 1), dtype)
    x = 0.5 * (x - x.mean(axis=0)) / x.std(axis=0)
    x = jnp.column_stack((jnp.ones(n, dtype), x))
    return x, x[:, 1] > 0


@dataclass(frozen=True, eq=False)
class LogisticHorseshoe:
    """Logistic horseshoe posterior in noncentered coordinates.

    State: [z (p), log(lambda) (p), log(tau) (1)]. Both scales
    have unit half-Cauchy priors; beta | lambda,tau ~ N(0,(tau*lambda)^2).
    The density includes log-scale Jacobians and omits only constants.
    There is no exact posterior sampler: prior draws must never train forward KL.
    """

    X: object
    y: object
    parametrization = "noncentered"

    def __post_init__(self):
        x, y = np.asarray(self.X), np.asarray(self.y)
        if x.ndim != 2 or min(x.shape) < 1 or y.shape != (x.shape[0],):
            raise ValueError("X must have shape (n,p) and y shape (n,)")
        if (
            not np.isrealobj(x)
            or not np.isfinite(x).all()
            or not np.isin(y, [0, 1]).all()
        ):
            raise ValueError("X must be finite and real; y must be binary")
        object.__setattr__(self, "X", jnp.asarray(x, dtype=float))
        object.__setattr__(self, "y", jnp.asarray(y, dtype=bool))

    @property
    def coefficients(self):
        return self.X.shape[1]

    @property
    def dimension(self):
        return 2 * self.coefficients + 1

    def unpack(self, state):
        state = jnp.asarray(state)
        if state.shape[-1:] != (self.dimension,):
            raise ValueError(f"state must have final dimension {self.dimension}")
        return (
            state[..., : self.coefficients],
            state[..., self.coefficients : -1],
            state[..., -1],
        )

    def extract_beta(self, state):
        z, local, global_ = self.unpack(state)
        log_max = (
            jnp.log(jnp.finfo(z.dtype).max) - jnp.log(float(self.coefficients)) - 4
        )
        return _noncentered_beta(z, local + global_[..., None], log_max)

    def log_density(self, state):
        state = jnp.asarray(state)
        if state.shape != (self.dimension,):
            raise ValueError(f"state must have shape ({self.dimension},)")
        if jnp.issubdtype(state.dtype, jnp.complexfloating):
            raise TypeError("state must be real")
        state = state.astype(jnp.result_type(state, 1.0))
        z, local, global_ = self.unpack(state)
        beta = self.extract_beta(state)
        eta = self.X.astype(state.dtype) @ beta
        likelihood = jnp.where(
            self.y, -jax.nn.softplus(-eta), -jax.nn.softplus(eta)
        ).sum()
        scale_prior = -jnp.logaddexp(-local, local).sum() - jnp.logaddexp(
            -global_, global_
        )
        beta_prior = -0.5 * jnp.dot(z, z)
        return likelihood + beta_prior + scale_prior
