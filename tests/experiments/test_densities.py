"""Distributional checks and integration contracts for experiment targets."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import multivariate_t, t

from experiments.densities import (
    FernandezSteelSkewT,
    LogisticHorseshoe,
    SkewMultivariateStudentT,
    build_logistic_design,
    student_t_logcdf,
)


@pytest.mark.parametrize("dof", [1.0, 5.0, 10.0])
def test_symmetric_target_matches_independent_student_t(dof):
    target = FernandezSteelSkewT(3, dof, 1.0, location=-0.8, scale=1.7)
    x = jnp.array([-4.0, -0.8, 2.0])
    expected = t.logpdf(np.asarray(x), dof, loc=-0.8, scale=1.7).sum()
    np.testing.assert_allclose(target.log_density(x), expected, atol=1e-12)


@pytest.mark.parametrize("skewness", [0.25, 1.0, 4.0])
def test_marginal_normalization_and_mass_on_each_side(skewness):
    target = FernandezSteelSkewT(1, 5.0, skewness, location=0.6, scale=1.7)
    log_density = jax.jit(target.log_density)

    def density(x):
        return float(jnp.exp(log_density(jnp.array([x]))))

    left = quad(density, -np.inf, target.location, epsabs=1e-10)[0]
    right = quad(density, target.location, np.inf, epsabs=1e-10)[0]
    np.testing.assert_allclose(left + right, 1.0, atol=1e-10)
    np.testing.assert_allclose(right / left, skewness**2, rtol=1e-10)


def test_reciprocal_skewness_reflects_density():
    target = FernandezSteelSkewT(3, 5.0, 3.0, location=1.2, scale=0.7)
    reflected = FernandezSteelSkewT(3, 5.0, 1 / 3, location=1.2, scale=0.7)
    x = jnp.array([-2.0, 1.2, 4.0])
    np.testing.assert_allclose(
        target.log_density(x),
        reflected.log_density(2 * target.location - x),
        atol=1e-12,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jax_transforms_gradients_and_large_finite_positions(dtype):
    target = FernandezSteelSkewT(3, 5.0, 2.0, location=0.6, scale=1.7)
    x = jnp.array([-2.0, target.location, 4.0], dtype=dtype)
    values = jax.jit(jax.vmap(target.log_density))(jnp.stack([x, x]))
    gradient = jax.jit(jax.grad(target.log_density))(x)
    assert values.shape == (2,)
    assert values.dtype == dtype
    assert gradient.dtype == dtype
    assert gradient[1] == 0
    # Compare nonzero-coordinate derivatives to independent finite differences.
    h = 1e-3 if dtype == jnp.float32 else 1e-5
    for index in (0, 2):
        step = np.zeros(3)
        step[index] = h
        expected = (
            float(target.log_density(x + jnp.asarray(step, dtype)))
            - float(target.log_density(x - jnp.asarray(step, dtype)))
        ) / (2 * h)
        np.testing.assert_allclose(gradient[index], expected, rtol=3e-3)
    huge = jnp.array([-1e25, target.location, 1e25], dtype=dtype)
    assert np.isfinite(target.log_density(huge))
    assert np.isfinite(jax.grad(target.log_density)(huge)).all()


@pytest.mark.parametrize("skewness", [0.5, 2.0])
def test_reference_draws_match_cdf_and_are_independent(skewness):
    target = FernandezSteelSkewT(3, 5.0, skewness, location=0.6, scale=1.7)
    draws = np.asarray(target.sample(jax.random.key(12), 30000, dtype=jnp.float64))
    assert draws.shape == (30000, 3)
    z = (draws - target.location) / target.scale
    cdf = np.where(
        z < 0,
        2 * t.cdf(z * skewness, target.dof) / (1 + skewness**2),
        (1 + 2 * skewness**2 * (t.cdf(z / skewness, target.dof) - 0.5))
        / (1 + skewness**2),
    )
    # Probability-integral-transform quantiles test the full marginal law.
    probabilities = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    np.testing.assert_allclose(
        np.quantile(cdf, probabilities, axis=0),
        np.broadcast_to(probabilities[:, None], (5, 3)),
        atol=0.012,
    )
    # Shared t denominators would introduce dependence between tail indicators.
    indicators = (cdf < 0.1) | (cdf > 0.9)
    np.testing.assert_allclose(np.corrcoef(indicators.T), np.eye(3), atol=0.025)


def test_reference_draws_compile_reproduce_and_preserve_dtype():
    target = FernandezSteelSkewT(2, 5.0, 2.0)
    key = jax.random.key(34)
    compiled = jax.jit(target.sample, static_argnames=("num_samples", "dtype"))
    draws = compiled(key, 8, dtype=jnp.float32)
    np.testing.assert_array_equal(draws, compiled(key, 8, dtype=jnp.float32))
    # XLA fusion can change the final rounding compared with eager execution.
    np.testing.assert_allclose(
        draws, target.sample(key, 8, dtype=jnp.float32), rtol=5e-7, atol=1e-7
    )
    assert draws.dtype == jnp.float32
    assert not np.array_equal(draws, compiled(jax.random.key(35), 8, dtype=jnp.float32))
    assert target.sample(key, 0).shape == (0, 2)


@pytest.mark.parametrize(
    "overrides",
    [
        {"dimension": 0},
        {"dimension": 1.5},
        {"dimension": True},
        {"dof": 0},
        {"dof": -1},
        {"dof": np.inf},
        {"skewness": 0},
        {"skewness": -1},
        {"skewness": np.nan},
        {"scale": 0},
        {"scale": np.inf},
        {"location": np.nan},
    ],
)
def test_invalid_distribution_parameters_are_rejected(overrides):
    parameters = {"dimension": 2, "dof": 5.0, "skewness": 2.0}
    with pytest.raises(ValueError):
        FernandezSteelSkewT(**(parameters | overrides))


def test_positions_and_sample_count_are_validated():
    target = FernandezSteelSkewT(2, 5.0, 2.0)
    with pytest.raises(ValueError, match="shape"):
        target.log_density(jnp.zeros((3, 2)))
    with pytest.raises(TypeError, match="real"):
        target.log_density(jnp.zeros(2, dtype=jnp.complex128))
    for count in (-1, 1.5, True):
        with pytest.raises(ValueError, match="num_samples"):
            target.sample(jax.random.key(0), count)


@pytest.mark.parametrize("skewness", [0.1, 0.5, 1.0, 2.0, 10.0])
@pytest.mark.parametrize("probability", [0.05, 0.5, 0.9, 0.99])
def test_marginal_quantile_inverts_both_sides_of_the_cdf(skewness, probability):
    target = FernandezSteelSkewT(3, 5, skewness, location=-0.8, scale=1.7)
    quantile = target.marginal_quantile(probability)
    z = (quantile - target.location) / target.scale
    if z < 0:
        cdf = 2 * t.cdf(z * skewness, target.dof) / (1 + skewness**2)
    else:
        cdf = (1 + 2 * skewness**2 * (t.cdf(z / skewness, target.dof) - 0.5)) / (
            1 + skewness**2
        )
    np.testing.assert_allclose(cdf, probability, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("dof", [0.5, 1, 5])
def test_symmetric_marginal_quantile_matches_student_t_even_without_moments(dof):
    target = FernandezSteelSkewT(1, dof, 1, location=0.6, scale=1.7)
    np.testing.assert_allclose(
        target.marginal_quantile(0.9), t.ppf(0.9, dof, loc=0.6, scale=1.7)
    )


@pytest.mark.parametrize("skewness", [1e-200, 1e200])
def test_marginal_quantile_handles_extreme_finite_skewness(skewness):
    quantile = FernandezSteelSkewT(1, 5, skewness).marginal_quantile(0.9)
    assert np.isfinite(quantile)


@pytest.mark.parametrize("probability", [0, 1, -0.1, 1.1, np.nan, np.inf, True, "0.9"])
def test_marginal_quantile_requires_an_interior_probability(probability):
    with pytest.raises(ValueError, match="probability"):
        FernandezSteelSkewT(1, 5, 2).marginal_quantile(probability)


@pytest.mark.parametrize("df", [1.0, 2.0, 5.0, 105.0])
def test_student_t_logcdf_and_gradient_at_zero_and_tails(df):
    values = jnp.array([-100.0, -2.0, -0.01, 0.0, 0.01, 2.0, 100.0])
    actual = jax.jit(jax.vmap(lambda x: student_t_logcdf(x, df)))(values)
    np.testing.assert_allclose(actual, t.logcdf(values, df), atol=1e-11)
    gradient = jax.vmap(jax.grad(lambda x: student_t_logcdf(x, df)))(values)
    np.testing.assert_allclose(
        gradient, np.exp(t.logpdf(values, df) - actual), rtol=1e-10
    )


def test_logcdf_remains_finite_when_beta_underflows_in_float32():
    value = student_t_logcdf(jnp.array(-100.0, dtype=jnp.float32), 105.0)
    np.testing.assert_allclose(value, t.logcdf(-100, 105), atol=5e-5)


@pytest.mark.parametrize("df", [1, 2, 5])
def test_skew_t_density_matches_azzalini_capitanio_formula(df):
    loc = np.array([1.0, -2.0, 0.5])
    factor = np.array([[2.0, 0, 0], [0.4, 1, 0], [0.2, -0.3, 0.7]])
    alpha = np.array([3.0, -2.0, 0.5])
    target = SkewMultivariateStudentT(loc, factor, df, alpha)
    points = np.array([[0, 0, 0], [2, -1, 3], [-10, 4, 1]], dtype=float)
    for x in points:
        z = np.linalg.solve(factor, x - loc)
        expected = np.log(2) + multivariate_t.logpdf(x, loc, factor @ factor.T, df)
        standardized = (x - loc) / np.sqrt(np.diag(factor @ factor.T))
        expected += t.logcdf(
            alpha @ standardized * np.sqrt((df + 3) / (df + z @ z)), df + 3
        )
        np.testing.assert_allclose(jax.jit(target.log_density)(x), expected, atol=2e-12)
        gradient = jax.grad(target.log_density)(x)
        epsilon = 1e-5
        numerical = np.array(
            [
                (
                    target.log_density(x + epsilon * v)
                    - target.log_density(x - epsilon * v)
                )
                / (2 * epsilon)
                for v in np.eye(3)
            ]
        )
        np.testing.assert_allclose(gradient, numerical, atol=2e-8)


def test_skew_t_exact_draws_match_marginals_and_share_tail_scale():
    target = SkewMultivariateStudentT.standard(4, dof=8, alpha_scale=3)
    draws = np.asarray(target.sample(jax.random.key(13), 100_000))
    for probability in (0.05, 0.5, 0.95):
        np.testing.assert_allclose(
            np.quantile(draws, probability, axis=0),
            target.marginal_quantile(probability),
            atol=0.035,
        )
    # Coordinates 2/3 are symmetric but share W: Cov(X2^2,X3^2) > 0.
    assert np.corrcoef(draws[:, 2] ** 2, draws[:, 3] ** 2)[0, 1] > 0.1
    assert target.sample(jax.random.key(0), 0).shape == (0, 4)


@pytest.mark.parametrize("df", [1, 8])
def test_correlated_skew_t_draws_and_marginals_follow_paper_parametrization(df):
    loc = np.array([1.0, -2.0, 0.5])
    scales = np.array([2.0, 1.2, 0.7])
    correlation = 0.8 ** np.abs(np.arange(3)[:, None] - np.arange(3))
    omega = scales[:, None] * correlation * scales[None, :]
    alpha = np.array([100.0, -100.0, 0.0])
    target = SkewMultivariateStudentT(loc, np.linalg.cholesky(omega), df, alpha)
    draws = np.asarray(
        jax.jit(target.sample, static_argnums=1)(jax.random.key(7), 100_000)
    )

    # Derive the marginal laws directly from Omega and the paper's alpha.
    delta = correlation @ alpha / np.sqrt(1 + alpha @ correlation @ alpha)
    marginal_alpha = delta / np.sqrt(1 - delta**2)
    for coordinate in range(3):

        def marginal_pdf(z):
            return (
                2
                * t.pdf(z, df)
                * t.cdf(
                    marginal_alpha[coordinate] * z * np.sqrt((df + 1) / (df + z**2)),
                    df + 1,
                )
            )

        for z in (-1.0, 0.0, 1.0):
            x = loc[coordinate] + scales[coordinate] * z
            expected = quad(marginal_pdf, -np.inf, z, epsabs=1e-11)[0]
            np.testing.assert_allclose(
                target.marginal_cdf(x, coordinate=coordinate), expected, atol=2e-10
            )
            np.testing.assert_allclose(
                np.mean(draws[:, coordinate] <= x), expected, atol=0.006
            )
        for probability in (0.05, 0.5, 0.95):
            quantile = target.marginal_quantile(probability)[coordinate]
            expected = quad(
                marginal_pdf, -np.inf, (quantile - loc[coordinate]) / scales[coordinate]
            )[0]
            np.testing.assert_allclose(expected, probability, atol=2e-9)

    if df > 2:
        displacement = (
            scales
            * delta
            * np.sqrt(df / np.pi)
            * np.exp(
                float(
                    jax.scipy.special.gammaln((df - 1) / 2)
                    - jax.scipy.special.gammaln(df / 2)
                )
            )
        )
        mean = loc + displacement
        variance = scales**2 * df / (df - 2) - displacement**2
        np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.02)
        np.testing.assert_allclose(draws.var(axis=0), variance, rtol=0.025)


def test_horseshoe_matches_normal_half_cauchy_priors_and_logistic_likelihood():
    x, y = build_logistic_design(8, 3, 2025)
    target = LogisticHorseshoe(x, y)
    state = np.array([0.4, -0.2, 1.1, -0.3, 0.5, 0.8, -0.4])
    first, local, global_ = target.unpack(state)
    beta = first * np.exp(local + global_)
    probability = expit(np.asarray(x) @ beta)
    likelihood = np.where(y, np.log(probability), np.log1p(-probability)).sum()
    normal = -0.5 * first @ first
    # Half Cauchy density on log scale includes d(exp(l))/dl = exp(l).
    scales = local.sum() - np.log1p(np.exp(2 * local)).sum()
    scales += global_ - np.log1p(np.exp(2 * global_))
    np.testing.assert_allclose(
        target.log_density(state), likelihood + normal + scales, atol=1e-12
    )
    assert np.isfinite(jax.jit(jax.grad(target.log_density))(state)).all()


def test_horseshoe_gradient_at_zero():
    x, y = build_logistic_design(10, 3)
    nc = LogisticHorseshoe(x, y)
    zero = jnp.zeros(7)
    expected_beta_gradient = np.asarray(x).T @ (np.asarray(y) - 0.5)
    np.testing.assert_allclose(
        jax.grad(nc.log_density)(zero)[:3], expected_beta_gradient, atol=1e-12
    )


def test_design_matches_reference_exactly():
    x, y = build_logistic_design()
    np.testing.assert_allclose(x[:, 0], 1)
    np.testing.assert_allclose(x[:, 1:].mean(axis=0), 0, atol=1e-16)
    np.testing.assert_allclose(x[:, 1:].std(axis=0), 0.5)
    np.testing.assert_array_equal(y, x[:, 1] > 0)
    raw = jax.random.normal(jax.random.PRNGKey(2025), (50, 19))
    expected = 0.5 * (raw - raw.mean(axis=0)) / raw.std(axis=0)
    np.testing.assert_array_equal(x[:, 1:], expected)


@pytest.mark.parametrize("dimension", [0, -1, True, 1.5])
def test_invalid_skew_t_dimension(dimension):
    with pytest.raises(ValueError, match="dimension"):
        SkewMultivariateStudentT.standard(dimension)


@pytest.mark.parametrize("df", [0, -1, float("inf"), float("nan")])
def test_invalid_skew_t_degrees_of_freedom(df):
    with pytest.raises(ValueError, match="df"):
        SkewMultivariateStudentT.standard(2, dof=df)
