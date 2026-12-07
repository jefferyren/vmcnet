"""Unit tests for the energy-scale (Rayleigh quotient) estimators.

The reference problem is the d-dimensional harmonic oscillator, H = -1/2 lap + |x|^2/2,
with the trial state log psi = -a |x|^2 / 2 + b . x evaluated at the exact ground state
a = 1, b = 0. There the generator L f = -1/2 lap f - grad(log psi) . grad f is the
Ornstein-Uhlenbeck operator -1/2 lap + x . grad, whose eigenfunctions are Hermite
polynomials with eigenvalue equal to their degree. The tangent functions are

    d log psi / d a   = -|x|^2 / 2   (degree 2, eigenvalue 2, up to a constant)
    d log psi / d b_j = x_j          (degree 1, eigenvalue 1)

so the energy scale along `a` is exactly 2 and along any `b` direction exactly 1.
"""

import jax
import jax.numpy as jnp
import numpy as np

from vmcnet.physics.kinetic import create_laplacian_kinetic_energy
from vmcnet.updates.energy_scale import (
    dirichlet_rayleigh_quotient,
    generator_on_tangent,
    rayleigh_quotient,
    tangent_values_and_dirichlet,
)

NELEC, NDIM = 2, 3
D = NELEC * NDIM


def _log_psi_apply(params, x):
    """Evaluate log psi for one walker (nelec, 3) or a batch (nchains, nelec, 3)."""
    quad = jnp.sum(x**2, axis=(-2, -1))
    lin = jnp.sum(params["b"] * x, axis=(-2, -1))
    return -0.5 * params["a"] * quad + lin


def _local_energy_fn(params, x):
    kinetic = create_laplacian_kinetic_energy(_log_psi_apply)
    return kinetic(params, x) + 0.5 * jnp.sum(x**2)


def _params():
    return {"a": jnp.array(1.0), "b": jnp.zeros((NELEC, NDIM))}


def _samples(n=4000, seed=0):
    # |psi|^2 = exp(-|x|^2): each coordinate is N(0, 1/2).
    key = jax.random.PRNGKey(seed)
    return jax.random.normal(key, (n, NELEC, NDIM)) * jnp.sqrt(0.5)


def _direction(a, b):
    return {"a": jnp.array(a), "b": jnp.asarray(b, dtype=jnp.float32)}


def test_linear_response_gives_exact_eigenvalue_along_a():
    """Test that an eigenfunction gives cov(f, Lf) / var(f) = 2 with no noise."""
    params, x = _params(), _samples()
    u = _direction(1.0, jnp.zeros((NELEC, NDIM)))
    f, _ = tangent_values_and_dirichlet(_log_psi_apply, params, u, x)
    lf = generator_on_tangent(_local_energy_fn, params, u, x)
    np.testing.assert_allclose(rayleigh_quotient(f, lf), 2.0, rtol=1e-3)


def test_linear_response_gives_exact_eigenvalue_along_b():
    """Test that a degree-1 tangent function has energy scale exactly 1."""
    params, x = _params(), _samples()
    b = jax.random.normal(jax.random.PRNGKey(1), (NELEC, NDIM))
    u = _direction(0.0, b)
    f, _ = tangent_values_and_dirichlet(_log_psi_apply, params, u, x)
    lf = generator_on_tangent(_local_energy_fn, params, u, x)
    np.testing.assert_allclose(rayleigh_quotient(f, lf), 1.0, rtol=1e-3)


def test_dirichlet_form_matches_eigenvalues():
    """1/2 E|grad f|^2 / var(f) estimates the same number without any Laplacian."""
    params, x = _params(), _samples(n=20000)
    for u, expected in [
        (_direction(1.0, jnp.zeros((NELEC, NDIM))), 2.0),
        (_direction(0.0, jnp.ones((NELEC, NDIM))), 1.0),
    ]:
        f, half_grad_sq = tangent_values_and_dirichlet(_log_psi_apply, params, u, x)
        np.testing.assert_allclose(
            dirichlet_rayleigh_quotient(f, half_grad_sq), expected, rtol=0.05
        )


def test_mixed_direction_is_variance_weighted_mean_of_eigenvalues():
    """Along a mix of modes the energy scale is the variance-weighted eigenvalue."""
    params, x = _params(), _samples(n=20000)
    b = 0.7 * jnp.ones((NELEC, NDIM))
    u = _direction(1.0, b)
    var_a = D / 8.0  # var(|x|^2 / 2)
    var_b = float(jnp.sum(b**2)) / 2.0  # var(b . x)
    expected = (2.0 * var_a + 1.0 * var_b) / (var_a + var_b)

    f, half_grad_sq = tangent_values_and_dirichlet(_log_psi_apply, params, u, x)
    lf = generator_on_tangent(_local_energy_fn, params, u, x)
    np.testing.assert_allclose(rayleigh_quotient(f, lf), expected, rtol=0.05)
    np.testing.assert_allclose(
        dirichlet_rayleigh_quotient(f, half_grad_sq), expected, rtol=0.05
    )


def test_finite_difference_of_local_energy_matches_linear_response():
    """E_L(theta + s u) - E_L(theta) on the same walkers is s * L f to first order."""
    params, x = _params(), _samples()
    u = _direction(1.0, 0.3 * jnp.ones((NELEC, NDIM)))
    s = 1e-3
    shifted = jax.tree_util.tree_map(lambda p, d: p + s * d, params, u)
    batched_e = jax.vmap(_local_energy_fn, in_axes=(None, 0))
    delta_e = batched_e(shifted, x) - batched_e(params, x)

    f, _ = tangent_values_and_dirichlet(_log_psi_apply, params, u, x)
    lf = generator_on_tangent(_local_energy_fn, params, u, x)
    np.testing.assert_allclose(
        rayleigh_quotient(s * f, delta_e), rayleigh_quotient(f, lf), rtol=2e-2
    )


def test_batched_evaluation_matches_unbatched():
    """Test that chunking the walkers does not change any per-walker value."""
    params, x = _params(), _samples(n=103)
    u = _direction(1.0, 0.3 * jnp.ones((NELEC, NDIM)))
    f, g = tangent_values_and_dirichlet(_log_psi_apply, params, u, x)
    f_b, g_b = tangent_values_and_dirichlet(_log_psi_apply, params, u, x, batch_size=16)
    lf = generator_on_tangent(_local_energy_fn, params, u, x)
    lf_b = generator_on_tangent(_local_energy_fn, params, u, x, batch_size=16)
    np.testing.assert_allclose(f, f_b, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g, g_b, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lf, lf_b, rtol=1e-5, atol=1e-6)
