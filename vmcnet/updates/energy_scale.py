"""Energy scale of the Hamiltonian along a parameter-space direction.

A SPRING/SR update moves log|psi| by f = J u, the tangent function of a parameter
direction u. To first order the local energy at a fixed walker then changes by L f,
where

    L f = -1/2 lap f - grad(log psi) . grad f

is the generator of the |psi|^2 diffusion (for an exact eigenstate it is unitarily
equivalent to H - E). L is what couples one optimizer step to the next: the residual
the next step sees is the old one plus L applied to the function-space move. The
Rayleigh quotient

    h(u) = <f, L f> / <f, f>,   inner products under |psi|^2, f centred,

is the energy scale (in Hartree) the optimizer's linear dynamics feel along u. A
learning rate eta has units of 1/Hartree; eta * h is the dimensionless step of the
equivalent Kaczmarz++ iteration on a static linear system.

Two estimators of h are provided:

- linear response: cov(f, L f) / var(f), with L f computed as the forward-mode
  derivative of the local energy with respect to the parameters along u. This is the
  reference estimator; a finite difference of the local energies along an actual step
  reduces to it (see `rayleigh_quotient`).
- Dirichlet form: (1/2) E|grad_x f|^2 / var(f), which equals the first by integration
  by parts and needs no Laplacian (a gradient of a JVP).

NODES. The integration by parts needs psi^2 f grad f to vanish on the boundary. For a
nodeless (bosonic) state it does and the two estimators agree. For a fermionic state
any direction that moves the nodal surface has f = (d psi / d theta) / psi ~ 1/d at
distance d from the node, so psi^2 |grad f|^2 ~ 1/d^2 is not integrable: the Dirichlet
form has infinite expectation and its sample value is biased upward and grows with the
sample size. <f, L f> = <d psi|(H - E_L)|d psi> stays finite. On molecules use the
linear-response estimator; the Dirichlet value is a diagnostic only. Even the
linear-response numerator and var(f) have infinite variance near nodes (the usual
heavy tail of SR matrix elements), so pool over many walkers.

On walkers that are independent of u the linear-response and finite-difference values
estimate the same number. On the walkers used to *build* u (an SR step interpolates
the sampled local energies) they are in-sample quantities.
"""

from typing import Any, Callable, Optional, Tuple

import jax
import jax.numpy as jnp

from vmcnet.utils.typing import Array, P


def _map_over_walkers(
    fn: Callable[[Array], Any], positions: Array, batch_size: Optional[int]
) -> Any:
    """Apply a single-walker function to every walker, optionally in chunks."""
    if batch_size is None:
        return jax.vmap(fn)(positions)
    return jax.lax.map(fn, positions, batch_size=batch_size)


def tangent_values_and_dirichlet(
    log_psi_apply: Callable[[P, Array], Array],
    params: P,
    direction: P,
    positions: Array,
    batch_size: Optional[int] = None,
) -> Tuple[Array, Array]:
    """Evaluate f = J u and (1/2)|grad_x f|^2 at every walker.

    Args:
        log_psi_apply: (params, single walker x) -> log|psi(x)| (a scalar).
        params: model parameters.
        direction: params-shaped direction u.
        positions: walker positions, shape (nchains, ...).
        batch_size: if given, walkers are processed in chunks of this size.

    Returns:
        Tuple (f, half_grad_sq), each of shape (nchains,). f is NOT centred.
    """

    def tangent(x: Array) -> Array:
        return jax.jvp(lambda p: log_psi_apply(p, x), (params,), (direction,))[1]

    def one_walker(x: Array) -> Tuple[Array, Array]:
        f, grad_f = jax.value_and_grad(tangent)(x)
        return f, 0.5 * jnp.sum(grad_f**2)

    return _map_over_walkers(one_walker, positions, batch_size)


def generator_on_tangent(
    local_energy_fn: Callable[[P, Array], Array],
    params: P,
    direction: P,
    positions: Array,
    batch_size: Optional[int] = None,
) -> Array:
    """Evaluate L f at every walker as the parameter-JVP of the local energy.

    Args:
        local_energy_fn: (params, single walker x) -> local energy (a scalar).
        params: model parameters.
        direction: params-shaped direction u.
        positions: walker positions, shape (nchains, ...).
        batch_size: if given, walkers are processed in chunks of this size.

    Returns:
        d/ds E_L(params + s u; x) at s = 0 for every walker, shape (nchains,).
    """

    def one_walker(x: Array) -> Array:
        return jax.jvp(lambda p: local_energy_fn(p, x), (params,), (direction,))[1]

    return _map_over_walkers(one_walker, positions, batch_size)


def rayleigh_quotient(f: Array, lf: Array) -> Array:
    """Sample estimate of <f, L f> / <f, f> = cov(f, L f) / var(f).

    Also the right reduction for a finite difference: pass the predicted move of
    log|psi| as `f` and the observed change of the local energies as `lf`.
    """
    f_c = f - jnp.mean(f)
    return jnp.mean(f_c * (lf - jnp.mean(lf))) / jnp.mean(f_c**2)


def dirichlet_rayleigh_quotient(f: Array, half_grad_sq: Array) -> Array:
    """Sample estimate of (1/2) E|grad f|^2 / var(f).

    Valid for nodeless states only; see the module docstring.
    """
    return jnp.mean(half_grad_sq) / jnp.mean((f - jnp.mean(f)) ** 2)
