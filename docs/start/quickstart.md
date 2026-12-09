# Quick start

This page installs jaxmore and solves Kepler's equation for a batch of orbits in
one call. It takes about a minute.

```bash
pip install jaxmore
```

Kepler's equation, `E - e sin(E) = M`, gives the eccentric anomaly `E` of an
orbit from its mean anomaly `M` and eccentricity `e`. Newton's method solves it
by repeating one update until the residual is small. `bounded_while_loop` is
that `while` loop, written so JAX can also differentiate through it.

```python exec="1" source="above" session="start-quickstart"
import jax.numpy as jnp
from jaxmore import bounded_while_loop, vmap


def kepler(M, e, *, tol=1e-5):
    def residual(E):
        return E - e * jnp.sin(E) - M

    def cond(E):
        return jnp.abs(residual(E)) > tol

    def body(E):
        return E - residual(E) / (1 - e * jnp.cos(E))

    return bounded_while_loop(cond, body, M + e * jnp.sin(M), max_steps=20)
```

`kepler` solves one orbit. `vmap` maps it over five.

```python exec="1" source="above" result="text" session="start-quickstart"
M = jnp.linspace(0.1, 6.0, 5)
e = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])

E = vmap(kepler)(M, e)
print(E)
```

The residual of each solution is close to zero:

```python exec="1" source="above" result="text" session="start-quickstart"
print(E - e * jnp.sin(E) - M)
```

To learn how this was built, and to differentiate through it, continue to
[Solve and differentiate Kepler's equation for a batch of orbits](../tutorials/kepler.md).
