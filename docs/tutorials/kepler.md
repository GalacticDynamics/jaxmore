# Solve and differentiate Kepler's equation for a batch of orbits

In this tutorial we will write a solver for Kepler's equation, map it over a
batch of orbits, take its derivative with respect to the eccentricity, and
compile it. We will use `bounded_while_loop`, `vmap` and `filter_jit`, and the
only thing you need is jaxmore installed.

Kepler's equation is `E - e sin(E) = M`. It gives the eccentric anomaly `E` of
an orbit from its mean anomaly `M` and eccentricity `e`, and it has no
closed-form solution for `E`.

## Write one Newton step

Newton's method solves the equation by repeating one update. First we write the
residual, which is zero at the solution, and the update, for a single orbit.

```python exec="1" source="above" result="text" session="tutorials-kepler"
import jax
import jax.numpy as jnp


def residual(E, M, e):
    return E - e * jnp.sin(E) - M


def newton_step(E, M, e):
    return E - residual(E, M, e) / (1 - e * jnp.cos(E))


M0, e0 = jnp.asarray(1.0), jnp.asarray(0.5)
E0 = M0 + e0 * jnp.sin(M0)  # a starting guess

print(residual(E0, M0, e0))
print(residual(newton_step(E0, M0, e0), M0, e0))
```

Notice that one step took the residual from the first number to a much smaller
second one. We need to repeat the step until the residual is small enough.

## Repeat it with `bounded_while_loop`

`bounded_while_loop` takes a condition, a body and a starting value, like a
`while` loop. It also takes `max_steps`, the most iterations it will run. Now we
write the solver for one orbit.

```python exec="1" source="above" result="text" session="tutorials-kepler"
from jaxmore import bounded_while_loop


def kepler(M, e, *, tol=1e-5, max_steps=20):
    def cond(E):
        return jnp.abs(residual(E, M, e)) > tol

    def body(E):
        return newton_step(E, M, e)

    return bounded_while_loop(cond, body, M + e * jnp.sin(M), max_steps=max_steps)


E1 = kepler(M0, e0)
print(E1)
print(residual(E1, M0, e0))
```

The residual is now below the tolerance `tol`, which we set to `1e-5`.

## Map it over a batch with `vmap`

`kepler` solves one orbit. We use `jaxmore.vmap` to solve five at once, passing
arrays for `M` and `e`.

```python exec="1" source="above" result="text" session="tutorials-kepler"
from jaxmore import vmap

M = jnp.linspace(0.1, 6.0, 5)
e = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])

E = vmap(kepler)(M, e)
print(E)
print(residual(E, M, e))
```

Notice that all five residuals are small. Each orbit in the batch stops updating
once its own condition is false.

## Differentiate with respect to the eccentricity

Now we take the derivative of `E` with respect to `e`. This is where
`bounded_while_loop` matters: `jax.grad` differentiates through it in reverse
mode. `argnums=1` selects `e`.

```python exec="1" source="above" result="text" session="tutorials-kepler"
dE_de = jax.grad(kepler, argnums=1)(M0, e0)
print(dE_de)
```

Kepler's equation also gives this derivative in closed form,
`dE/de = sin(E) / (1 - e cos(E))`. Let's compare.

```python exec="1" source="above" result="text" session="tutorials-kepler"
exact = jnp.sin(E1) / (1 - e0 * jnp.cos(E1))
print(exact)
print(abs(dE_de - exact))
```

The difference between the two is small, about the size of the tolerance we gave
the solver. To get the derivative for the whole batch, we map the gradient with
`vmap`:

```python exec="1" source="above" result="text" session="tutorials-kepler"
print(vmap(jax.grad(kepler, argnums=1))(M, e))
```

## Compile it with `filter_jit`

Last, we compile the batched solver. `tol` and `max_steps` are plain Python
values, not arrays, and `jax.jit` would need us to declare them with
`static_argnums`. `filter_jit` treats every non-array argument as static for us.

```python exec="1" source="above" result="text" session="tutorials-kepler"
from jaxmore import filter_jit


@filter_jit
def solve_all(M, e, *, tol, max_steps):
    return vmap(kepler, static_kw={"tol": tol, "max_steps": max_steps})(M, e)


E_tight = solve_all(M, e, tol=1e-6, max_steps=30)
print(E_tight)
print(residual(E_tight, M, e))
```

We now hold a compiled solver for a batch of orbits, built from three calls, and
we can ask it for a derivative.

## Where next

- Choose between vectorized and sequential loops in
  [How to choose a loop strategy](../how-to/choose-a-loop-strategy.md).
- Differentiate through a loop that may not stop in
  [How to differentiate through a while loop](../how-to/differentiate-a-while-loop.md).
- Learn when a `filter_jit` function compiles again in
  [How to avoid recompiling a `filter_jit` function](../how-to/avoid-recompiling.md).
- Read how `bounded_while_loop` works in
  [About `bounded_while_loop`](../explanation/bounded-while-loop.md).
- Look up every argument in the [API reference](../reference/api.md).
