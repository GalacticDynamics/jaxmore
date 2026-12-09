# How to differentiate through a while loop

This guide shows you how to write a loop that `jax.grad` can differentiate in
reverse mode, with `bounded_while_loop`. It stops when the condition fails, like
a `while` loop, and gives up after `max_steps`.

If you have a loop of the form `while cond(x): x = body(x)`, pass the condition,
the body, the starting value and a bound. The condition returns a boolean scalar
that says whether to continue.

```python exec="1" source="above" result="text" session="how-to-differentiate-a-while-loop"
import jax
import jax.numpy as jnp
from jaxmore import bounded_while_loop


def double_until(x, limit):
    return bounded_while_loop(lambda v: v < limit, lambda v: v * 2, x, max_steps=20)


print(double_until(jnp.asarray(1.0), 7.0))
```

The result is differentiable:

```python exec="1" source="above" result="text" session="how-to-differentiate-a-while-loop"
print(jax.grad(double_until)(1.0, 7.0))
```

If the carry is a pytree, use a pytree. The condition and the body take the
whole carry.

```python exec="1" source="above" result="text" session="how-to-differentiate-a-while-loop"
def cond(state):
    x, _ = state
    return x < 3


def body(state):
    x, y = state
    return x + 1, y * 2


print(bounded_while_loop(cond, body, (jnp.asarray(0), jnp.asarray(1)), max_steps=5))
```

If you pick a `max_steps` that is too small, the loop raises a `RuntimeError` at
run time, because the condition still holds after the last step. Raise
`max_steps`, or check that the loop can reach the condition:

```python exec="1" source="above" result="text" session="how-to-differentiate-a-while-loop"
try:
    bounded_while_loop(lambda v: v < 100, lambda v: v + 1, jnp.asarray(0), max_steps=3)
except RuntimeError as err:
    print("exceeded max_steps" in str(err))
```

If you would rather have the carry after exactly `max_steps` steps than an
error, pass `check_termination=False`:

```python exec="1" source="above" result="text" session="how-to-differentiate-a-while-loop"
print(
    bounded_while_loop(
        lambda v: v < 100,
        lambda v: v + 1,
        jnp.asarray(0),
        max_steps=3,
        check_termination=False,
    )
)
```

!!! tip "See also"

    - [About `bounded_while_loop`](../explanation/bounded-while-loop.md) for how the loop is built and what the
      error check depends on.
    - [Errors and warnings](../reference/errors.md) for the exact message.
    - [Solve and differentiate Kepler's equation for a batch of orbits](../tutorials/kepler.md) for a worked solver.
