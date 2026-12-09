# How to raise an error from jitted code with `error_if`

This guide shows you how to stop a computation with a message when a condition
on a traced value is true. A Python `if` cannot do this under `jax.jit`, because
the value is not known while JAX traces the function. `error_if` checks the
value when the compiled program runs.

## Check a value and pass it on

`error_if(value, condition, msg)` returns `value` and raises when `condition` is
true. Put it where the value is used, so the check sits on the path the value
takes.

```python exec="1" source="above" result="text" session="how-to-error-if"
import jax
import jax.numpy as jnp
from jaxmore import error_if


def safe_sqrt(x):
    return jnp.sqrt(error_if(x, x < 0, "safe_sqrt needs x >= 0"))


print(safe_sqrt(jnp.array(4.0)))
```

## Catch the error

The error is always a `jax.errors.JaxRuntimeError`. Called outside `jax.jit`,
its text is your message. Under `jax.jit` JAX wraps it, and your message ends
the text.

```python exec="1" source="above" result="text" session="how-to-error-if"
fast_sqrt = jax.jit(safe_sqrt)

for f in (safe_sqrt, fast_sqrt):
    try:
        f(jnp.array(-1.0))
    except jax.errors.JaxRuntimeError as e:
        print(str(e).strip().splitlines()[-1])
```

## Use it under `vmap` and `grad`

`error_if` works inside `jax.vmap` and `jax.grad`. With `vmap`, one bad element
in the batch raises. With `grad`, the derivative passes through it.

```python exec="1" source="above" result="text" session="how-to-error-if"
try:
    jax.vmap(safe_sqrt)(jnp.array([1.0, -4.0, 9.0]))
except jax.errors.JaxRuntimeError as e:
    print(str(e).strip().splitlines()[-1])

print(jax.grad(safe_sqrt)(jnp.array(4.0)))
```

## Pass an array condition

When `condition` is an array, the error is raised if any element is true.

```python exec="1" source="above" result="text" session="how-to-error-if"
@jax.jit
def check_all(x):
    return error_if(x, x < 0, "some element is negative")


print(check_all(jnp.array([1.0, 2.0])))
try:
    check_all(jnp.array([1.0, -2.0]))
except jax.errors.JaxRuntimeError as e:
    print(str(e).strip().splitlines()[-1])
```

## Turn the check off

Pass `on_error="off"` to skip the check, with no callback in the compiled
program. The value passes through, and here the square root of a negative number
is `nan`.

```python exec="1" source="above" result="text" session="how-to-error-if"
def unchecked_sqrt(x):
    return jnp.sqrt(error_if(x, x < 0, "unused", on_error="off"))


print(unchecked_sqrt(jnp.array(-1.0)))
```

## Related pages

- [API reference](../reference/api.md) for the signature of `error_if` and how
  it compares with `equinox.error_if`.
- [Errors and warnings](../reference/errors.md) for the errors `jaxmore` raises
  itself.
