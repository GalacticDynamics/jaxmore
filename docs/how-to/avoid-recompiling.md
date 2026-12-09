# How to avoid recompiling a `filter_jit` function

This guide shows you how to keep a `filter_jit` function from compiling again on
every call. A call reuses an earlier compiled program when the array leaves have
the same shapes and dtypes and every other leaf compares equal to the earlier
one.

```python exec="1" source="above" session="how-to-avoid-recompiling"
import jax.numpy as jnp
from jaxmore import filter_jit


traces = []  # one entry each time `step` is traced, which means compiled


@filter_jit
def step(x, lr):
    traces.append(lr)
    return x - lr * x
```

If a number changes from call to call, pass it as an array. A Python float is
static, so each new value compiles again; an array is traced. The list `traces`
counts the compilations:

```python exec="1" source="above" result="text" session="how-to-avoid-recompiling"
x = jnp.ones(3)
for lr in (0.1, 0.2):  # static floats: a new value compiles again
    step(x, lr)
print(len(traces))

traces.clear()
for lr in (jnp.asarray(0.1), jnp.asarray(0.2)):  # arrays: traced, one program
    step(x, lr)
print(len(traces))
```

If you pass a function, pass the same object each time. Functions compare by
identity, so a lambda or a `functools.partial` built on each call is a new
object every time and never hits the cache. Use a module-level function instead,
or an `equinox.Partial`, which `filter_jit` flattens like any other pytree.

If a static leaf cannot be hashed, such as a `set`, `filter_jit` raises a
`TypeError` that names it. If you want the call to run without jit instead, wrap
with `fallback="eager"`:

```python exec="1" source="above" result="text" session="how-to-avoid-recompiling"
@filter_jit
def label_of(x, *, label):
    return x, label


try:
    label_of(jnp.ones(2), label={"a"})
except TypeError as err:
    print(err)

lenient = filter_jit(lambda x, *, label: (x, label), fallback="eager")
print(lenient(jnp.ones(2), label={"a"}))
```

!!! tip "See also"

    - [About the `filter_jit` compile cache](../explanation/filter-jit-cache.md) for what the compile cache is keyed on.
    - [Errors and warnings](../reference/errors.md) for the message and its fixes.
