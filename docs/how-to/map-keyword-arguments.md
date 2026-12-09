# How to map some keyword arguments and broadcast others

This guide shows you how to control, per keyword argument, how `jaxmore.vmap`
maps it. `jax.vmap` maps every keyword argument along axis 0, and raises if one
is a scalar.

The examples use this function:

```python exec="1" source="above" session="how-to-map-keyword-arguments"
import jax.numpy as jnp
from jaxmore import vmap


def h(x, *, a, b):
    return x * a + b
```

If you want to name the keywords that are mapped or broadcast, pass `in_kw` as a
mapping from name to axis. `None` broadcasts the keyword. Keywords you leave out
are mapped along axis 0.

```python exec="1" source="above" result="text" session="how-to-map-keyword-arguments"
vh = vmap(h, in_kw={"a": 0, "b": None})
print(vh(jnp.ones(3), a=jnp.array([1.0, 2.0, 3.0]), b=10.0))
```

If you want every keyword broadcast, pass `in_kw=True` and
`default_kw_axis=None`.

```python exec="1" source="above" result="text" session="how-to-map-keyword-arguments"
vh = vmap(h, in_kw=True, default_kw_axis=None)
print(vh(jnp.ones(3), a=2.0, b=10.0))
```

If you have constants that every call uses, fix them with `static_args` and
`static_kw`. They are closed over, so they never cross the `jax.jit` boundary.

```python exec="1" source="above" result="text" session="how-to-map-keyword-arguments"
def mul(factor, x, *, offset):
    return factor * x + offset


vmul = vmap(mul, static_args=(3.0,), static_kw={"offset": 1.0})
print(vmul(jnp.arange(4.0)))
```

If you want the function compiled before it is mapped, pass `jit=True`. To pass
options to `jax.jit`, give a dict instead.

```python exec="1" source="above" result="text" session="how-to-map-keyword-arguments"
vmul = vmap(mul, static_args=(3.0,), static_kw={"offset": 1.0}, jit=True)
print(vmul(jnp.arange(4.0)))
```

!!! tip "See also"

    - [API reference](../reference/api.md) for every argument of `vmap`, and the three paths the
      keyword handling takes.
    - [How to choose a loop strategy](choose-a-loop-strategy.md) if you want to map over batch dimensions with a
      strategy other than `vmap`.
