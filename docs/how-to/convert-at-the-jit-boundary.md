# How to convert between objects and arrays at a jit boundary

This guide shows you how to write a function that takes and returns plain arrays
but works on structured objects inside, with `structured`. The processors you
give it run whenever the function runs, and inside the trace when it is
compiled.

The examples use dicts and tuples where you would use your own classes.

If you want to convert the first positional argument, pass a callable as `ins`.

```python exec="1" source="above" result="text" session="how-to-convert-at-the-jit-boundary"
from jaxmore import structured


@structured(ins=lambda x: {"value": x})
def increment(obj):
    return obj["value"] + 1


print(increment(3))
```

If you want one conversion per positional argument, pass a tuple of callables in
the first slot of `ins`, in declaration order. Use `None` to skip an argument.

```python exec="1" source="above" result="text" session="how-to-convert-at-the-jit-boundary"
to_point = lambda xy: {"x": xy[0], "y": xy[1]}
to_vec = lambda xy: {"dx": xy[0], "dy": xy[1]}


@structured(ins=((to_point, to_vec),))
def translate(pt, v):
    return {"x": pt["x"] + v["dx"], "y": pt["y"] + v["dy"]}


print(translate((1, 2), (10, 20)))
```

If the function takes `*args`, put one callable in the second slot. It is
applied to each value.

```python exec="1" source="above" result="text" session="how-to-convert-at-the-jit-boundary"
@structured(ins=((), lambda v: {"val": v}))
def collect(*args):
    return tuple(a["val"] for a in args)


print(collect(1, 2, 4))
```

If the function has keyword-only parameters, name them in a dict in the third
slot. If it takes `**kwargs`, put one callable in the fourth.

```python exec="1" source="above" result="text" session="how-to-convert-at-the-jit-boundary"
@structured(ins=((), None, {"cfg": lambda d: {**d, "ready": True}}))
def init(x, *, cfg):
    return cfg["ready"], x


print(init(5, cfg={"name": "test"}))
```

If you want to convert the return value, pass `outs`. A single callable receives
the whole value. A tuple is applied element by element, and `None` passes an
element through.

```python exec="1" source="above" result="text" session="how-to-convert-at-the-jit-boundary"
@structured(outs=(lambda d: d["val"], None, lambda d: d["val"]))
def multi_out():
    return ({"val": 10}, 2, {"val": 103})


print(multi_out())
```

If you want the processors to run inside the compiled function, apply `jax.jit`
outside `structured`:

```python exec="1" source="above" result="text" session="how-to-convert-at-the-jit-boundary"
import jax
import jax.numpy as jnp


@jax.jit
@structured(ins=(lambda x: {"val": x},), outs=lambda d: d["val"])
def jit_func(obj):
    return {"val": obj["val"] + jnp.asarray(1)}


print(int(jit_func(jnp.asarray(4))))
```

!!! tip "See also"

    - [API reference](../reference/api.md) for the four slots of `ins` and what a length mismatch in
      `outs` raises.
    - [Errors and warnings](../reference/errors.md) for the exact messages.
