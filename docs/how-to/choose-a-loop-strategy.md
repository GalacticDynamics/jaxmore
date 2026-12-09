# How to choose a loop strategy

This guide shows you how to map a function over the batch dimensions of its
arguments with `jaxmore.loop`, and how to change the way it loops. You write the
function for one batch element. `loop` takes the strategy first.

```python exec="1" source="above" session="how-to-choose-a-loop-strategy"
import jax.numpy as jnp
import jaxmore as jm
from jaxmore import loop_strategies as ls


def norm_t(x, t):
    return jnp.linalg.norm(x) * t


x = jnp.array([[3.0, 4.0], [6.0, 8.0]])
t = jnp.array([1.0, 2.0])
```

If you want one `jax.vmap` per batch dimension, use `Vectorize`. If you want a
sequential loop that keeps memory to that of one call, use `Scan`. If you do not
want to decide, use `Determine`, which runs `Scan` on CPU and `Vectorize`
elsewhere.

```python exec="1" source="above" result="text" session="how-to-choose-a-loop-strategy"
for strategy in (ls.Vectorize, ls.Scan, ls.Determine):
    print(jm.loop(strategy, norm_t, signature="(n),()->()")(x, t))
```

If the function is already batched, use `NoLoop`, which returns it unchanged.

If a library dispatches on the strategy and needs a tag for `jax.vmap`, use
`VMap`. It runs as `Vectorize` does.

To say which trailing dimensions of each argument belong to one element, pass a
`signature` like `"(n),()->()"`. Without one, every argument is a scalar per
element. Dimensions to the left of the core dimensions are batch dimensions, and
they broadcast, so a scalar `t` is shared by every element:

```python exec="1" source="above" result="text" session="how-to-choose-a-loop-strategy"
print(jm.loop(ls.Scan, norm_t, signature="(n),()->()")(x, 2.0))
```

If your arguments are pytrees, pass them as they are. Keyword arguments are not
mapped. They go to every call unchanged.

```python exec="1" source="above" result="text" session="how-to-choose-a-loop-strategy"
def energy(w, *, scale):
    q, p = w
    return {"energy": scale * (q**2 + p**2)}


w = (jnp.array([1.0, 2.0]), jnp.array([0.0, 1.0]))
print(jm.loop(ls.VMap, energy)(w, scale=2.0))
```

!!! tip "See also"

    - [About loop strategies](../explanation/loop-strategies.md) for why strategies are tags and what each one
      costs.
    - [API reference](../reference/api.md) for the signature syntax and the errors `loop` raises.
    - [How to map some keyword arguments and broadcast others](map-keyword-arguments.md) if you need to map keyword arguments.
