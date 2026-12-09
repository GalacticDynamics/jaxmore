---
hide:
  - navigation
  - toc
---

# jaxmore

**There's more to JAX.**

jaxmore is a small set of tools that JAX leaves out. A `vmap` that maps some
keyword arguments and broadcasts others. A `while_loop` you can differentiate in
reverse mode. A `jit` that needs no `static_argnums`. A single call that loops
over a batch the way you pick: vectorized, scanned, or chosen by platform. Each
one takes a function and returns a function, so they drop into code you already
have.

```bash
pip install jaxmore
```

![Kepler's equation solved for three eccentricities with vmap, and its derivative from jax.grad through a bounded while loop, matching the closed form.](_static/kepler-light.svg#only-light)
![Kepler's equation solved for three eccentricities with vmap, and its derivative from jax.grad through a bounded while loop, matching the closed form.](_static/kepler-dark.svg#only-dark)

_Kepler's equation, solved inside `bounded_while_loop`, mapped with `vmap` and
differentiated with `jax.grad`. The dots are the closed form. The code is in the
[Quick start](start/quickstart.md), and
[`make_figures.py`](https://github.com/GalacticDynamics/jaxmore/blob/main/docs/_static/make_figures.py)
draws the figure._

## Quick examples

Each example runs when the docs are built, so the output is what the current
code prints.

=== "vmap"

    `vmap` maps some keyword arguments and broadcasts others, which `jax.vmap`
    cannot.

    ```python exec="1" source="above" result="text" session="index-vmap"
    import jax.numpy as jnp
    from jaxmore import vmap


    def h(x, *, a, b):
        return x * a + b


    # `a` is mapped along axis 0, `b` is broadcast.
    vh = vmap(h, in_kw={"a": 0, "b": None})
    print(vh(jnp.ones(3), a=jnp.array([1.0, 2.0, 3.0]), b=10.0))
    ```

=== "loop"

    `loop` maps a function over a batch with the strategy you choose.

    ```python exec="1" source="above" result="text" session="index-loop"
    import jax.numpy as jnp
    import jaxmore as jm
    from jaxmore import loop_strategies as ls


    def norm_t(x, t):
        return jnp.linalg.norm(x) * t


    x = jnp.array([[3.0, 4.0], [6.0, 8.0]])
    t = jnp.array([1.0, 2.0])

    # `Scan` could be `Vectorize` or `Determine` without touching `norm_t`.
    print(jm.loop(ls.Scan, norm_t, signature="(n),()->()")(x, t))
    ```

=== "bounded_while_loop"

    `bounded_while_loop` is a `while` loop that `jax.grad` can differentiate.

    ```python exec="1" source="above" result="text" session="index-while"
    import jax
    from jaxmore import bounded_while_loop


    def double_until(x, limit):
        return bounded_while_loop(lambda v: v < limit, lambda v: v * 2, x, max_steps=20)


    # The loop doubles 1.0 three times before it reaches 7.0, so the
    # derivative with respect to x is 2**3.
    print(jax.grad(double_until)(1.0, 7.0))
    ```

=== "filter_jit"

    `filter_jit` is `jax.jit` without `static_argnums`.

    ```python exec="1" source="above" result="text" session="index-jit"
    import jax.numpy as jnp
    from jaxmore import filter_jit


    @filter_jit
    def scale(x, *, factor, label):
        return {"label": label, "y": x * factor}


    # `x` is traced; `factor` and `label` are static.
    print(scale(jnp.arange(3.0), factor=2, label="double"))
    ```

=== "structured"

    `structured` keeps arrays at the boundary and structure inside.

    ```python exec="1" source="above" result="text" session="index-structured"
    from jaxmore import structured


    @structured(ins=lambda xy: {"x": xy[0], "y": xy[1]}, outs=lambda d: d["x"] + d["y"])
    def add_parts(pt):
        return pt


    print(add_parts((1, 2)))
    ```

[Quick start](start/quickstart.md) runs a longer first example.

## Where to start

- **Not sure whether it fits your problem.** Match your situation against a
  table: [Is jaxmore right for you?](start/is-it-right.md).
- **Want a first result in a minute.** [Quick start](start/quickstart.md).
- **Want to learn by building something.** Solve Kepler's equation for a batch
  of orbits and differentiate through the solver:
  [Solve and differentiate Kepler's equation](tutorials/kepler.md). To train a
  network, go to [Train a small network](tutorials/train-a-regressor.md).
- **Know what you need to do.** The [how-to guides](how-to/index.md) each do one
  thing.

## The documentation

<div class="grid cards" markdown>

- **[Start](start/what-it-does.md)**<br> What jaxmore adds to JAX, whether it
  fits your problem, and a first run.

- **[Tutorials](tutorials/index.md)**<br> Two lessons you follow from start to
  finish: a batched solver, and a trained network.

- **[How-to guides](how-to/index.md)**<br> One task each: map keyword arguments,
  choose a loop strategy, avoid recompiling, mask a loss.

- **[Explanation](explanation/index.md)**<br> Why `filter_jit` recompiles, why
  batches are padded, and how `bounded_while_loop` works.

- **[Reference](reference/index.md)**<br> Every public function and class, and
  the exact text of the errors they raise.

</div>

## Why jaxmore?

Each piece fills a gap you meet when a JAX program grows:

- **Keyword arguments that differ in how they map.** `jax.vmap` maps every
  keyword argument along axis 0. `vmap` here lets you map, broadcast or ignore
  each one.
- **Loops you must differentiate.** `bounded_while_loop` runs as a fixed-length
  `lax.scan`, so reverse mode works.
- **Arguments that are not arrays.** `filter_jit` traces the array leaves and
  treats every other leaf as static, so strings, numbers and functions need no
  declaration.
- **One function, several loop strategies.** `loop` picks how to map over a
  batch, so you can change from vectorized to sequential without rewriting the
  function.
- **Training loops that scan.** `jaxmore.nn` scans over epochs and batches, and
  pads and masks the last batch for you.
