<p align="center">
  <img alt="jaxmore" src="https://raw.githubusercontent.com/GalacticDynamics/jaxmore/main/docs/_static/favicon.svg" width="150" />
</p>

<h1 align="center"> jaxmore </h1>
<h3 align="center">There's more to JAX.</h3>

<p align="center">
    <a href="https://pypi.org/project/jaxmore/"> <img alt="PyPI version" src="https://img.shields.io/pypi/v/jaxmore" /> </a>
    <a href="https://pypi.org/project/jaxmore/"> <img alt="PyPI platforms" src="https://img.shields.io/pypi/pyversions/jaxmore" /> </a>
    <a href="https://github.com/GalacticDynamics/jaxmore/actions"> <img alt="Actions status" src="https://github.com/GalacticDynamics/jaxmore/workflows/CI/badge.svg" /> </a>
</p>

<p align="center">
  <a href="https://galacticdynamics.github.io/jaxmore/"><b>Documentation</b></a> ·
  <a href="https://galacticdynamics.github.io/jaxmore/start/quickstart/">Quick start</a> ·
  <a href="https://galacticdynamics.github.io/jaxmore/tutorials/">Tutorials</a> ·
  <a href="https://galacticdynamics.github.io/jaxmore/reference/api/">API</a>
</p>

jaxmore is a small set of tools that JAX leaves out. Each one takes a function
and returns a function, so they drop into code you already have.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GalacticDynamics/jaxmore/main/docs/_static/kepler-dark.svg">
    <img alt="Kepler's equation solved for three eccentricities with vmap, and its derivative from jax.grad through a bounded while loop, matching the closed form." src="https://raw.githubusercontent.com/GalacticDynamics/jaxmore/main/docs/_static/kepler-light.svg" width="760">
  </picture>
</p>

_Kepler's equation, solved by Newton's method inside `bounded_while_loop`,
mapped over a batch with `vmap`, and differentiated with `jax.grad`. The dots
are the closed-form derivative. The code is below, and
[`docs/_static/make_figures.py`](docs/_static/make_figures.py) draws the
figure._

## What you get

| Tool                 | The gap in JAX                                                      | What jaxmore does                                                               |
| -------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `vmap`               | `jax.vmap` maps every keyword argument along axis 0.                | Map, broadcast or ignore each keyword argument, and fold in static arguments.   |
| `loop`               | Vectorizing, scanning and mapping are three different calls.        | One call, with the strategy you pick: `Vectorize`, `VMap`, `Scan`, `Determine`. |
| `bounded_while_loop` | `lax.while_loop` has no reverse-mode derivative.                    | A `while` loop with a step limit, run as a `lax.scan`, so `jax.grad` works.     |
| `filter_jit`         | `jax.jit` needs `static_argnums` for anything that is not an array. | Traces the array leaves and treats every other leaf as static.                  |
| `structured`         | Rich objects cannot cross a `jax.jit` boundary.                     | Per-argument and per-return transforms, applied inside the compiled region.     |
| `nn`                 | Training loops are written again for every project.                 | `AbstractScanNNTrainer` scans over epochs and batches, with padding masks.      |

## Install

```bash
pip install jaxmore
```

The `nn` tools need Equinox and Optax to build a model, and a progress bar needs
the `tqdm` extra:

```bash
pip install 'jaxmore[tqdm]'
```

## A first example

Solve Kepler's equation, `E - e sin(E) = M`, for a batch of orbits, and take the
derivative of the solution with respect to the eccentricity `e`. `jax.grad`
cannot differentiate through a `lax.while_loop`, and `bounded_while_loop` is a
loop it can.

```python
import jax
import jax.numpy as jnp
from jaxmore import bounded_while_loop, vmap


def residual(E, M, e):
    return E - e * jnp.sin(E) - M


def kepler(M, e, *, tol=1e-6, max_steps=30):
    def cond(E):
        return jnp.abs(residual(E, M, e)) > tol

    def body(E):  # one Newton step
        return E - residual(E, M, e) / (1 - e * jnp.cos(E))

    return bounded_while_loop(cond, body, M + e * jnp.sin(M), max_steps=max_steps)


M = jnp.array([0.5, 2.0, 5.0])

# Map over `M` and broadcast `e`.
E = vmap(kepler, in_axes=(0, None))(M, 0.5)
print(E)  # [0.88786227 2.3542428  4.5101867 ]

# The derivative with respect to `e`, through the loop.
dE_de = vmap(jax.grad(kepler, argnums=1), in_axes=(0, None))(M, 0.5)
print(dE_de)  # [ 1.133331   0.5236968 -0.8902349]
```

## A short tour

### `vmap`: choose how each keyword argument maps

```python
import jax.numpy as jnp
from jaxmore import vmap


def h(x, *, a, b):
    return x * a + b


# `a` is mapped along axis 0 and `b` is broadcast. `jax.vmap` cannot do this.
vh = vmap(h, in_kw={"a": 0, "b": None})
print(vh(jnp.ones(3), a=jnp.array([1.0, 2.0, 3.0]), b=10.0))  # [11. 12. 13.]
```

`static_args` and `static_kw` fold constants into the function, so they never
cross the `jax.jit` boundary, and `jit=True` compiles the result.

### `loop`: one call, several ways to loop

```python
import jax.numpy as jnp
import jaxmore as jm
from jaxmore import loop_strategies as ls


def norm_t(x, t):
    return jnp.linalg.norm(x) * t


x = jnp.array([[3.0, 4.0], [6.0, 8.0]])
t = jnp.array([1.0, 2.0])

# `Scan` could be `Vectorize`, `VMap` or `Determine` without touching `norm_t`.
print(jm.loop(ls.Scan, norm_t, signature="(n),()->()")(x, t))  # [ 5. 20.]
```

`Determine` picks a strategy from the platform, and `signature` takes a NumPy
generalized-ufunc signature for the core dimensions.

### `bounded_while_loop`: a loop you can differentiate

```python
import jax
from jaxmore import bounded_while_loop


def double_until(x, limit):
    return bounded_while_loop(lambda v: v < limit, lambda v: v * 2, x, max_steps=20)


# The loop doubles 1.0 three times before it reaches 7.0, so d/dx is 2**3.
print(jax.grad(double_until)(1.0, 7.0))  # 8.0
```

### `filter_jit`: `jax.jit` without `static_argnums`

```python
import jax.numpy as jnp
from jaxmore import filter_jit


@filter_jit
def scale(x, *, factor, label):
    return {"label": label, "y": x * factor}


# `x` is traced. `factor` and `label` are static, and may be returned.
print(scale(jnp.arange(3.0), factor=2, label="double"))
# {'label': 'double', 'y': Array([0., 2., 4.], dtype=float32)}
```

A new value for a static Python number compiles again. To vary a number from
call to call, pass it as an array. See
[how to avoid recompiling](https://galacticdynamics.github.io/jaxmore/how-to/avoid-recompiling/).

### `structured`: objects outside, arrays inside

```python
from jaxmore import structured


@structured(ins=lambda xy: {"x": xy[0], "y": xy[1]}, outs=lambda d: d["x"] + d["y"])
def add_parts(pt):
    return pt


print(add_parts((1, 2)))  # 3
```

Put `@jax.jit` outside `@structured` and the transforms run inside the compiled
region, so a function can take and return rich objects while JAX sees arrays.

### `jaxmore.nn`: training that scans over epochs and batches

`AbstractScanNNTrainer` runs a whole training as a `jax.lax.scan` over epochs,
with a scan over batches inside each epoch. You write `init`, `pack_carry_state`
and `unpack_carry_state`, and pass a `make_step` function.

`lax.scan` needs every batch to have the same shape, so `shuffle_and_batch` pads
the last one and returns a mask that marks the padding. Your loss must use that
mask, and `masked_mean` is written for it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GalacticDynamics/jaxmore/main/docs/_static/padding-dark.svg">
    <img alt="A grid of 7 batches of 16 slots. The first six batches are all real samples, and the last has 4 real samples and 12 padded slots." src="https://raw.githubusercontent.com/GalacticDynamics/jaxmore/main/docs/_static/padding-light.svg" width="760">
  </picture>
</p>

A full, runnable training is in the tutorial
[Train a small network](https://galacticdynamics.github.io/jaxmore/tutorials/train-a-regressor/).

## Documentation

The docs follow [Diátaxis](https://diataxis.fr/): pick the page that matches
what you are doing.

| If you want to…                         | Go to                                                                                                                                                 |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Check whether jaxmore fits your problem | [Is jaxmore right for you?](https://galacticdynamics.github.io/jaxmore/start/is-it-right/)                                                            |
| Get a first result in a minute          | [Quick start](https://galacticdynamics.github.io/jaxmore/start/quickstart/)                                                                           |
| Learn by building something             | [Tutorials](https://galacticdynamics.github.io/jaxmore/tutorials/)                                                                                    |
| Do one specific thing                   | [How-to guides](https://galacticdynamics.github.io/jaxmore/how-to/)                                                                                   |
| Understand why it works this way        | [Explanation](https://galacticdynamics.github.io/jaxmore/explanation/)                                                                                |
| Look up a signature or an error message | [API reference](https://galacticdynamics.github.io/jaxmore/reference/api/) and [errors](https://galacticdynamics.github.io/jaxmore/reference/errors/) |

## Development

```bash
uv run nox -s test              # the tests, including the examples in this README
uv run nox -s docs -- --serve   # build the docs and serve them locally
```

The docs run every Python block on a page when they build, so an example that
stops working fails the build.

## License

MIT. See [LICENSE](LICENSE).
