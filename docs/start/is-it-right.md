# Is jaxmore right for you?

Find the row that matches your situation. Each row names the call that handles
it and the page that shows how.

## What you have

| You have                                                                                                | Use                                                                       | Read more                                                                                               |
| ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| A function of one element, and arrays with a batch dimension in front                                   | `vmap` or `loop`                                                          | [How to choose a loop strategy](../how-to/choose-a-loop-strategy.md)                                    |
| A function with keyword arguments, some of which should be mapped and some shared by every element      | `vmap` with `in_kw`                                                       | [How to map some keyword arguments and broadcast others](../how-to/map-keyword-arguments.md)            |
| Constants you pass to every call and would rather not send across the `jit` boundary                    | `vmap` with `static_args` and `static_kw`                                 | [How to map some keyword arguments and broadcast others](../how-to/map-keyword-arguments.md)            |
| A `while` loop inside a function you differentiate with `jax.grad`                                      | `bounded_while_loop`                                                      | [How to differentiate through a while loop](../how-to/differentiate-a-while-loop.md)                    |
| A function you want to `jit` that takes strings, plain numbers or functions as well as arrays           | `filter_jit`                                                              | [How to avoid recompiling a `filter_jit` function](../how-to/avoid-recompiling.md)                      |
| Domain objects (dataclasses, dicts) inside a function, but arrays at the `jit` boundary                 | `structured`                                                              | [How to convert between objects and arrays at a jit boundary](../how-to/convert-at-the-jit-boundary.md) |
| An Equinox model, an Optax optimizer, and data you want to train on by scanning over epochs and batches | `AbstractScanNNTrainer`                                                   | [Train a small network with `AbstractScanNNTrainer`](../tutorials/train-a-regressor.md)                 |
| A loop with no bound on its number of iterations that you can state                                     | `jax.lax.while_loop`, not `bounded_while_loop`, which needs a `max_steps` |                                                                                                         |

## What you want

| You want                                                                       | jaxmore gives                                   | Read more                                                                                 |
| ------------------------------------------------------------------------------ | ----------------------------------------------- | ----------------------------------------------------------------------------------------- |
| The gradient of a result computed by an iterative solver                       | `bounded_while_loop` under `jax.grad`           | [Solve and differentiate Kepler's equation for a batch of orbits](../tutorials/kepler.md) |
| To change a mapped function from vectorized to sequential without rewriting it | `loop` with another strategy                    | [How to choose a loop strategy](../how-to/choose-a-loop-strategy.md)                      |
| A jitted function that does not recompile on every call                        | `filter_jit`, and arrays for values that change | [How to avoid recompiling a `filter_jit` function](../how-to/avoid-recompiling.md)        |
| An average that ignores padded rows                                            | `masked_mean`                                   | [How to write a loss that respects `batch_mask`](../how-to/write-a-masked-loss.md)        |
| A loss weight that changes with the epoch                                      | `prepare_step_kw` on the trainer                | [How to vary things across epochs](../how-to/vary-things-across-epochs.md)                |
| Part of a model held fixed during training                                     | A filter spec for `eqx.partition`               | [How to freeze part of a model](../how-to/freeze-part-of-a-model.md)                      |

## What it does not do

- It does not replace JAX. The pieces build on JAX's own `vmap`, `jit`,
  `lax.scan` and `lax.map`, and you still use JAX for everything else.
- `bounded_while_loop` always needs `max_steps`, and by default it raises if the
  loop has not stopped by then.
- `jaxmore.nn` is more experimental than the rest of the library. It was adapted
  from another project, and its authors ask for an issue when your data or model
  is shaped in a way it does not handle.
- `error_if` raises `jax.errors.JaxRuntimeError` from a host callback. Its own
  documentation recommends `equinox.error_if` for most production code.

## What it costs

- Installing it adds `jaxtyping` and `optional_dependencies` to JAX. `equinox`
  and `jax-tqdm` are optional extras.
- It needs Python 3.11 or newer.
- The training utilities in `jaxmore.nn` ask you to write three methods on a
  subclass and a `make_step` function.
  [Train a small network with `AbstractScanNNTrainer`](../tutorials/train-a-regressor.md)
  shows them.
