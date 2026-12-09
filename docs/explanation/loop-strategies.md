# About loop strategies

Why does `loop` take a strategy as its first argument, and what does each
strategy trade?

## Why a tag

A function mapped over a batch can run in more than one way, and the right way
depends on the hardware and the size of the problem. `loop` keeps the function
you write the same and moves the choice into one argument, so changing it is a
one-word edit instead of a rewrite from `jax.vmap` to `jax.lax.map`.

The strategies in `jaxmore.loop_strategies` are tags. They are never
instantiated: calling one raises a `TypeError`. `loop` looks the tag up to find
an implementation, and a library can look the same tag up to do something of its
own. That is the reason `VMap` exists next to `Vectorize`. Both run as nested
`jax.vmap`, one per batch dimension, but a library that wants to flatten the
batch first can dispatch on `VMap` without changing what `Vectorize` means.

## What each one costs

`Vectorize` and `VMap` evaluate the whole batch at once. That suits hardware
with parallel units to feed, and it holds the intermediates of every element in
memory together.

`Scan` uses `jax.lax.map` over each batch dimension, so elements run one after
another. The intermediates are those of a single call, and only the stacked
outputs grow with the batch. On a CPU there is no parallel hardware to feed,
which is why `Scan` is the cheap choice there.

`Determine` does not pick for you once, when you build the mapped function. It
builds both candidates then, and chooses when the function is called, from the
JAX backend in use at that moment: `Scan` on CPU and `Vectorize` otherwise.

## Batch dimensions of size 1

No strategy broadcasts an argument. A batch dimension of size 1 is not mapped,
in the way of `jax.numpy.vectorize`, so an argument shared by every element is
used as it is and never copied to the full batch size.

## Related pages

- [How to choose a loop strategy](../how-to/choose-a-loop-strategy.md) to pick
  one.
- [API reference](../reference/api.md) for the signature syntax and the errors.
