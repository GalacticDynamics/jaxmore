# Glossary

The words jaxmore uses, in alphabetical order. Each entry says what the word
means here and where to read more.

## Array leaf

A leaf of a pytree that `filter_jit` traces. It is a JAX array, or a NumPy array
or scalar that `jax.jit` accepts. Every other leaf is a
[static leaf](#static-leaf). See
[About the `filter_jit` compile cache](../explanation/filter-jit-cache.md).

## Batch dimension

A leading dimension of an argument that `loop` maps over, as in
`jax.numpy.vectorize`. Under `Vectorize`, a batch dimension of size 1 is not
mapped. See
[How to choose a loop strategy](../how-to/choose-a-loop-strategy.md).

## Batch mask

The boolean array that `shuffle_and_batch` returns with the batches. It is
`True` on a real sample and `False` on padding or on a sample you marked
unusable. See
[About padding and masks in scan training](../explanation/padding-and-masks.md).

## Carry

The training state that `AbstractScanNNTrainer.run` passes from one step to the
next, usually a model, an optimizer state and a key. `init` returns the first
one, and `make_step` returns the next. See
[Train a small network](../tutorials/train-a-regressor.md).

## Core dimension

A trailing dimension that a function takes whole, written in the `signature` of
`loop` as a NumPy generalized-ufunc signature, such as `(n),()->()`. The
dimensions in front of the core dimensions are the
[batch dimensions](#batch-dimension).

## Epoch data

The second value that `init` returns: the mask and the arrays to train on. `run`
shuffles and batches it again for every epoch.

## Epoch window

An `EpochWindow(start, total)`, passed to `run(window=...)` to say where one
call sits in a longer training. See
[How to train in several calls with `EpochWindow`](../how-to/train-in-several-calls.md).

## Hook

A method of an `AbstractScanNNTrainer` subclass that `run` calls: `init`,
`pack_carry_state`, `unpack_carry_state`, and the optional `prepare_step_kw` and
`prepare_data_args`. `make_step` and `loss_agg_fn` are not hooks, because you
pass them to the constructor.

## Loop strategy

A tag class that tells `loop` how to map: `Vectorize`, `VMap`, `Scan`, `NoLoop`
or `Determine`. They are never instantiated. See
[About loop strategies](../explanation/loop-strategies.md).

## Padding

The filler rows that `shuffle_and_batch` adds so that every batch has the same
shape, which `jax.lax.scan` needs. The [batch mask](#batch-mask) is `False` on
them.

## Static leaf

A leaf of a pytree that `filter_jit` does not trace, such as a Python number, a
string or a function. Its type and its value, compared with `==`, are part of
the compile cache key, so a new value compiles again.
