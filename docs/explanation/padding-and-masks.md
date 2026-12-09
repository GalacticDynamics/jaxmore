# About padding and masks in scan training

Why does `AbstractScanNNTrainer` pad its batches, why can a batch hold no real
samples, and why is `masked_mean` written the way it is?

## Why batches are padded

`jax.lax.scan` needs every step to see an array of the same shape. A dataset of
100 samples in batches of 16 gives six full batches and a last batch of 4, so
`shuffle_and_batch` fills the last batch to 16 with padding. That makes 7
batches of 16, or 112 slots for 100 samples, and 12 of them are fake. The padded
rows hold the `pad_value`, 0 by default, in every array. They come with a mask
that is `False` on them, and that mask is the only thing that tells a padded row
from a real one whose values happen to be 0.

This is why a loss has to use the mask. Nothing in the shapes marks the padding,
so a plain `jnp.mean` over a batch treats the 12 fake rows as data, and the
model fits them without any error to tell you so.

## Why a batch can be empty

You can mark some samples unusable in the mask that `init` returns. The batching
step sorts the usable samples first and the ignorable ones last, then shuffles
within each group. The ignorable samples therefore end up together, in whole
batches, and a batch can hold no usable sample at all. The trainer skips such a
batch with `jax.lax.cond`, so `make_step` never sees it and it adds nothing to
the epoch losses.

## Why `masked_mean` has a safe denominator

An average over a mask that is entirely `False` has no meaningful value, and
`masked_mean` returns `NaN` for it. The harder part is the gradient. The obvious
version, `jnp.where(count > 0, total / count, jnp.nan)`, computes
`total / count` in both branches, so with `count == 0` the unused branch
computes `0 / 0`. The derivative of `jnp.where` multiplies that branch's
infinite derivative by zero, which gives `NaN`. `masked_mean` clamps the
denominator to 1 before dividing. The value for an empty mask is still `NaN`,
and the gradient is a well-defined zero.

## Why the carry is partitioned

The scan carries the training state from step to step, and a scan carry must be
made of arrays. An Equinox model holds arrays alongside other things, such as
the activation function of an `eqx.nn.MLP`, which are not arrays.
`pack_carry_state` splits the carry into the arrays and the rest, using
`eqx.partition`, so the arrays go through the scan and the rest is held aside.
`unpack_carry_state` rejoins them, using `eqx.combine`.

## Related pages

- [How to write a loss that respects `batch_mask`](../how-to/write-a-masked-loss.md)
  to write a loss that uses the mask.
- [Train a small network with `AbstractScanNNTrainer`](../tutorials/train-a-regressor.md)
  for a trainer built on these pieces.
- [API reference](../reference/api.md) for `shuffle_and_batch` and
  `masked_mean`.
