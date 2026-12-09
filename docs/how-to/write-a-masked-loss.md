# How to write a loss that respects `batch_mask`

This guide shows you how to average a loss over the real rows of a batch. The
trainer pads every batch to the same shape and hands your `make_step` a
`batch_mask` that is `False` on the padded rows. A loss that ignores the mask
trains on the padding.

If you average a loss, use `masked_mean(values, batch_mask)` in place of
`jnp.mean`.

```python
from jaxmore.nn import masked_mean


def loss_fn(model):
    preds = jax.vmap(model)(X_batch).squeeze(-1)
    return masked_mean((preds - y_batch) ** 2, batch_mask)  # not jnp.mean
```

The padded rows are real numbers, so nothing fails if you forget. Here a model
that predicts every target exactly should have a loss of zero. The data has an
offset of 1, so a padded row, which is zero in every array, is a wrong answer
for it.

```python exec="1" source="above" result="text" session="how-to-write-a-masked-loss"
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxmore.nn import masked_mean, shuffle_and_batch

key = jr.key(0)
X = jr.normal(key, (100, 2))
y = 2 * X[:, 0] + X[:, 1] + 1  # the exact function

mask = jnp.ones(100, dtype=bool)
batch_mask, (X_b, y_b) = shuffle_and_batch(mask, X, y, key=key, batch_size=16)
preds = 2 * X_b[..., 0] + X_b[..., 1] + 1  # a perfect model

print(batch_mask.shape, int((~batch_mask).sum()))  # batches, padded rows
print(float(jnp.mean((preds[-1] - y_b[-1]) ** 2)))  # last batch, unmasked
print(float(masked_mean((preds[-1] - y_b[-1]) ** 2, batch_mask[-1])))  # masked
```

If a batch can hold no usable samples, `masked_mean` returns `NaN` for it, and
the trainer skips those batches before they reach `make_step`. If you call
`masked_mean` yourself on such a batch, the gradient is zero rather than `NaN`:

```python exec="1" source="above" result="text" session="how-to-write-a-masked-loss"
empty = jnp.zeros(4, dtype=bool)
arr = jnp.array([1.0, 2.0, 3.0, 4.0])
print(masked_mean(arr, empty))
print(jax.grad(masked_mean)(arr, empty))
```

If you mark samples unusable in the `mask` your `init` returns, they are sorted
to the end of the data, so they fill whole batches. Pass `False` only for
samples you want carried along and never trained on.

!!! tip "See also"

    - [About padding and masks in scan training](../explanation/padding-and-masks.md) for why batches are padded and why an empty
      batch gives `NaN`.
    - [Train a small network with `AbstractScanNNTrainer`](../tutorials/train-a-regressor.md) for a trainer whose `make_step` uses the mask.
    - [API reference](../reference/api.md) for `masked_mean` and `shuffle_and_batch`.
