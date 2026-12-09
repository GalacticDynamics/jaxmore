# Train a small network with `AbstractScanNNTrainer`

In this tutorial we will train a small feed-forward network to learn a linear
function from noisy samples. We will write a trainer class and a training step,
run it for ten epochs, and check what the network learned. It needs `equinox`
and `optax` next to jaxmore:

```bash
pip install "jaxmore[equinox]" optax
```

## Make some data

The function we want the network to learn is `y = 2 x[0] + x[1]`. We draw 100
samples of `X` and add a little noise to `y`.

```python exec="1" source="above" result="text" session="tutorials-train-a-regressor"
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from jaxmore.nn import AbstractScanNNTrainer, masked_mean

key = jr.key(0)
X = jr.normal(key, (100, 2))
y = 2 * X[:, 0] + X[:, 1] + 0.1 * jr.normal(jr.fold_in(key, 1), (100,))

print(X.shape, y.shape)
```

## Write the trainer

`AbstractScanNNTrainer` is a base class. We subclass it and write three methods.
`init` builds the starting state, which we call the carry, and the data for an
epoch. `pack_carry_state` splits the carry into arrays and everything else.
`unpack_carry_state` puts it back together. The model is an Equinox MLP, so we
split it with `eqx.partition` and rejoin it with `eqx.combine`.

```python exec="1" source="above" session="tutorials-train-a-regressor"
class NNTrainer(AbstractScanNNTrainer):
    """Trainer for a small feed-forward regressor."""

    def init(self, *, key, X, y, learning_rate=1e-2):
        model_key, data_key = jr.split(key)
        model = eqx.nn.MLP(
            in_size=X.shape[1],
            out_size=1,
            width_size=32,
            depth=2,
            activation=jax.nn.relu,
            key=model_key,
        )
        opt_state = optax.adam(learning_rate).init(eqx.filter(model, eqx.is_array))
        carry = (model, opt_state, jr.fold_in(data_key, 0))
        mask = jnp.ones(len(X), dtype=bool)  # every sample is usable
        return carry, (mask, (X, y))

    def pack_carry_state(self, carry):
        model, opt_state, key = carry
        model_dyn, model_static = eqx.partition(model, eqx.is_array)
        return (model_dyn, opt_state, key), {"model_static": model_static}

    def unpack_carry_state(self, carry, static):
        model_dyn, opt_state, key = carry
        model = eqx.combine(model_dyn, static["model_static"])
        return (model, opt_state, key)
```

## Write the training step

`make_step` trains on one batch and returns the loss and the new carry. We pass
it to the trainer's constructor, since it is not a method of the subclass.
Batches are padded to a fixed size, so we average the squared error over the
real rows only, with `masked_mean` and the `batch_mask` the trainer hands us.

```python exec="1" source="above" session="tutorials-train-a-regressor"
optimizer = optax.adam(1e-2)


def make_step(carry, batch_inputs):
    model, opt_state, key = carry
    batch_mask, (X_batch, y_batch) = batch_inputs

    def loss_fn(model):
        preds = jax.vmap(model)(X_batch).squeeze(-1)
        return masked_mean((preds - y_batch) ** 2, batch_mask)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)
    return loss, (model, opt_state, key)
```

## Train

Now we build the trainer, ask it for the starting carry and data, and run ten
epochs with batches of 16.

```python exec="1" source="above" result="text" session="tutorials-train-a-regressor"
trainer = NNTrainer(make_step=make_step, loss_agg_fn=masked_mean)
carry, epoch_data = trainer.init(key=key, X=X, y=y)

final_carry, losses = trainer.run(
    carry, epoch_data, num_epochs=10, batch_size=16, key=key
)
print(losses.shape)
print(losses)
```

Notice that `losses` holds one number per epoch, and that it goes down.

## Check what the network learned

The first element of `final_carry` is the trained model. We ask it for `y` at a
point the network has not seen, where the function we trained on gives
`2 * 1 + 0.5 = 2.5`.

```python exec="1" source="above" result="text" session="tutorials-train-a-regressor"
trained_model, _, _ = final_carry
print(trained_model(jnp.array([1.0, 0.5])))
```

The prediction should be near 2.5.

We now have a trained network, made by a trainer of about thirty lines that
scanned over epochs and batches for us.

## Where next

- Write a loss that handles padded rows in
  [How to write a loss that respects `batch_mask`](../how-to/write-a-masked-loss.md).
- Change a loss weight from epoch to epoch in
  [How to vary things across epochs](../how-to/vary-things-across-epochs.md).
- Hold part of the model fixed in
  [How to freeze part of a model](../how-to/freeze-part-of-a-model.md).
- Pass the optimizer another way in
  [How to pass an optimizer to `make_step`](../how-to/pass-an-optimizer.md).
- Read why batches are padded in
  [About padding and masks in scan training](../explanation/padding-and-masks.md).
