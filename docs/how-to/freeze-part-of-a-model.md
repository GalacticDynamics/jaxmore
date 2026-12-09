# How to freeze part of a model

This guide shows you how to train an `AbstractScanNNTrainer` model while holding
a submodule fixed. `eqx.is_array` makes every array trainable. To freeze a
submodule, build the filter spec by hand and set that subtree to `False`: frozen
arrays land in the static half of the partition, where the optimizer never sees
them and `scan` carries them as constants.

The example freezes the encoder of an autoencoder.

```python exec="1" source="above" session="how-to-freeze-part-of-a-model"
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxmore.nn import AbstractScanNNTrainer, masked_mean


class Encoder(eqx.Module):
    mlp: eqx.nn.MLP

    def __init__(self, key):
        self.mlp = eqx.nn.MLP(2, 4, 8, 1, activation=jax.nn.relu, key=key)

    def __call__(self, x):
        return self.mlp(x)


class AutoEncoder(eqx.Module):
    encoder: Encoder
    decoder: eqx.nn.MLP

    def __init__(self, key):
        ekey, dkey = jr.split(key)
        self.encoder = Encoder(ekey)
        self.decoder = eqx.nn.MLP(4, 1, 8, 1, activation=jax.nn.relu, key=dkey)

    def __call__(self, x):
        return self.decoder(self.encoder(x))
```

The spec is `True` for every array except those under `.encoder`:

```python exec="1" source="above" session="how-to-freeze-part-of-a-model"
def trainable_spec(model):
    spec = jax.tree_util.tree_map(eqx.is_array, model)
    frozen = jax.tree_util.tree_map(lambda _: False, model.encoder)
    return eqx.tree_at(lambda m: m.encoder, spec, frozen)
```

Use the same spec in three places. Initialize the optimizer on the trainable
leaves only, so its state matches the gradients `make_step` gets. Partition with
the spec in `pack_carry_state`. And in `make_step`, differentiate with respect
to the trainable half only, since gradients for the whole model would have no
slot in `opt_state`.

```python exec="1" source="above" session="how-to-freeze-part-of-a-model"
optimizer = optax.adam(1e-2)


class FrozenEncoderTrainer(AbstractScanNNTrainer):
    def init(self, *, key, X, y):
        model_key, data_key = jr.split(key)
        model = AutoEncoder(model_key)
        trainable, _ = eqx.partition(model, trainable_spec(model))
        opt_state = optimizer.init(trainable)
        mask = jnp.ones(len(X), dtype=bool)
        return (model, opt_state, jr.fold_in(data_key, 0)), (mask, (X, y))

    def pack_carry_state(self, carry):
        model, opt_state, key = carry
        model_dyn, model_static = eqx.partition(model, trainable_spec(model))
        return (model_dyn, opt_state, key), {"model_static": model_static}

    def unpack_carry_state(self, carry, static):
        model_dyn, opt_state, key = carry
        return (eqx.combine(model_dyn, static["model_static"]), opt_state, key)


def make_step_frozen(carry, batch_inputs):
    model, opt_state, key = carry
    batch_mask, (X_batch, y_batch) = batch_inputs
    trainable, frozen = eqx.partition(model, trainable_spec(model))

    def loss_fn(t):
        preds = jax.vmap(eqx.combine(t, frozen))(X_batch).squeeze(-1)
        return masked_mean((preds - y_batch) ** 2, batch_mask)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable)
    updates, opt_state = optimizer.update(grads, opt_state)
    trainable = eqx.apply_updates(trainable, updates)
    return loss, (eqx.combine(trainable, frozen), opt_state, key)
```

Train, and compare the encoder before and after:

```python exec="1" source="above" result="text" session="how-to-freeze-part-of-a-model"
key = jr.key(0)
X = jr.normal(key, (100, 2))
y = 2 * X[:, 0] + X[:, 1] + 0.1 * jr.normal(jr.fold_in(key, 1), (100,))

trainer = FrozenEncoderTrainer(make_step=make_step_frozen, loss_agg_fn=masked_mean)
carry, epoch_data = trainer.init(key=key, X=X, y=y)
before = carry[0]
final_carry, losses = trainer.run(
    carry, epoch_data, num_epochs=10, batch_size=16, key=key
)
after = final_carry[0]

enc_b = jax.tree_util.tree_leaves(eqx.filter(before.encoder, eqx.is_array))
enc_a = jax.tree_util.tree_leaves(eqx.filter(after.encoder, eqx.is_array))
print(all(jnp.array_equal(b, a) for b, a in zip(enc_b, enc_a)))  # encoder unchanged
print(bool(losses[-1] < losses[0]))  # the decoder trained
```

!!! tip "See also"

    - [Train a small network with `AbstractScanNNTrainer`](../tutorials/train-a-regressor.md) for the trainer this builds on.
    - [API reference](../reference/api.md) for `pack_carry_state` and `unpack_carry_state`.
