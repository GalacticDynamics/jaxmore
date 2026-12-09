# How to pass an optimizer to `make_step`

This guide shows you three ways to give `make_step` an optimizer. `make_step` is
a function you hand to the trainer's constructor, so it needs a way to get one.
The three perform the same, and the optimizer plumbing is small next to the
forward and backward pass, so choose on clarity. If you do not want to think
about it, use the carry.

The examples share a trainer, whose carry holds only the model, its optimizer
state and a key. The Setup block below repeats the setup so this page runs on
its own.

??? note "Setup"

    ```python exec="1" source="above" session="how-to-pass-an-optimizer"
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import optax
    from jaxmore.nn import AbstractScanNNTrainer, masked_mean


    class NNTrainer(AbstractScanNNTrainer):
        def init(self, *, key, X, y, learning_rate=1e-2):
            model_key, data_key = jr.split(key)
            model = eqx.nn.MLP(X.shape[1], 1, 32, 2, activation=jax.nn.relu, key=model_key)
            opt_state = optax.adam(learning_rate).init(eqx.filter(model, eqx.is_array))
            mask = jnp.ones(len(X), dtype=bool)
            return (model, opt_state, jr.fold_in(data_key, 0)), (mask, (X, y))

        def pack_carry_state(self, carry):
            model, opt_state, key = carry
            model_dyn, model_static = eqx.partition(model, eqx.is_array)
            return (model_dyn, opt_state, key), {"model_static": model_static}

        def unpack_carry_state(self, carry, static):
            model_dyn, opt_state, key = carry
            return (eqx.combine(model_dyn, static["model_static"]), opt_state, key)


    key = jr.key(0)
    X = jr.normal(key, (100, 2))
    y = 2 * X[:, 0] + X[:, 1] + 0.1 * jr.normal(jr.fold_in(key, 1), (100,))
    ```

## Capture it in a closure

If you have one fixed optimizer, define it outside `make_step` and let the
function close over it. The optimizer is baked in, so swapping it means writing
another `make_step`.

```python exec="1" source="above" result="text" session="how-to-pass-an-optimizer"
optimizer_adam = optax.adam(1e-2)


def make_step_closure(carry, batch_inputs):
    model, opt_state, key = carry
    batch_mask, (X_batch, y_batch) = batch_inputs

    def loss_fn(m):
        preds = jax.vmap(m)(X_batch).squeeze(-1)
        return masked_mean((preds - y_batch) ** 2, batch_mask)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer_adam.update(grads, opt_state)
    return loss, (eqx.apply_updates(model, updates), opt_state, key)


trainer = NNTrainer(make_step=make_step_closure, loss_agg_fn=masked_mean)
carry, epoch_data = trainer.init(key=key, X=X, y=y)
_, losses = trainer.run(carry, epoch_data, num_epochs=5, batch_size=16, key=key)
print(bool(losses[-1] < losses[0]))
```

## Carry it in the training state

If you write reusable trainers, or sweep over optimizers, put the optimizer in
the carry. An `optax.GradientTransformation` is a pair of functions, not arrays,
so it goes on the static side when you pack, as the model's structure does. The
carry is a little larger and the packing is explicit.

```python exec="1" source="above" result="text" session="how-to-pass-an-optimizer"
class TrainerWithOptimizer(AbstractScanNNTrainer):
    def init(self, *, key, X, y, optimizer):
        model_key, data_key = jr.split(key)
        model = eqx.nn.MLP(X.shape[1], 1, 32, 2, activation=jax.nn.relu, key=model_key)
        opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
        carry = (model, opt_state, optimizer, jr.fold_in(data_key, 0))
        return carry, (jnp.ones(len(X), dtype=bool), (X, y))

    def pack_carry_state(self, carry):
        model, opt_state, optimizer, key = carry
        model_dyn, model_static = eqx.partition(model, eqx.is_array)
        # The optimizer is functions, not arrays, so it goes on the static side.
        return (
            (model_dyn, opt_state, key),
            {"model_static": model_static, "optimizer": optimizer},
        )

    def unpack_carry_state(self, carry, static):
        model_dyn, opt_state, key = carry
        model = eqx.combine(model_dyn, static["model_static"])
        return (model, opt_state, static["optimizer"], key)


def make_step_carry(carry, batch_inputs):
    model, opt_state, optimizer, key = carry
    batch_mask, (X_batch, y_batch) = batch_inputs

    def loss_fn(m):
        preds = jax.vmap(m)(X_batch).squeeze(-1)
        return masked_mean((preds - y_batch) ** 2, batch_mask)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    # Pass the parameters too. Optimizers such as `adamw` need them, and those
    # that do not ignore them.
    params = eqx.filter(model, eqx.is_array)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return loss, (eqx.apply_updates(model, updates), opt_state, optimizer, key)


trainer = TrainerWithOptimizer(make_step=make_step_carry, loss_agg_fn=masked_mean)

for opt in [optax.adam(1e-2), optax.sgd(1e-2), optax.adamw(1e-2)]:
    carry, epoch_data = trainer.init(key=key, X=X, y=y, optimizer=opt)
    _, losses = trainer.run(carry, epoch_data, num_epochs=5, batch_size=16, key=key)
    print(bool(losses[-1] < losses[0]))
```

## Pass it through `step_kw`

If the optimizer is configuration and not state, give it to `run` as `step_kw`.
It reaches `make_step` as a keyword argument on every batch. The values are
captured at trace time, so they must stay the same for the whole run: you cannot
schedule them per epoch this way.

```python exec="1" source="above" result="text" session="how-to-pass-an-optimizer"
def make_step_kw(carry, batch_inputs, *, optimizer):
    model, opt_state, key = carry
    batch_mask, (X_batch, y_batch) = batch_inputs

    def loss_fn(m):
        preds = jax.vmap(m)(X_batch).squeeze(-1)
        return masked_mean((preds - y_batch) ** 2, batch_mask)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state)
    return loss, (eqx.apply_updates(model, updates), opt_state, key)


trainer = NNTrainer(make_step=make_step_kw, loss_agg_fn=masked_mean)
carry, epoch_data = trainer.init(key=key, X=X, y=y)
_, losses = trainer.run(
    carry,
    epoch_data,
    num_epochs=5,
    batch_size=16,
    key=key,
    step_kw={"optimizer": optax.adam(1e-2)},
)
print(bool(losses[-1] < losses[0]))
```

| Pattern           | Swap optimizers without a new `make_step`? | Optimizer visible in the state? |
| ----------------- | ------------------------------------------ | ------------------------------- |
| In a closure      | No                                         | No                              |
| In the carry      | Yes                                        | Yes                             |
| Through `step_kw` | Yes                                        | No                              |

!!! tip "See also"

    - [How to vary things across epochs](vary-things-across-epochs.md) to change a scalar from epoch to epoch.
    - [API reference](../reference/api.md) for the arguments of `run`.
