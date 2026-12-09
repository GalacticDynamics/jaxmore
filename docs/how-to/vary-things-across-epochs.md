# How to vary things across epochs

This guide shows you how to change something from epoch to epoch in an
`AbstractScanNNTrainer`. Two optional hooks run once per epoch, and both receive
`epoch_idx` (a traced scalar), `num_epochs` (a static Python int) and
`epoch_key`:

| Hook                | Returns                          | Use it for                                                                    |
| ------------------- | -------------------------------- | ----------------------------------------------------------------------------- |
| `prepare_step_kw`   | a mapping, merged over `step_kw` | scalars: scheduled loss weights, annealed temperatures, curriculum thresholds |
| `prepare_data_args` | the data tuple, before batching  | arrays with leading dimension `N`: resampled negatives, augmentations         |

The guide assumes the trainer from
[Train a small network with `AbstractScanNNTrainer`](../tutorials/train-a-regressor.md).
The Setup block below repeats its setup so this page runs on its own.

??? note "Setup"

    ```python exec="1" source="above" session="how-to-vary-things-across-epochs"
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


    optimizer = optax.adam(1e-2)
    key = jr.key(0)
    X = jr.normal(key, (100, 2))
    y = 2 * X[:, 0] + X[:, 1] + 0.1 * jr.normal(jr.fold_in(key, 1), (100,))
    ```

## Schedule a scalar with `prepare_step_kw`

If you want a loss weight that ramps linearly from 1 to 5 over training, return
it from `prepare_step_kw`. It arrives in `make_step` as a keyword argument.

```python exec="1" source="above" result="text" session="how-to-vary-things-across-epochs"
LAM_MIN, LAM_MAX = 1.0, 5.0


class RampTrainer(NNTrainer):
    def prepare_step_kw(self, /, *, epoch_idx, num_epochs, epoch_key):
        frac = epoch_idx / (num_epochs - 1) if num_epochs > 1 else 0.0
        return {"lam": LAM_MIN + (LAM_MAX - LAM_MIN) * frac}


def make_step_ramp(carry, batch_inputs, *, lam):  # `lam` arrives as a kwarg
    model, opt_state, key = carry
    batch_mask, (X_batch, y_batch) = batch_inputs

    def loss_fn(m):
        preds = jax.vmap(m)(X_batch).squeeze(-1)
        return lam * masked_mean((preds - y_batch) ** 2, batch_mask)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state)
    return loss, (eqx.apply_updates(model, updates), opt_state, key)


trainer = RampTrainer(make_step=make_step_ramp, loss_agg_fn=masked_mean)
carry, epoch_data = trainer.init(key=key, X=X, y=y)
_, losses = trainer.run(carry, epoch_data, num_epochs=6, batch_size=16, key=key)
print(losses.shape)
```

Keys the hook returns take precedence over the `step_kw` passed to `run`. The
values may be traced arrays.

## Resample data with `prepare_data_args`

If you want fresh random samples each epoch, batched alongside the real ones,
return the extended data tuple from `prepare_data_args`. Every array must have
leading dimension `N`. A scalar cannot ride along; use `prepare_step_kw` for
that.

```python exec="1" source="above" result="text" session="how-to-vary-things-across-epochs"
lo, hi = X.min(axis=0), X.max(axis=0)


class NegativesTrainer(NNTrainer):
    def prepare_data_args(
        self, carry, data_args, /, *, epoch_idx, num_epochs, epoch_key
    ):
        X_real, y_real = data_args
        negatives = jr.uniform(epoch_key, shape=X_real.shape, minval=lo, maxval=hi)
        return (X_real, y_real, negatives)  # make_step now sees three arrays


def make_step_neg(carry, batch_inputs):
    model, opt_state, key = carry
    batch_mask, (X_batch, y_batch, X_neg) = batch_inputs

    def loss_fn(m):
        preds = jax.vmap(m)(X_batch).squeeze(-1)
        fit = masked_mean((preds - y_batch) ** 2, batch_mask)
        neg = masked_mean(jax.vmap(m)(X_neg).squeeze(-1) ** 2, batch_mask)
        return fit + 0.01 * neg

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state)
    return loss, (eqx.apply_updates(model, updates), opt_state, key)


trainer = NegativesTrainer(make_step=make_step_neg, loss_agg_fn=masked_mean)
carry, epoch_data = trainer.init(key=key, X=X, y=y)
_, losses = trainer.run(carry, epoch_data, num_epochs=10, batch_size=16, key=key)
print(losses.shape)
```

!!! tip "See also"

    - [How to write a loss that respects `batch_mask`](write-a-masked-loss.md) for averaging over real rows only.
    - [API reference](../reference/api.md) for the signatures of both hooks.
