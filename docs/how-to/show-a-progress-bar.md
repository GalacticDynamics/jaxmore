# How to show a progress bar while training

This guide shows you how to see a progress bar over epochs while
`AbstractScanNNTrainer.run` trains. The bar needs `jax-tqdm`, which is an
optional extra.

## Install the extra

```bash
pip install 'jaxmore[tqdm]'
```

Without it, `show_pbar=True` raises an `ImportError` that names the extra. The
message is in [Errors and warnings](../reference/errors.md).

## Pass `show_pbar=True` to `run`

`show_pbar` is a keyword argument of `run`, and it is off by default. The
trainer below is the one from
[Train a small network](../tutorials/train-a-regressor.md). The Setup block
repeats it so this page runs on its own.

??? note "Setup"

    ```python exec="1" source="above" session="how-to-show-a-progress-bar"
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


    def make_step(carry, batch_inputs):
        model, opt_state, key = carry
        batch_mask, (X_batch, y_batch) = batch_inputs

        def loss_fn(m):
            preds = jax.vmap(m)(X_batch).squeeze(-1)
            return masked_mean((preds - y_batch) ** 2, batch_mask)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, opt_state = optimizer.update(grads, opt_state)
        return loss, (eqx.apply_updates(model, updates), opt_state, key)


    key = jr.key(0)
    X = jr.normal(key, (100, 2))
    y = 2 * X[:, 0] + X[:, 1] + 0.1 * jr.normal(jr.fold_in(key, 1), (100,))
    ```

```python exec="1" source="above" session="how-to-show-a-progress-bar"
trainer = NNTrainer(make_step=make_step, loss_agg_fn=masked_mean)
carry, epoch_data = trainer.init(key=key, X=X, y=y)

final_carry, losses = trainer.run(
    carry, epoch_data, num_epochs=5, batch_size=32, key=key, show_pbar=True
)
```

The bar goes to standard error, one update per epoch, so a script or a terminal
shows it and the page here does not. When the run ends, its last line looks like
this. The timings are different on every run.

```text
Training: 100%|██████████| 5/5 [00:00<00:00, 37.80epoch/s]
```

The bar also works with `jit=True`. See
[How to run a trainer under `jit=True`](run-a-trainer-under-jit.md).
