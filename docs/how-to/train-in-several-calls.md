# How to train in several calls with `EpochWindow`

This guide shows you how to split a training across several `run` calls and get
the same losses as one call. Pass `window=EpochWindow(start, total)` to `run`,
where `start` is the number of epochs already done and `total` is the planned
number across all calls. Thread the carry from one call into the next.

The trainer below is the one from
[Train a small network](../tutorials/train-a-regressor.md). The Setup block
repeats it so this page runs on its own. Its `make_step` appends to a list when
Python runs it, which happens once for each compile.

??? note "Setup"

    ```python exec="1" source="above" session="how-to-train-in-several-calls"
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import optax
    from jaxmore.nn import AbstractScanNNTrainer, EpochWindow, masked_mean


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
    traces = []


    def make_step(carry, batch_inputs):
        traces.append(1)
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

    trainer = NNTrainer(make_step=make_step, loss_agg_fn=masked_mean)
    carry, epoch_data = trainer.init(key=key, X=X, y=y)
    ```

## Run one call, then the same training in two

With a window, `run` gives each epoch the key `jr.fold_in(key, epoch_idx)`, so
an epoch does not depend on how the epochs are split across calls. First one
call of six epochs, then two epochs followed by four.

```python exec="1" source="above" result="text" session="how-to-train-in-several-calls"
kw = dict(batch_size=32, key=key)

_, whole = trainer.run(carry, epoch_data, num_epochs=6, window=EpochWindow(0, 6), **kw)

carry_a, first = trainer.run(
    carry, epoch_data, num_epochs=2, window=EpochWindow(0, 6), **kw
)
carry_b, second = trainer.run(
    carry_a, epoch_data, num_epochs=4, window=EpochWindow(2, 6), **kw
)

print(whole)
print(jnp.concatenate([first, second]))
print(bool(jnp.array_equal(whole, jnp.concatenate([first, second]))))
```

`num_epochs` is still the length of one call. The second call passes
`num_epochs=4` and `start=2`, so it runs the global epochs 2 to 5.

## Read the whole schedule in a hook

A hook such as `prepare_step_kw` receives the global `epoch_idx`. When
`window.total` is set it also receives the keyword `total_epochs`. A schedule
that spans the calls must divide by `total_epochs`, not by `num_epochs`, which
is only the length of one call. Take `**kw` in the hook and read
`kw["total_epochs"]`. If `total` is left out, the hooks get no `total_epochs`.

## Compile once for every window

Under `jit=True`, the Python-int fields of a window are part of the compile
cache key, so every new `start` compiles again. Pass JAX arrays instead, and
every window reuses one program.

```python exec="1" source="above" result="text" session="how-to-train-in-several-calls"
def compiles(window):
    before = len(traces)
    trainer.run(carry, epoch_data, num_epochs=2, window=window, jit=True, **kw)
    return len(traces) - before


print("Python ints:", [compiles(EpochWindow(s, 6)) for s in (0, 2, 4)])
print(
    "arrays:     ",
    [compiles(EpochWindow(jnp.asarray(s), jnp.asarray(6))) for s in (0, 2, 4)],
)
```

## Related pages

- [How to vary things across epochs](vary-things-across-epochs.md) for the hooks
  that read `epoch_idx`.
- [How to run a trainer under `jit=True`](run-a-trainer-under-jit.md) for what
  else makes a call compile again.
- [API reference](../reference/api.md) for `EpochWindow` and the `window`
  argument of `run`.
