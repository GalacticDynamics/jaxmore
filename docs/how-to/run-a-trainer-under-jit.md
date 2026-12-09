# How to run a trainer under `jit=True` and keep its compile cache

This guide shows you how to compile `AbstractScanNNTrainer.run` once and reuse
the compiled program on later calls. `run(..., jit=True)` runs the training loop
under `jaxmore.filter_jit`. It is off by default.

The trainer below is the one from
[Train a small network](../tutorials/train-a-regressor.md). The Setup block
repeats it so this page runs on its own. Its `make_step` appends to a list when
Python runs it, which happens once for each compile. That counter is how this
page tells a compile from a cache hit.

??? note "Setup"

    ```python exec="1" source="above" session="how-to-run-a-trainer-under-jit"
    import functools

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


    def compiles(trainer, *, jit, **kw):
        """Run once and return how many times `make_step` was traced."""
        before = len(traces)
        kw = {"num_epochs": 5, "batch_size": 32, **kw}
        trainer.run(carry, epoch_data, key=key, jit=jit, **kw)
        return len(traces) - before
    ```

## Pass `jit=True`

With the default `jit=False`, every call traces the loop again. With `jit=True`,
the first call compiles and a repeat call with the same shapes and static values
does not.

```python exec="1" source="above" result="text" session="how-to-run-a-trainer-under-jit"
print("jit=False:", compiles(trainer, jit=False), compiles(trainer, jit=False))
print("jit=True: ", compiles(trainer, jit=True), compiles(trainer, jit=True))
```

## Know what makes it compile again

A call reuses the program only when every non-array part compares equal to an
earlier call. Changing `num_epochs` or `batch_size` changes the program, and a
new trainer built from the same functions does not.

```python exec="1" source="above" result="text" session="how-to-run-a-trainer-under-jit"
print("new num_epochs:    ", compiles(trainer, jit=True, num_epochs=6))
print("same num_epochs:   ", compiles(trainer, jit=True, num_epochs=6))

same_fns = NNTrainer(make_step=make_step, loss_agg_fn=masked_mean)
print("new trainer object:", compiles(same_fns, jit=True))
```

## Pass `make_step` so that it compares equal

Functions compare by identity. A `functools.partial` made on each call is a new
object each time and compiles again. An `equinox.Partial` is a pytree, so two
with the same function and arguments match.

```python exec="1" source="above" result="text" session="how-to-run-a-trainer-under-jit"
def make_step_scaled(carry, batch_inputs, scale=1.0):
    return make_step(carry, batch_inputs)


def build(wrap):
    fn = wrap(make_step_scaled, scale=1.0)
    return NNTrainer(make_step=fn, loss_agg_fn=masked_mean)


for name, wrap in [
    ("functools.partial", functools.partial),
    ("equinox.Partial", eqx.Partial),
]:
    first = compiles(build(wrap), jit=True)
    second = compiles(build(wrap), jit=True)
    print(f"{name}: {first} then {second}")
```

## Pass a changing value as an array

A Python number in `step_kw` is static, so a new value compiles again. An array
is traced, so a new value does not.

```python exec="1" source="above" result="text" session="how-to-run-a-trainer-under-jit"
def make_step_weighted(carry, batch_inputs, *, w):
    return make_step(carry, batch_inputs)


weighted = NNTrainer(make_step=make_step_weighted, loss_agg_fn=masked_mean)
for w in (1.0, 2.0, jnp.asarray(3.0), jnp.asarray(4.0)):
    print(repr(w), compiles(weighted, jit=True, step_kw={"w": w}))
```

## Related pages

- [About the `filter_jit` compile cache](../explanation/filter-jit-cache.md) for
  why the cache is keyed on values.
- [How to avoid recompiling a `filter_jit` function](avoid-recompiling.md) for
  the same advice on a plain function.
- [API reference](../reference/api.md) for what else `jit=True` makes the loop
  trace, and when it falls back to running eagerly.
