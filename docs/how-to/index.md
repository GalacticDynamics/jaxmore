# How-to guides

Solutions to specific problems, for readers who already know what they want to
do. If you have never used jaxmore, start with a
[tutorial](../tutorials/index.md).

## Mapping and looping

- [How to map some keyword arguments and broadcast others](map-keyword-arguments.md)
- [How to choose a loop strategy](choose-a-loop-strategy.md)

## Compiling and differentiating

- [How to avoid recompiling a `filter_jit` function](avoid-recompiling.md)
- [How to differentiate through a while loop](differentiate-a-while-loop.md)
- [How to convert between objects and arrays at a jit boundary](convert-at-the-jit-boundary.md)

## Training with `jaxmore.nn`

These need `equinox` and `optax`.

- [How to write a loss that respects `batch_mask`](write-a-masked-loss.md)
- [How to vary things across epochs](vary-things-across-epochs.md)
- [How to freeze part of a model](freeze-part-of-a-model.md)
- [How to pass an optimizer to `make_step`](pass-an-optimizer.md)

## Not yet written

- How to raise an error from jitted code with `error_if`. Its examples are in
  the [reference](../reference/api.md).
- How to show a progress bar with `show_pbar=True`, which needs the `tqdm`
  extra.
- How to run a trainer under `jit=True` and keep its compile cache.
