# Explanation

Background for reading away from the keyboard: why jaxmore's pieces are built
the way they are. If you want to get something done, see the
[how-to guides](../how-to/index.md).

- [About loop strategies](loop-strategies.md): why `loop` takes a strategy and
  what each one costs.
- [About the `filter_jit` compile cache](filter-jit-cache.md): why `filter_jit`
  compiles again when a number changes.
- [About `bounded_while_loop`](bounded-while-loop.md): why the loop is a scan
  and what happens at the bound.
- [About padding and masks in scan training](padding-and-masks.md): why training
  batches are padded and how the mask protects a loss.
