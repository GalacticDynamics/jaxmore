# What jaxmore does

JAX gives you `jit`, `vmap`, `grad` and `lax.while_loop`, and a program that
grows past a few functions runs into the places where they stop short.
`jax.vmap` maps every keyword argument along axis 0. `jax.lax.while_loop` cannot
be differentiated in reverse mode. `jax.jit` needs every non-array argument
declared static. A training loop over epochs and batches is something you write
again for each project. jaxmore fills these gaps with small pieces that you add
to code you already have.

Most of the pieces are functions that take a function and return a function:

- `jaxmore.vmap` takes a function and returns it mapped. It accepts everything
  `jax.vmap` does, and adds per-keyword axes, arguments fixed ahead of time, and
  an optional `jit`.
- `jaxmore.loop` takes a loop strategy and a function and returns the function
  mapped over the batch dimensions of its arguments. The strategy decides how:
  vectorized, scanned, or chosen by platform.
- `jaxmore.filter_jit` takes a function and returns it compiled. Array arguments
  are traced and every other argument is part of the compile cache key.
- `jaxmore.structured` takes processors for the arguments and the result and
  returns a decorator, so a function can take and return plain arrays while
  working on structured objects inside.

Three more pieces have a different shape. `jaxmore.bounded_while_loop` takes a
condition, a body and a starting value, and returns the final value of the loop;
it is a `lax.scan` underneath, so reverse mode works. `jaxmore.error_if` returns
its first argument, or raises when a condition holds, and works inside `jit`.
And `jaxmore.nn` holds `AbstractScanNNTrainer`, a base class whose `run` method
trains a network by scanning over epochs and batches, with the helpers
`shuffle_and_batch` and `masked_mean`.

The default path for most programs is short. Write the function for one element.
Wrap it with `vmap` or `loop` to map it over a batch. Wrap the result with
`filter_jit` if you want it compiled and it takes arguments that are not arrays.
If the function has a loop you need to differentiate, use `bounded_while_loop`.
[Solve and differentiate Kepler's equation for a batch of orbits](../tutorials/kepler.md)
does exactly this, one step at a time.

The reasons behind some of the choices have their own pages:
[About the `filter_jit` compile cache](../explanation/filter-jit-cache.md),
[About `bounded_while_loop`](../explanation/bounded-while-loop.md),
[About loop strategies](../explanation/loop-strategies.md) and
[About padding and masks in scan training](../explanation/padding-and-masks.md).
