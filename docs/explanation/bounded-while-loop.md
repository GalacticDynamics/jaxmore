# About `bounded_while_loop`

Why is a bounded loop a `lax.scan`, and what does the bound cost?

## Why a scan

`jax.lax.while_loop` runs until its condition fails, and the number of
iterations is not known when JAX traces it. Reverse-mode differentiation needs
to remember what each iteration did, which needs a known length.
`bounded_while_loop` supplies that length: it runs a `lax.scan` of `max_steps`
steps, so the program has a fixed shape and `jax.grad` can differentiate it.

A scan of fixed length would normally run the body every step. To keep the
semantics of a `while`, the carry holds an extra flag, `done`. At each step the
loop decides whether to continue, which needs `done` to be false and the
condition to hold, and applies the body only then. Once the condition fails,
`done` becomes true and stays true, and the remaining steps return the carry
unchanged. At run time the body is not executed after that point, though it is
still traced and compiled.

## Two conditionals, not one

The step uses two `lax.cond`s one after the other, not nested. The first only
returns a boolean, so once the loop is done it skips the condition function
without touching the carry. The second applies the body or returns the carry.
Nested conditionals make XLA copy the carry on every step, which costs time in
proportion to the size of the carry. With two in sequence, XLA can update the
carry in place.

## What happens at the bound

If `done` is still false after `max_steps`, the condition would still hold and
the `while` loop would have continued. This is an overflow, and by default
`bounded_while_loop` raises rather than return a carry that does not satisfy the
condition. Passing `check_termination=False` returns the carry after exactly
`max_steps` steps instead.

The check uses `equinox.error_if` when Equinox is installed and
`jaxmore.error_if` otherwise. The two raise different exception types, both
subclasses of `RuntimeError`, which is why the how-to guide catches
`RuntimeError`. With Equinox the error check can be removed by the compiler when
the result is unused, so assign the result of the loop for the check to run. The
internal `error_if` uses a host callback, which is never removed and runs on the
CPU.

## Related pages

- [How to differentiate through a while loop](../how-to/differentiate-a-while-loop.md)
  to use it.
- [Solve and differentiate Kepler's equation for a batch of orbits](../tutorials/kepler.md)
  for a solver built on it.
- [Errors and warnings](../reference/errors.md) for the exact message.
