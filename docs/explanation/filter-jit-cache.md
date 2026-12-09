# About the `filter_jit` compile cache

Why does `filter_jit` compile again when a number changes, and why does it never
need `static_argnums`?

## The split

`jax.jit` makes you say which arguments are static. `filter_jit` decides from
the values. It flattens the function and its arguments as pytrees and sorts the
leaves into two groups. Array leaves, which are JAX arrays and the NumPy arrays
and scalars `jax.jit` accepts, are traced. Every other leaf, such as a Python
number, a string or a function, is static. This is the same split as the default
filter of `equinox.filter_jit`, without the Equinox dependency.

## What the cache is keyed on

A compiled program is reused when the pytree structure is the same, the array
leaves have the same shapes and dtypes, and every static leaf has the same type
and compares equal with `==` to the one in the earlier call. The comparison is
`==`, as it is for `static_argnums` in `jax.jit`.

The types are part of the key because Python considers `1`, `1.0` and `True`
equal, and they trace differently. Without the type, a call with `True` could
reuse a program built for `1`.

A static Python number is therefore part of the program. A new value for it is a
new program. The reason `filter_jit` does this is that the number may steer
Python control flow while tracing, so JAX cannot treat it as a traced value
without changing what the function means. If the number only feeds arithmetic
and varies from call to call, you choose that by passing it as an array.

## Functions are compared by identity

The wrapped function is itself a static leaf, so a module-level function that
you wrap again on every call still finds its compiled program. Functions compare
by identity instead of by what they do, so a `functools.partial` or a lambda
made on each call is a new object each time and never matches. An
`equinox.Partial` avoids this, because it is a pytree and `filter_jit` flattens
it into its function and its arguments.

The same comparison has a consequence for objects. If a static object compares
by identity and its contents change between calls, a cache hit still uses the
values it had when the program was built, because those values were compiled in.

## Related pages

- [How to avoid recompiling a `filter_jit` function](../how-to/avoid-recompiling.md)
  for what to change when a call compiles again.
- [API reference](../reference/api.md) for `fallback` and the error for an
  unhashable leaf.
