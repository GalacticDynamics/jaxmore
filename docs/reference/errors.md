# Errors and warnings

The exact text of the errors jaxmore raises, grouped by exception type and then
by the function that raises them. Values filled in at run time appear in angle
brackets, such as `<n>`. Each entry gives the call that raises it, the cause,
and the fix.

JAX raises its own errors for the rest, such as the shape error `jax.vmap` gives
for a keyword argument that is not an array.

## `TypeError`

`Cannot instantiate <class>: loop strategies are tags` : **When.** You call a
class from `jaxmore.loop_strategies`, such as `Scan()`. **Cause.** Strategies
are passed to `loop` as classes and never instantiated. **Fix.** Pass the class
itself: `loop(Scan, f)`.

`no implementation for loop strategy <strategy>` : **When.** `loop` gets a class
that has no implementation, such as `AbstractVMap`. **Cause.** Only `Determine`,
`NoLoop`, `Scan`, `Vectorize` and `VMap` are implemented. **Fix.** Pass one of
those.

`a looped function needs at least one array in its positional arguments; keyword arguments are not mapped`
: **When.** You call a function returned by `loop` with no positional array.
**Cause.** Only positional arguments are mapped, so there was nothing to map
over. **Fix.** Pass the arrays to map as positional arguments.

`signature '<signature>' expects <n> arguments, got <m>` : **When.** You call a
function returned by `loop` with a number of positional arguments that differs
from the number of groups in `signature`. **Cause.** The signature describes <n>
arguments. **Fix.** Change the signature or the call so the counts match.

`filter_jit: the static leaf <path> of type '<type>' is not hashable, so it can't be part of the compile cache key. Make it hashable, pass it as an array, or use filter_jit(fn, fallback='eager').`
: **When.** You call a `filter_jit` function with a leaf that is not an array
and has no hash, such as a `set`. **Cause.** Static leaves key the compile
cache, so they must be hashable. **Fix.** Use a hashable value such as a `tuple`
or `frozenset`, pass the value as an array, or wrap with `fallback="eager"` to
run that call without jit.

`filter_jit: the arguments can't be flattened as pytrees: <JAX message>` :
**When.** You call a `filter_jit` function with arguments JAX cannot flatten,
such as a dict whose keys cannot be sorted. **Cause.** The message ends with
JAX's reason. **Fix.** Change the argument so it flattens, or wrap with
`fallback="eager"`.

`ins[1] (args_f) provides a *args processor, but the decorated function has no *args parameter`
: **When.** You decorate with `structured` and give a callable in the second
slot of `ins`. **Cause.** The function has no `*args` for it to apply to.
**Fix.** Remove the second slot, or add `*args` to the function.

`ins[3] (kwargs_f) provides a **kwargs processor, but the decorated function has no **kwargs parameter`
: **When.** You decorate with `structured` and give a callable in the fourth
slot of `ins`. **Cause.** The function has no `**kwargs` for it to apply to.
**Fix.** Remove the fourth slot, or add `**kwargs` to the function.

## `ValueError`

`not a valid gufunc signature: '<signature>'` : **When.** You pass `loop` a
malformed `signature`. **Cause.** It is not a NumPy generalized ufunc signature
such as `"(n),()->()"`. **Fix.** Write each argument as a parenthesized,
comma-separated list of dimension names or numbers.

`argument of shape <shape> has fewer dimensions than <dims>` : **When.** You
call a function returned by `loop` with an argument that has fewer dimensions
than its group in `signature`. **Cause.** The core dimensions of the signature
must fit in the argument's shape. **Fix.** Pass an array with at least those
dimensions, or change the signature.

`inconsistent size for core dimension '<name>': <a> vs <b>` : **When.** Two
arguments of a `loop` call give a named core dimension different sizes.
**Cause.** A named core dimension has one size across all arguments. **Fix.**
Pass arrays whose sizes agree, or use different names.

`max_steps must be a non-negative Python int.` : **When.** You call
`bounded_while_loop` with a `max_steps` that is negative or is not a Python
`int`. **Cause.** `max_steps` sets the length of the scan, which JAX needs when
tracing. **Fix.** Pass a non-negative Python `int`.

`` `ins` must be a tuple with at most 4 elements. `` : **When.** You pass
`structured` an `ins` tuple of more than four elements. **Cause.** `ins` has
four slots: positional, `*args`, keyword-only and `**kwargs`. **Fix.** Use at
most four.

`structured: outs expects <n> values, got <m>` : **When.** The decorated
function returns a sequence of <m> values and `outs` is a tuple of <n>
processors. **Cause.** `outs` is applied element by element. **Fix.** Make the
tuple the same length as the return value.

`batch_size must be a positive int, got <batch_size>.` : **When.** You call
`shuffle_and_batch` with a `batch_size` that is not a positive `int`. **Cause.**
`batch_size` sets the shape of the batches. **Fix.** Pass a positive `int`.

`all arrays must share the mask's leading dimension (N=<N>), but args[<i>] has shape <shape>.`
: **When.** You call `shuffle_and_batch` with an array whose first dimension
differs from the length of `mask`. **Cause.** Every array has one row per sample
in `mask`. **Fix.** Pass arrays whose first dimension is `N`.

## `RuntimeError`

`bounded_while_loop exceeded max_steps without cond_fn becoming False.` :
**When.** `cond_fn` still holds after `max_steps` steps, with
`check_termination=True`, the default. It is raised at run time, after the scan.
**Cause.** The loop needs more steps than `max_steps`, or never stops. **Fix.**
Raise `max_steps`, check the loop reaches its condition, or pass
`check_termination=False` to take the carry after exactly `max_steps` steps.
With Equinox installed the exception is `equinox.EquinoxRuntimeError`, whose
message begins with a preamble about the stack. Without it, the exception is
`jax.errors.JaxRuntimeError`. Catch `RuntimeError` to handle both.

## `jax.errors.JaxRuntimeError`

`<msg>` : **When.** You call `error_if(value, condition, msg)` and any element
of `condition` is true. **Cause.** The error is raised from a host callback,
with `msg` as its text. **Fix.** Whatever `msg` reports. Pass `on_error="off"`
to skip the check.

## `ImportError`

``jax_tqdm is required for progress bar support (show_pbar=True). Install it with the 'tqdm' extra, e.g. `pip install 'jaxmore[tqdm]'` or `uv add jaxmore --extra tqdm`.``
: **When.** You call `run` with `show_pbar=True` and `jax-tqdm` is not
installed. **Cause.** `jax-tqdm` is an optional dependency. **Fix.** Install the
`tqdm` extra, or leave `show_pbar` off.
