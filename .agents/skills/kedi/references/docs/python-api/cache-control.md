# Python Cache Control

These helpers inspect process-local parse and response caches only. They do not control provider prompt caching.

## Inspect Cache State

```python
info = kedi.cache_info()
print(info.parse_entries)
print(info.response_entries)
```

`CacheInfo` is a frozen dataclass with counts for the process-memory parse and
response caches. It does not report codegen, optimized prompt, GEPA checkpoint,
or adapter-provider caches.


## Clear Caches

```python
kedi.clear_cache()
```

This clears parsed programs and completed response entries. It also advances a
cache generation: a request already in flight may finish for its current
callers, but it cannot repopulate the newly cleared cache.

Response caching is opt-in per `query` or `bind` with `cache=True`. Parse
caching is always source-hash based. Each cache retains at most 1,024 entries
and evicts the oldest inserted entry when full. Concurrent identical response
misses coalesce; failed calls are never stored. A recursive same-thread request
for the same cache key raises instead of deadlocking.

The key covers what the program receives, in its order: tools, the bound
arguments with their defaults applied, registered types and the environment.
Containers keep the order the program iterates them in (a dict's insertion
order, a set's iteration order), and arguments that share an object (`a is b`,
`a is b[0]`) key differently from equal separate objects. Scalars, enums, dates,
decimals, UUIDs and paths key by value; other objects by their instance
`__dict__` and slots; callables and objects without readable state by a
process-local identity token. The backend, model, fallback models, guards and
the rest of the resolved profile are part of the key. Execution limits such as
`loop_iteration_limit` are not: a cached result returns without running again.

Known limits: the key does not see the identity of scalars (`x is y` for two
equal integers or NaNs), a mutable value held inside a `slice`, or a change
made between calls to an object keyed by its identity token (a `deque`, a
callable instance) or to an enum member's attributes. Use `cache=False` for
calls whose answer depends on those, or call `kedi.clear_cache()` after the change.
Mutable results are
copied where possible; results that cannot be deep-copied retain their shared
reference, so callers must not mutate them.
