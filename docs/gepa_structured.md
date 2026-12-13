# Optimize typed support routing

A facilities ticket can belong to several queues. This example scores the set
of requested services, so a reordered list still gets full credit. Save it as
`routing.kedi`.

```kedi
@route(ticket: str) -> list[str]:
  > optimize: queues:
    >> Route <ticket> to plumbing, heating or electrical services.
    The applicable service names are [names: list[str]].
  = `names`

@eval: route:
  > data: tickets:
    = ```
    return [
        ("Sink drips and light flickers", {"services": ["plumbing", "electrical"]}),
        ("Radiator is cold", {"services": ["heating"]}),
    ]
    ```
  > metric: coverage(tickets):
    = ```
    found = set(route(tickets))
    wanted = set(expected["services"])
    score = len(found & wanted) / len(found | wanted)
    return score, f"Missing {sorted(wanted - found)}, extra {sorted(found - wanted)}"
    ```
```

After [setup](GEPA_GUIDE.md), run
`kedi routing.kedi --optimize --optimizer gepa`. All reference sets here are
nonempty. If you add tickets with no applicable queue, define the score for
two empty sets before dividing. Use [the feedback exercise](gepa_papillon.md)
to check that the metric rewards the intended behavior.
