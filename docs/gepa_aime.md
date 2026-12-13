# Score an integer answer

This small math exercise uses the integer-answer format of AIME problems.
It illustrates the scoring contract with synthetic data. Save it as
`math.kedi` and follow the [GEPA guide](GEPA_GUIDE.md) for setup.

```kedi
@solve(question: str) -> int:
  > optimize: arithmetic:
    >> Solve <question>. The integer answer is [answer: int].
  = `answer`

@eval: solve:
  > data: rows:
    = `[("Find 17 squared.", {"n": 289}), ("Find 11 cubed modulo 100.", {"n": 31})]`
  > metric: exact(rows):
    = ```
    answer = solve(rows)
    correct = answer == expected["n"]
    return float(correct), "Correct" if correct else "Recheck powers and any requested modulus."
    ```
```

Run `kedi math.kedi --optimize --optimizer gepa` with a configured model.
The metric calls the procedure once. GEPA receives its rendered prompt,
validated answer and feedback. The capture stays an integer even if reflection
proposes a different way to reason about powers.

Both rows participate in validation because this dataset has fewer than four
rows and no explicit test data. Use additional unseen problems to check whether
the prefix generalizes.
