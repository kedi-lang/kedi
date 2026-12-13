# Design feedback for sensitive support tickets

Use the synthetic [support routing example](gepa_structured.md). Evaluate
whether its metric gives reflection enough detail to improve the next prefix.

| Queues returned for the sink and light ticket | Score | Feedback |
| --- | --- | --- |
| plumbing | 0.5 | Missing electrical |
| plumbing, electrical | 1 | No missing or extra queues |
| plumbing, electrical, heating | 2/3 | Extra heating |

Compute the score and explanation from the same procedure result. Calling
the procedure again could produce a different answer and doubles the work.
Keep the feedback specific to the error, such as missing a second service.
Avoid giving a general reward for longer lists.

## Limit disclosure

The reflector receives the rendered prompt and generated outputs in addition
to the feedback. Removing names from feedback alone leaves names in the
ticket visible. Replace personal details with synthetic equivalents before
building the dataset. Review the model selected by
`--optimizer-reflection-model`, its credentials and the local search state
before using sensitive inputs.

To compare feedback policies, use separate copies of the program with the
same synthetic rows and budget. Keep fresh tickets aside for evaluation.
The [GEPA guide](GEPA_GUIDE.md) explains validation and how to restart a run.
