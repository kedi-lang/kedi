# Decisions Endpoints

OpenAI, Google and Cloudflare each serve decision models: they answer typed questions with
probabilities instead of generating text. Pydantic AI has a decision model for each endpoint,
and Kedi uses them as it uses Jev and Laya.

| Model id | Endpoint | Credentials |
| --- | --- | --- |
| `openai-decisions/<model>` | OpenAI's Decisions API | `OPENAI_API_KEY`; `OPENAI_BASE_URL` for a compatible endpoint |
| `google-decisions/<model>` | The Gemini API's decisions endpoint | `GOOGLE_API_KEY` |
| `cloudflare-decisions/<model>` | Workers AI | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |

Each provider names its own models, such as `openai-decisions/gpt-6-luna`,
`google-decisions/gemini-decision-1` and `cloudflare-decisions/@cf/cloudflare/clef`.

## Installation

The endpoints come with Kedi's Pydantic AI dependency. The decision layer, which turns a
template's captures into questions, is the `kedi-decisions` package:

```sh
uv add kedi-decisions
```

## A Kedi Program

```kedi
> import: decisions:
  Rubric

> judge: faithful(source: str):
    > adapter: pydantic
    > model: openai-decisions/gpt-6-luna
    > question: How faithfully does the subject summarize <source>?
    > verdict: `Rubric(["Unfaithful", "Partly faithful", "Fully faithful"])`

[check: JudgeResult] = `faithful(summary, source=article)`
= `[check.verdict, check.score]`
```

The same program runs with `> adapter: langchain`. Templates, judges, guards and approval
judges work on these models as on Jev and Laya:

- **Questions.** A capture becomes a question. A `bool` is a yes or no. A `Literal` is a
  choice among its options. A `Rubric` is scored against its levels. A `Probability` is the
  probability of yes.
- **Thresholds.** A `bool` is true when its probability is over `decision_boolean_threshold`,
  `0.85` unless `> settings:` sets it.
- **Evidence.** Each answer leaves decision evidence: probabilities, the rubric score and the
  confidence. A judge reads its `score` and `confidence` from it.

Kedi sends the questions through Pydantic AI's `DecisionModel.decide()` and keeps its own
decision layer. A Pydantic AI decision model passed as an object, as in
`PydanticAdapter(OpenAIDecisionsModel(...))`, is used the same way.

## Images

The three endpoints read images, sent as data with the prompt. Kedi refuses audio and video
for them before the call.

```kedi
> import: media
> model: google-decisions/gemini-decision-1

[photo: Image] = `image("package.png")`
[damaged: bool] << Does the package in <<photo>> show visible damage?
= `damaged`
```
