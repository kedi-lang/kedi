# Publishing Models

A Kedi package can publish models: a prefix that `> model: <prefix>/<name>`
selects on the Pydantic AI and LangChain adapters, served by model classes the
package ships. Use this for a provider the frameworks do not resolve, such as an
image or speech service. A model is not an adapter: the program keeps its
adapter, and the package supplies the model that adapter calls.

## The Manifest

```kedi
> package: fal:
  version: 0.1.0
  source: src/fal
  python_dependencies:
    kedi-fal==0.1.0
  models:
    fal:
      pydantic: kedi_fal:FalModel
      langchain: kedi_fal:ChatFal
```

- **The key under `models:` is the prefix.** It follows the package name rules
  and cannot be Kedi's own (`codex`, `typesafe`, `laya`) or a provider Pydantic
  AI or LangChain already resolves.
- **Each entry names a class per framework adapter**, `pydantic:` and
  `langchain:`, as `module:Class`. Name only the adapters the models run on:
  Kedi refuses any other adapter, and an agent harness, before a request, and
  the editor reports it as you type.
- **Nothing is imported at install or import.** The class's module comes from
  the interpreter running Kedi, usually through `python_dependencies`, and is
  imported when a program selects the model.

[Package Manifest](../reference/package-manifest.md#models) lists the
validation rules.

## Selecting a Model

```kedi
> import: fal
> adapter: pydantic
> model: fal/flux/schnell
[img: Image] << Draw a cat.
```

The text after the first slash, `flux/schnell` here, is passed to the class
unchanged; the class decides what it names. The prefix is selectable only in a module that imports the
package, as with [package adapters](../reference/package-manifest.md#adapters):
a procedure written there keeps its model wherever it is called, and two
imported packages declaring one prefix fail at import. A package model cannot
be a `> fallback:`.

## The Class Contract

`kedi.agent_adapter.PublishedModel` is the protocol a class follows:

```python
from typing import ClassVar, Protocol


class PublishedModel(Protocol):
    kedi_settings: ClassVar[frozenset[str]]

    def __init__(self, *, model: str) -> None: ...
```

- **Construction.** Kedi builds the class with `Class(model=<name>)`, once per
  model name and runtime. A name the class cannot serve, such as a speech
  endpoint where it draws images, should raise there: the error reaches the
  program before any request.
- **Type.** The class is the framework's own model type: a subclass of Pydantic
  AI's `Model`, or of LangChain's `BaseChatModel`. Kedi calls it the way it
  calls any model of that framework.
- **Settings.** `kedi_settings` names the `> settings:` the class takes beyond
  the framework's own. Kedi refuses any other name before the request. On
  Pydantic AI the values arrive in `request(..., model_settings, ...)`; on
  LangChain each name must be a model field, which Kedi sets on a copy of the
  model for the call. Reuse a name Kedi already has (`seed`, `voice`,
  `timeout`) before adding one.
- **Retries.** Under a `> budget:` with a request limit, Kedi refuses a model
  whose client retries on its own. A class that sends each request once
  exposes `max_retries = 0`.

### Media Output

A capture's type decides what the model must return.

| Capture | Pydantic AI class | LangChain class |
| --- | --- | --- |
| `[x: Image] <<` | profile `supports_image_output=True`; answer with `FilePart(BinaryImage(...))` | `profile = {"image_outputs": True}`; answer with an `image` content block carrying `base64` and `mime_type` |
| `[x: Audio] <<` | class attribute `kedi_speech = True`; answer with `FilePart(BinaryContent(..., media_type="audio/wav"))` (any audio type). `voice` and `timeout` arrive in `model_settings` | `profile = {"audio_outputs": True}`; answer with an `audio` content block carrying `base64` and `mime_type` |
| text or a typed value | the framework's usual text or tool-call answer | the framework's usual text or tool-call answer |

A model that takes no tools says so in its profile (`supports_tools=False` on
Pydantic AI, `"tool_calling": False` on LangChain); Kedi then offers it none.

A model that can stream its speech, for `[x: Stream[Audio]] <<`, has one more
method, the same on either framework:

```python
from collections.abc import AsyncGenerator, Mapping
from typing import Any

from kedi.streams import AudioChunk


async def kedi_speech_stream(
    self, prompt: str, *, instructions: str | None, settings: Mapping[str, Any]
) -> AsyncGenerator[AudioChunk, None]:
    async for data in your_service.stream(prompt, voice=settings.get("voice")):
        yield AudioChunk(data, sample_rate=24000, format="pcm16")
```

The method follows these rules:

- **Chunk size.** Yield chunks as they arrive, in any size. Kedi re-frames `pcm16`
  at sample boundaries and joins the chunks into the call's value.
- **Format.** Ask the service for PCM where it offers it. `mp3` chunks stream as
  opaque slices.
- **Settings.** `settings` holds `voice` when the program sets one; on Pydantic
  AI it also holds the profile's model settings.
- **Ending early.** Kedi closes the generator when the call ends early, so close
  the service's stream in a `finally`.
- **What it unlocks.** Having the method is what lets the model run a
  `Stream[Audio]` capture.

The request text the model reads is Kedi's rendered request
([Rendered Request](rendered-request.md)): attachments come as framework media
parts, beside a text part that names them. A model that sends only a prompt,
such as an image service, should take the user's text parts and the media it
supports.

## A Minimal Pair

```python
from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import BinaryImage, FilePart, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.profiles import ModelProfile


class ImageModel(Model):
    kedi_settings: ClassVar[frozenset[str]] = frozenset({"image_size"})

    def __init__(self, *, model: str) -> None:
        super().__init__(profile=ModelProfile(supports_tools=False, supports_image_output=True))
        self.endpoint = model

    @property
    def model_name(self) -> str:
        return self.endpoint

    @property
    def system(self) -> str:
        return "example"

    async def request(self, messages, model_settings, model_request_parameters):
        size = (model_settings or {}).get("image_size")
        png = await draw(self.endpoint, messages, size)  # the service call
        return ModelResponse(parts=[FilePart(BinaryImage(data=png, media_type="image/png"))])


class ChatImage(BaseChatModel):
    kedi_settings: ClassVar[frozenset[str]] = frozenset({"image_size"})
    profile: Any = {"image_outputs": True, "tool_calling": False}
    model: str
    image_size: str | None = None

    @property
    def _llm_type(self) -> str:
        return "example-image"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("this model runs asynchronously")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        png = await draw(self.model, messages, self.image_size)
        block = {"type": "image", "base64": encode(png), "mime_type": "image/png"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=[block]))])
```

## Testing

Install the package into a temporary registry (`KEDI_HOME` pointing at a
temporary directory, then `kedi install path/to/package.kedi`) and run a
program that imports it. Kedi's own tests, `tests/test_package_models.py`, do
this with fake model classes that report the model name and settings they
received.
