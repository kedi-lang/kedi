"""Model classes a test package publishes under ``models:`` (tests/test_package_models.py).

Each answers with the model name it was built with and the settings it received, so a test
sees which class served a call and what reached it.
"""

from __future__ import annotations

from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import BinaryContent, FilePart, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.profiles import ModelProfile


class EchoModel(Model):
    """A Pydantic AI model that takes no tools and answers in text."""

    kedi_settings = frozenset({"image_size"})

    def __init__(self, model: str) -> None:
        super().__init__(profile=ModelProfile(supports_tools=False))
        self.name = model

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def system(self) -> str:
        return "fake"

    async def request(self, messages: Any, model_settings: Any, model_request_parameters: Any):
        size = (model_settings or {}).get("image_size")
        return ModelResponse(parts=[TextPart(f"pydantic:{self.name}:{size}")])


class EchoChatModel(BaseChatModel):
    """A LangChain chat model that takes no tools and answers in text."""

    kedi_settings: ClassVar[frozenset[str]] = frozenset({"image_size"})
    profile: Any = {"tool_calling": False, "structured_output": False}
    model: str
    image_size: str | None = None

    @property
    def _llm_type(self) -> str:
        return "fake-echo"

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any):
        text = f"langchain:{self.model}:{self.image_size}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class SpeechModel(Model):
    """A Pydantic AI model that speaks: it answers with a WAV of the prompt's length."""

    kedi_speech = True

    def __init__(self, model: str) -> None:
        super().__init__(profile=ModelProfile(supports_tools=False))
        self.name = model
        self.received: list[tuple[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def system(self) -> str:
        return "fake"

    async def request(self, messages: Any, model_settings: Any, model_request_parameters: Any):
        prompt = messages[-1].parts[0].content
        self.received.append((prompt, model_settings))
        if prompt == "fail":
            raise RuntimeError("the speech service is down")
        if prompt == "silence":
            return ModelResponse(parts=[TextPart("nothing to say")])
        audio = BinaryContent(data=b"RIFF" + prompt.encode(), media_type="audio/wav")
        return ModelResponse(parts=[FilePart(content=audio)])
