import time
from typing import Any, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from experiments.utils import SQLiteStorage
from .base import BaseLLMClient

T = TypeVar("T", bound=BaseModel)


class OpenAIClient(BaseLLMClient):
    """
    Cliente OpenAI com Structured Outputs (Pydantic),
    configuração de geração e rastreamento em SQLiteStorage.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = 0.0,
        seed: int = 42,
        storage: Optional[SQLiteStorage] = None,
    ) -> None:
        sdk_client = OpenAI(api_key=api_key, base_url=base_url)
        super().__init__(sdk_client=sdk_client, storage=storage)

        self.client = sdk_client
        self.model = model
        self.temperature = temperature
        self.seed = seed

        self.call_count = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: Optional[Type[T]] = None,
        metadata: Optional[dict[str, Any]] = None,
        use_cache: bool = True,
    ) -> T | str:
        if use_cache:
            cached = self._get_cached_trace(
                metadata=metadata,
                response_format=response_format,
            )
            if cached is not None:
                return cached
        
        start_time = time.perf_counter()
        self.call_count += 1

        raw_response: BaseModel | str = ""
        parsed_ok = False
        error_msg: Optional[str] = None
        prompt_tokens: Optional[int] = None
        completion_tokens: Optional[int] = None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "seed": self.seed,
        }

        if response_format is not None:
            kwargs["response_format"] = response_format

        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        try:
            res = self.client.chat.completions.parse(**kwargs)

            if res.usage:
                prompt_tokens = res.usage.prompt_tokens or 0
                completion_tokens = res.usage.completion_tokens or 0
                self.total_prompt_tokens += prompt_tokens
                self.total_completion_tokens += completion_tokens

            message = res.choices[0].message
            raw_response = message.content or ""

            if message.refusal:
                raw_response = message.refusal
                raise ValueError(f"Model refusal: {message.refusal}")

            if response_format is not None:
                if message.parsed is None:
                    raise ValueError(
                        "O modelo não retornou uma resposta estruturada válida."
                    )
                result: T | str = message.parsed
                raw_response = result
            else:
                if message.content is None:
                    raise ValueError("O modelo retornou conteúdo vazio.")
                result = message.content

            parsed_ok = True
            return result

        except Exception as e:
            parsed_ok = False
            error_msg = str(e)
            raise

        finally:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            self._save_trace(
                model=self.model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                raw_response=raw_response,
                metadata=metadata,
                parsed_ok=parsed_ok,
                error_msg=error_msg,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
            )

    def get_metrics(self) -> dict[str, int]:
        return {
            "calls": self.call_count,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": (
                self.total_prompt_tokens + self.total_completion_tokens
            ),
        }