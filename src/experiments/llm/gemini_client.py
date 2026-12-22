import os
import time
from typing import Any, Optional, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from experiments.utils import SQLiteStorage
from .base import BaseLLMClient

T = TypeVar("T", bound=BaseModel)


class GeminiClient(BaseLLMClient):
    """
    Cliente Google Gemini (`google-genai`) com Structured Outputs (Pydantic),
    configuração determinística e rastreamento/cache em SQLiteStorage.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        temperature: Optional[float] = 0.0,
        seed: Optional[int] = 42,
        storage: Optional[SQLiteStorage] = None,
    ) -> None:
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "API key do Gemini não encontrada. Passe `api_key` ou defina GEMINI_API_KEY / GOOGLE_API_KEY."
            )

        sdk_client = genai.Client(api_key=resolved_key)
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

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
        }
        if self.temperature is not None:
            config_kwargs["temperature"] = self.temperature
        if self.seed is not None:
            config_kwargs["seed"] = self.seed
        if response_format is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_format

        config = types.GenerateContentConfig(**config_kwargs)

        try:
            res = self.client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )

            usage = getattr(res, "usage_metadata", None)
            if usage is not None:
                prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
                self.total_prompt_tokens += prompt_tokens
                self.total_completion_tokens += completion_tokens

            text_content = getattr(res, "text", None) or ""
            raw_response = text_content

            if response_format is not None:
                parsed = getattr(res, "parsed", None)
                if isinstance(parsed, response_format):
                    result: T | str = parsed
                elif text_content.strip():
                    result = response_format.model_validate_json(text_content)
                else:
                    raise ValueError(
                        "O modelo Gemini não retornou uma resposta estruturada válida."
                    )
                raw_response = result
            else:
                if not text_content:
                    raise ValueError("O modelo Gemini retornou conteúdo vazio.")
                result = text_content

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
