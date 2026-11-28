from abc import ABC, abstractmethod
from typing import Any, Optional, Type, TypeVar
from pydantic import BaseModel


T = TypeVar("T", bound=BaseModel)

class BaseLLMClient(ABC):
    def __init__(self, sdk_client: Any, storage: Any) -> None:
        self.sdk_client = sdk_client
        self.storage = storage
        self.base_metadata: dict[str, Any] = {}

    def set_context(self, **kwargs: Any) -> None:
        """Atualiza o contexto hierárquico (urn_norma, id_proposicao, mode)."""
        self.base_metadata.update(kwargs)

    def _get_cached_trace(
        self,
        metadata: Optional[dict[str, Any]] = None,
        response_format: Optional[Type[T]] = None,
    ) -> Optional[T | str]:
        if not self.storage:
            return None

        full_metadata = {**self.base_metadata, **(metadata or {})}
        print(full_metadata)
        required = ("urn_norma", "id_proposicao", "mode", "etapa")
        if not all(full_metadata.get(k) is not None for k in required):
            return None

        raw = self.storage.get(**full_metadata)
        if raw is None:
            return None

        if response_format is not None:
            return response_format.model_validate_json(raw)
        return raw
    
    def _save_trace(
            self,
            *,
            model: str,
            system_prompt: str,
            user_prompt: str,
            raw_response: Any,
            metadata: Optional[dict[str, Any]] = None,
            parsed_ok: bool = True,
            error_msg: Optional[str] = None,
            prompt_tokens: Optional[int] = None,
            completion_tokens: Optional[int] = None,
            latency_ms: Optional[float] = None,
        ) -> None:
            if not self.storage:
                return
            full_metadata = {**self.base_metadata, **(metadata or {})}
            if not full_metadata.get("urn_norma"):
                return

            self.storage.save(
                **full_metadata,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                raw_response=raw_response,
                parsed_ok=parsed_ok,
                error_msg=error_msg,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
            )

    @abstractmethod
    def call(self, prompt: str, **kwargs: Any) -> str:
        """Send a prompt to the underlying LLM SDK and return the text response."""
        ...