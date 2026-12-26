"""Cliente local para Ollama con salida JSON, validación Pydantic y reintentos."""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from ai.response_validator import parse_json_object, validation_error_summary
from config import AppSettings
from core.errors import JobCancelled, OllamaConnectionError, OllamaError, OllamaValidationError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout: int = 600,
        temperature: float = 0.2,
        num_ctx: int = 16384,
        max_retries: int = 2,
        use_schema: bool = True,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.max_retries = max(0, max_retries)
        self.use_schema = use_schema
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=5.0, read=float(timeout), write=60.0, pool=5.0),
            transport=transport,
            trust_env=False,
        )

    @classmethod
    def from_settings(cls, settings: AppSettings, max_retries: int = 2) -> "OllamaClient":
        return cls(
            settings.ollama_url,
            settings.ollama_model,
            timeout=settings.ollama_timeout,
            temperature=settings.ollama_temperature,
            num_ctx=settings.ollama_num_ctx,
            max_retries=max_retries,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ discovery
    def list_models(self, timeout: float = 5.0) -> list[dict[str, Any]]:
        try:
            response = self._client.get("/api/tags", timeout=timeout)
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(self._connection_message()) from exc
        except httpx.TimeoutException as exc:
            raise OllamaConnectionError("Ollama no respondió a tiempo. ¿Está ejecutándose `ollama serve`?") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Respuesta inválida de Ollama: {exc}") from exc
        models = data.get("models", []) if isinstance(data, dict) else []
        return [m for m in models if isinstance(m, dict) and m.get("name")]

    def list_model_names(self, timeout: float = 5.0) -> list[str]:
        return sorted({str(m["name"]) for m in self.list_models(timeout=timeout)})

    def check_model_available(self) -> tuple[bool, str]:
        try:
            names = self.list_model_names()
        except OllamaError as exc:
            return False, str(exc)
        if self.model in names:
            return True, f"Modelo «{self.model}» disponible en Ollama."
        # Ollama acepta el nombre sin etiqueta :latest
        base_names = {n.split(":")[0]: n for n in names}
        if ":" not in self.model and self.model in base_names:
            return True, f"Modelo «{self.model}» disponible en Ollama."
        if names:
            return False, f"El modelo «{self.model}» no está instalado. Disponibles: {', '.join(names)}."
        return False, "Ollama responde, pero no hay modelos instalados. Ejecuta `ollama pull qwen2.5-coder:7b-32k`."

    def _connection_message(self) -> str:
        return (
            f"No se pudo conectar con Ollama en {self.base_url}. Inicia el servicio con `ollama serve` "
            "y comprueba la URL en Configuración."
        )

    # ----------------------------------------------------------------- generation
    def _post_chat(self, messages: list[dict[str, str]], fmt: Any) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": fmt,
            "keep_alive": "10m",
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": 3072,
                "top_p": 0.9,
            },
        }
        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(self._connection_message()) from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(
                f"Ollama agotó el tiempo de espera ({self.timeout}s). Reduce la cantidad de clips o aumenta "
                "`ollama_timeout` en Configuración."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Error de comunicación con Ollama: {exc}") from exc
        if response.status_code >= 400:
            detail = ""
            try:
                detail = str(response.json().get("error") or "")
            except ValueError:
                detail = response.text[:300]
            if response.status_code == 404:
                raise OllamaError(f"Ollama no encuentra el modelo «{self.model}». {detail}".strip())
            raise OllamaError(f"Ollama devolvió HTTP {response.status_code}: {detail[:300]}")
        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaError("Ollama devolvió una respuesta que no es JSON.") from exc
        content = ((data.get("message") or {}).get("content") or "").strip()
        if not content:
            raise OllamaError("Ollama devolvió una respuesta vacía.")
        return content

    def _chat(self, messages: list[dict[str, str]], schema: dict[str, Any] | None) -> str:
        fmt: Any = "json"
        if self.use_schema and schema:
            fmt = schema
        try:
            return self._post_chat(messages, fmt)
        except OllamaError as exc:
            message = str(exc)
            # Algunos modelos/versiones rechazan el JSON Schema estricto: reintentar con modo JSON simple.
            if fmt != "json" and ("format" in message.lower() or "schema" in message.lower() or "HTTP 400" in message):
                logger.warning("Ollama rechazó el esquema JSON; reintentando con format=json: %s", message[:200])
                return self._post_chat(messages, "json")
            raise

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        *,
        schema: dict[str, Any] | None = None,
        post_validator: Callable[[T], T] | None = None,
        extra_instructions: str = "",
        cancel_check: Callable[[], bool] | None = None,
        context_label: str = "respuesta",
    ) -> tuple[T, str]:
        """Solicita JSON, lo valida con Pydantic y reintenta con feedback si falla.

        `post_validator` permite validaciones adicionales (por ejemplo, que los
        timestamps pertenezcan al video). Si lanza una excepción se considera un
        intento fallido y se pide al modelo que corrija.
        """
        base_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        extra_schema = schema or self._json_schema(response_model)
        messages = list(base_messages)
        last_error = ""
        last_raw = ""
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            if cancel_check and cancel_check():
                raise JobCancelled("Trabajo cancelado por el usuario")
            logger.info("Ollama [%s] intento %d/%d modelo=%s", context_label, attempt, attempts, self.model)
            raw = self._chat(messages, extra_schema)
            last_raw = raw
            try:
                parsed = parse_json_object(raw)
                result = response_model.model_validate(parsed)
                if post_validator is not None:
                    result = post_validator(result)
                return result, raw
            except JobCancelled:
                raise
            except Exception as exc:  # ValidationError, ValueError, AnalysisError de post-validación
                last_error = validation_error_summary(exc)
                logger.warning("Ollama [%s] intento %d inválido: %s", context_label, attempt, last_error)
                if attempt >= attempts:
                    break
                correction = (
                    "Tu respuesta anterior no pasó la validación. Corrígela y devuelve SOLO el objeto JSON válido, "
                    "sin texto adicional ni bloques Markdown.\n"
                    f"Errores detectados: {last_error}\n"
                    "Revisa especialmente: start y end numéricos en segundos, start < end, dentro de la duración real, "
                    "todas las puntuaciones 0-10 presentes, y la estructura exacta solicitada."
                )
                if extra_instructions:
                    correction += "\n" + extra_instructions
                messages = base_messages + [
                    {"role": "assistant", "content": raw[:6000]},
                    {"role": "user", "content": correction},
                ]
        raise OllamaValidationError(
            f"Ollama devolvió una respuesta inválida tras {attempts} intento(s): {last_error}",
            attempts=attempts,
            last_response=last_raw[:2000],
        )

    @staticmethod
    def _json_schema(response_model: type[BaseModel]) -> dict[str, Any] | None:
        try:
            return response_model.model_json_schema()
        except Exception:  # pragma: no cover
            return None
