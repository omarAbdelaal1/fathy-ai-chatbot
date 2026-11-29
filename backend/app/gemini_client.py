import asyncio
import os
import random
import ssl
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Optional, TypeVar
from google import genai
from google.genai import types
from backend.app.config import Settings, get_settings
from backend.app.schemas import Message, Role

try:
    import truststore
except ImportError:  # pragma: no cover - fallback when truststore is not installed
    truststore = None  # type: ignore[assignment]

T = TypeVar("T")


class GeminiClientError(Exception):
    """Base exception for Gemini client interactions."""
    pass


class TokenBudgetExhaustedError(GeminiClientError):
    """Raised when the model reaches the MAX_TOKENS finish reason before producing usable output."""
    pass


class SafetyBlockedError(GeminiClientError):
    """Raised when the provider safety filters block generation."""
    pass


class EmptyOutputError(GeminiClientError):
    """Raised when the model produces an empty response without a specific failure reason."""
    pass


class ContextOverflowError(GeminiClientError):
    """Raised when unified input + generation tokens exceed the model's physical limit."""
    pass


class RateLimitExceededError(GeminiClientError):
    """Raised when Gemini API returns 429 / quota / rate-limit errors after retries."""
    pass


class ProviderUnavailableError(GeminiClientError):
    """Raised when the upstream model returns 503 UNAVAILABLE / temporary high demand."""
    pass


class ProviderConfigError(GeminiClientError):
    """Raised when API key authentication or model availability fails (401/403/404)."""
    pass


class ProviderTimeoutError(GeminiClientError):
    """Raised when token counting or generation exceeds its configured deadline."""
    pass


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    finish_reason: str
    model_used: Optional[str] = None


@dataclass
class StreamChunk:
    delta: Optional[str] = None
    result: Optional[GenerationResult] = None


def build_ssl_context() -> ssl.SSLContext:
    """
    Build a verified TLS context that trusts OS-installed root certificates
    instead of overriding them with certifi-only. Respects explicit SSL_CERT_FILE/DIR.
    """
    cafile = os.environ.get("SSL_CERT_FILE")
    capath = os.environ.get("SSL_CERT_DIR")
    if cafile or capath:
        return ssl.create_default_context(cafile=cafile, capath=capath)
    if truststore is not None:
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return ssl.create_default_context()


def _extract_status_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def _is_quota_or_rate_limit_error(exc: Exception) -> bool:
    """Return True when the exception indicates a 429 / quota / rate-limit failure."""
    if _extract_status_code(exc) == 429:
        return True
    msg = str(exc).lower()
    return any(token in msg for token in ("429", "resource_exhausted", "quota", "rate limit"))


def _map_provider_exception(exc: Exception) -> GeminiClientError:
    """Convert raw SDK / HTTP exceptions into sanitized domain exceptions."""
    if isinstance(exc, GeminiClientError):
        return exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ProviderTimeoutError("Provider request exceeded the configured timeout deadline.")

    status_code = _extract_status_code(exc)
    msg = str(exc).lower()

    if _is_quota_or_rate_limit_error(exc):
        return RateLimitExceededError("429: Provider quota or rate limit exceeded. Please retry shortly.")
    if status_code == 503 or "503" in msg or "unavailable" in msg or "high demand" in msg:
        return ProviderUnavailableError(
            "Service is temporarily unavailable due to high upstream demand (503). Please try again shortly."
        )
    if status_code == 504 or "504" in msg or "deadline_exceeded" in msg:
        return ProviderTimeoutError("Upstream provider request exceeded its deadline (504).")
    if status_code in (401, 403, 404) or any(
        tok in msg for tok in ("401", "403", "404", "api_key_invalid", "api key not valid", "permission_denied", "not_found")
    ):
        return ProviderConfigError(
            "Selected model is unavailable or the configured API key was rejected by the provider."
        )
    return GeminiClientError(f"Upstream provider failure ({type(exc).__name__}).")


def _is_transient_retryable(mapped_exc: GeminiClientError) -> bool:
    """Return True for transient single-key failures safe to retry with backoff."""
    return isinstance(mapped_exc, (RateLimitExceededError, ProviderUnavailableError, ProviderTimeoutError))


def _normalize_finish_reason(raw_reason: Any) -> str:
    value = getattr(raw_reason, "value", raw_reason)
    return str(value).split(".")[-1].upper()


async def _close_stream_safely(stream: Any) -> None:
    aclose_fn = getattr(stream, "aclose", None)
    if callable(aclose_fn):
        try:
            await aclose_fn()
        except Exception:
            pass


class GeminiService:
    """Single-key, single-model Gemini client with bounded exponential backoff + full jitter."""

    def __init__(
        self,
        client: Optional[Any] = None,
        settings: Optional[Settings] = None,
    ):
        self.settings = settings or get_settings()
        self._client: Optional[Any] = client

    def _ensure_client(self) -> Any:
        if self._client is None:
            api_key = self.settings.get_api_key()
            if not api_key:
                raise ProviderConfigError("GEMINI_API_KEY is not configured.")
            ssl_ctx = build_ssl_context()
            timeout_ms = max(1000, int(self.settings.generation_timeout_seconds * 1000))
            http_options = types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
                client_args={"verify": ssl_ctx},
                async_client_args={"ssl": ssl_ctx, "verify": ssl_ctx},
            )
            self._client = genai.Client(api_key=api_key, http_options=http_options)
        return self._client

    @property
    def client(self) -> Any:
        return self._ensure_client()

    async def aclose(self) -> None:
        """Best-effort close of the SDK client and underlying connectors."""
        if self._client is None:
            return
        c = self._client
        aio_obj = getattr(c, "aio", None)
        if aio_obj is not None and hasattr(aio_obj, "aclose"):
            try:
                await aio_obj.aclose()
            except Exception:
                pass
        if hasattr(c, "close"):
            try:
                c.close()
            except Exception:
                pass

    def _compute_backoff_delay(self, attempt_index: int, remaining_budget: float) -> Optional[float]:
        """Compute full-jitter exponential backoff clamped to remaining timeout budget."""
        if remaining_budget <= 0.01:
            return None
        base = self.settings.retry_base_delay_seconds
        max_delay = self.settings.retry_max_delay_seconds
        cap = min(max_delay, base * (2 ** attempt_index))
        delay = random.uniform(0.0, cap) if cap > 0 else 0.0
        # Reserve minimal slack so the retry call still has execution time
        return min(delay, max(0.0, remaining_budget - 0.01))

    async def _call_with_retry(
        self,
        operation: Callable[[Any], Awaitable[T]],
        timeout_budget: Optional[float] = None,
    ) -> T:
        client = self._ensure_client()
        max_attempts = max(1, self.settings.retry_max_attempts)
        total_budget = timeout_budget if timeout_budget is not None else self.settings.generation_timeout_seconds
        overall_deadline = time.monotonic() + total_budget
        last_mapped: Optional[GeminiClientError] = None

        for attempt in range(max_attempts):
            remaining = overall_deadline - time.monotonic()
            if remaining <= 0:
                raise last_mapped or ProviderTimeoutError(
                    "Provider request exceeded the configured timeout deadline."
                )

            try:
                return await asyncio.wait_for(operation(client), timeout=remaining)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                mapped = _map_provider_exception(exc)
                last_mapped = mapped
                if attempt + 1 < max_attempts and _is_transient_retryable(mapped):
                    sleep_s = self._compute_backoff_delay(attempt, overall_deadline - time.monotonic())
                    if sleep_s is not None:
                        if sleep_s > 0:
                            await asyncio.sleep(sleep_s)
                        continue
                raise mapped from exc

        assert last_mapped is not None
        raise last_mapped

    def get_generation_config(self) -> dict[str, Any]:
        """
        Build provider generation config with system_instruction and thinking_level='low',
        strictly omitting numeric thinking_budget.
        """
        return {
            "system_instruction": self.settings.system_instruction,
            "max_output_tokens": self.settings.max_output_tokens,
            "thinking_config": {
                "thinking_level": self.settings.thinking_level,
            },
        }

    def format_messages_for_provider(
        self, history: list[Message], current_user_msg: str
    ) -> list[dict[str, Any]]:
        """
        Format retained history and current message for the provider SDK.
        Maps application Role.ASSISTANT to provider role 'model'.
        """
        formatted: list[dict[str, Any]] = []
        for msg in history:
            provider_role = "model" if msg.role == Role.ASSISTANT else "user"
            formatted.append({
                "role": provider_role,
                "parts": [{"text": msg.content}],
            })

        formatted.append({
            "role": "user",
            "parts": [{"text": current_user_msg}],
        })
        return formatted

    async def count_tokens(self, formatted_contents: list[dict[str, Any]]) -> int:
        """
        Count actual provider input tokens (including system_instruction) with finite deadline.
        Developer API (mldev) rejects CountTokensConfig.system_instruction, so we include
        the system instruction in the counted contents list while keeping it in GenerateContentConfig.
        """
        counted_contents = list(formatted_contents)
        if self.settings.system_instruction and self.settings.system_instruction.strip():
            counted_contents.insert(
                0, {"role": "user", "parts": [{"text": self.settings.system_instruction}]}
            )

        async def _count(c: Any) -> int:
            res = await c.aio.models.count_tokens(
                model=self.settings.gemini_model,
                contents=counted_contents,
            )
            return getattr(res, "total_tokens", 0)

        return await self._call_with_retry(
            _count, timeout_budget=self.settings.token_count_timeout_seconds
        )

    async def _prepare_turn_request(
        self,
        history: list[Message],
        current_user_msg: str,
        precounted_prompt_tokens: Optional[int],
    ) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
        formatted_contents = self.format_messages_for_provider(history, current_user_msg)

        if precounted_prompt_tokens is not None:
            prompt_tokens = precounted_prompt_tokens
        else:
            prompt_tokens = await self.count_tokens(formatted_contents)

        context_limit = self.settings.model_context_limit or 1_048_576
        if prompt_tokens + self.settings.max_output_tokens > context_limit:
            raise ContextOverflowError(
                f"Unified token budget ({prompt_tokens} input + {self.settings.max_output_tokens} output) "
                f"exceeds model context limit of {context_limit}."
            )

        return formatted_contents, prompt_tokens, self.get_generation_config()

    def _finalize_generation_result(
        self,
        text: Optional[str],
        finish_reason_str: str,
        final_prompt_tokens: int,
    ) -> GenerationResult:
        if "SAFETY" in finish_reason_str:
            raise SafetyBlockedError("Response was blocked by provider safety filters.")

        if "MAX_TOKENS" in finish_reason_str and (not text or not text.strip()):
            raise TokenBudgetExhaustedError(
                f"Reasoning consumed the output budget before finishing response ({self.settings.max_output_tokens} tokens, MAX_TOKENS)."
            )

        if not text or not text.strip():
            raise EmptyOutputError("Provider returned empty or whitespace-only response text.")

        return GenerationResult(
            text=text.strip(),
            prompt_tokens=final_prompt_tokens,
            finish_reason=finish_reason_str,
            model_used=self.settings.gemini_model,
        )

    async def generate_turn(
        self,
        history: list[Message],
        current_user_msg: str,
        precounted_prompt_tokens: Optional[int] = None,
    ) -> GenerationResult:
        """
        Execute single-model synchronous turn with bounded exponential backoff + jitter on 429/503/timeout,
        inspect finish_reason, and return structured result.
        """
        formatted_contents, prompt_tokens, config = await self._prepare_turn_request(
            history, current_user_msg, precounted_prompt_tokens
        )

        async def _generate(c: Any) -> Any:
            return await c.aio.models.generate_content(
                model=self.settings.gemini_model,
                contents=formatted_contents,
                config=config,
            )

        response = await self._call_with_retry(
            _generate, timeout_budget=self.settings.generation_timeout_seconds
        )

        candidates = getattr(response, "candidates", None)
        if not candidates or len(candidates) == 0:
            raise EmptyOutputError("Provider returned no candidate responses.")

        candidate = candidates[0]
        finish_reason_str = _normalize_finish_reason(getattr(candidate, "finish_reason", "STOP"))
        usage = getattr(response, "usage_metadata", None)
        usage_prompt = getattr(usage, "prompt_token_count", None) if usage is not None else None
        final_prompt_tokens = (
            usage_prompt if type(usage_prompt) is int and usage_prompt > 0 else prompt_tokens
        )

        return self._finalize_generation_result(
            getattr(response, "text", None), finish_reason_str, final_prompt_tokens
        )

    async def stream_turn(
        self,
        history: list[Message],
        current_user_msg: str,
        precounted_prompt_tokens: Optional[int] = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Execute single-model streaming turn yielding visible text deltas and a final GenerationResult.
        Transient backoff retries happen strictly before any visible delta is emitted.
        """
        formatted_contents, prompt_tokens, config = await self._prepare_turn_request(
            history, current_user_msg, precounted_prompt_tokens
        )

        client = self._ensure_client()
        max_attempts = max(1, self.settings.retry_max_attempts)
        total_budget = self.settings.generation_timeout_seconds
        overall_deadline = time.monotonic() + total_budget
        last_mapped: Optional[GeminiClientError] = None

        for attempt in range(max_attempts):
            remaining = overall_deadline - time.monotonic()
            if remaining <= 0:
                raise last_mapped or ProviderTimeoutError(
                    "Provider request exceeded the configured timeout deadline."
                )

            emitted_any_delta = False
            text_parts: list[str] = []
            saw_candidate = False
            finish_reason_str = "STOP"
            final_prompt_tokens = prompt_tokens
            stream: Any = None

            try:
                stream = await asyncio.wait_for(
                    client.aio.models.generate_content_stream(
                        model=self.settings.gemini_model,
                        contents=formatted_contents,
                        config=config,
                    ),
                    timeout=remaining,
                )
                iterator = stream.__aiter__()
                while True:
                    chunk_remaining = overall_deadline - time.monotonic()
                    if chunk_remaining <= 0:
                        raise TimeoutError()
                    try:
                        chunk = await asyncio.wait_for(iterator.__anext__(), timeout=chunk_remaining)
                    except StopAsyncIteration:
                        break

                    cands = getattr(chunk, "candidates", None) or []
                    if cands:
                        saw_candidate = True
                        raw_fr = getattr(cands[0], "finish_reason", None)
                        if raw_fr is not None:
                            finish_reason_str = _normalize_finish_reason(raw_fr)

                    usage = getattr(chunk, "usage_metadata", None)
                    usage_prompt = getattr(usage, "prompt_token_count", None) if usage is not None else None
                    if type(usage_prompt) is int and usage_prompt > 0:
                        final_prompt_tokens = usage_prompt

                    delta = getattr(chunk, "text", None)
                    if isinstance(delta, str) and delta != "":
                        emitted_any_delta = True
                        text_parts.append(delta)
                        yield StreamChunk(delta=delta)

                if not saw_candidate and not text_parts:
                    raise EmptyOutputError("Provider returned no candidate responses.")

                result = self._finalize_generation_result(
                    "".join(text_parts), finish_reason_str, final_prompt_tokens
                )
                yield StreamChunk(result=result)
                return

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                mapped = _map_provider_exception(exc)
                last_mapped = mapped
                if not emitted_any_delta and attempt + 1 < max_attempts and _is_transient_retryable(mapped):
                    sleep_s = self._compute_backoff_delay(attempt, overall_deadline - time.monotonic())
                    if sleep_s is not None:
                        if sleep_s > 0:
                            await asyncio.sleep(sleep_s)
                        continue
                raise mapped from exc
            finally:
                if stream is not None:
                    await _close_stream_safely(stream)

        assert last_mapped is not None
        raise last_mapped
