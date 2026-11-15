"""One place that talks to an LLM provider.

The project treats an LLM as *one expert among several*, not as the system, so
this module is deliberately small: send a prompt, get text back, and fail in a
way the caller can survive. Everything that decides what to ask lives with the
expert that asks it.

Three properties matter more than features here:

**It is optional.** Every caller must work without a key, because the routers,
OCR correction, segmentation and the two local summarisers are the project, and
a missing key must degrade one comparison rather than break the pipeline. So
`available()` is cheap to ask, and `complete()` returns `None` rather than
raising when there is no provider.

**It never silently substitutes.** If the LLM was asked for and could not
answer, the caller is told so it can report which summariser really ran. A
TextRank summary labelled as an LLM's would quietly corrupt the Phase 8
comparison, which is the one number this exists to produce.

**It retries, but not forever.** Groq's free tier allows about 30 requests a
minute, and a lecture is a dozen sections, so a burst can hit the limit. A
rate-limited request is worth retrying after a wait; a bad request is not.
"""

from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)

#: Retried once per attempt after a pause. 429 is the rate limit; 5xx is the
#: provider having a bad moment. Everything else (401 bad key, 400 bad request)
#: is a fault in us or the config and retrying only wastes the quota.
RETRY_AFTER = (1.0, 4.0, 10.0)


class LLMUnavailable(Exception):
    """Raised only by `complete(required=True)`, for callers that mean it."""


def provider_name(config) -> str:
    """The configured provider, or "none"."""
    if config is None:
        return "none"
    return (config.get("llm.provider", "none") or "none").strip().lower()


def api_key_for(provider: str) -> str | None:
    from lecturelens.config import get_api_key

    if provider == "groq":
        return get_api_key("GROQ_API_KEY")
    if provider == "gemini":
        return get_api_key("GEMINI_API_KEY")
    return None


def available(config) -> bool:
    """Is there a provider configured *and* a key for it?

    Both halves matter: `llm.provider: groq` with no key in `.env` is the
    normal state of a fresh clone, and it is not an error.
    """
    provider = provider_name(config)
    if provider in ("", "none"):
        return False
    return bool(api_key_for(provider))


def _groq_complete(prompt: str, system: str, config, key: str) -> str:
    from groq import Groq

    client = Groq(api_key=key, timeout=float(
        config.get("llm.timeout_seconds", 60)))
    response = client.chat.completions.create(
        model=config.get("llm.model", "llama-3.3-70b-versatile"),
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        temperature=float(config.get("llm.temperature", 0.2)),
        max_tokens=int(config.get("llm.max_tokens", 2048)),
    )
    return (response.choices[0].message.content or "").strip()


def _should_retry(exc: Exception) -> bool:
    """Only rate limits and provider-side faults are worth a second try."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status == 429 or 500 <= int(status) < 600
    # No status at all usually means the connection failed before a reply.
    return isinstance(exc, (TimeoutError, ConnectionError))


def complete(prompt: str, system: str = "You are a helpful assistant.",
             config=None, required: bool = False, sleep=time.sleep) -> str | None:
    """Ask the configured provider for a completion.

    Returns the text, or `None` when there is no provider, no key, or the call
    could not be made. `required=True` raises instead, for a caller whose whole
    job is the LLM and for which silence would be a wrong answer rather than a
    degraded one.
    """
    provider = provider_name(config)
    if provider in ("", "none"):
        if required:
            raise LLMUnavailable("llm.provider is not set in config.yaml")
        return None

    key = api_key_for(provider)
    if not key:
        message = (f"llm.provider={provider} but no API key is set; "
                   f"copy .env.example to .env and fill it in")
        if required:
            raise LLMUnavailable(message)
        log.info("%s", message)
        return None

    if provider != "groq":
        message = f"llm.provider={provider} is not implemented; only groq is"
        if required:
            raise LLMUnavailable(message)
        log.warning("%s", message)
        return None

    last: Exception | None = None
    for attempt, pause in enumerate((0.0,) + RETRY_AFTER):
        if pause:
            log.info("llm: retrying in %.0fs (attempt %d)", pause, attempt + 1)
            sleep(pause)
        try:
            # Stripped here rather than only in the provider call: this is the
            # contract boundary, and a reply of pure whitespace is no answer
            # however it arrived.
            text = (_groq_complete(prompt, system, config, key) or "").strip()
            if text:
                return text
            log.warning("llm: provider returned an empty completion")
            return None
        except Exception as exc:                       # noqa: BLE001
            last = exc
            if not _should_retry(exc):
                break

    message = f"llm call failed: {type(last).__name__}: {last}"
    if required:
        raise LLMUnavailable(message) from last
    log.warning("%s", message)
    return None
