"""Speak the server's response with Vertex AI Gemini TTS."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import contextlib
import logging
import re
import time
from typing import Optional

from google import genai
from google.genai import types

from backend.config import Settings
from backend.genai_client import build_genai_client

logger = logging.getLogger(__name__)


def _tts_language_code(settings: Settings, language: str) -> str:
    return settings.tts_language_hi if language == "hinglish" else settings.tts_language_en


def _prepare_spoken_text(message: str) -> str:
    """Convert raw 24-hour clock times and long hex IDs into natural spoken phrasing."""
    def _replace_24h(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        mins = match.group(2)
        mer = "AM" if hour == 0 or hour == 24 else ("PM" if hour >= 12 else "AM")
        h12 = 12 if hour % 12 == 0 else hour % 12
        min_part = "" if mins == "00" else f":{mins}"
        return f"{h12}{min_part} {mer}"

    spoken = re.sub(r"\b(1[3-9]|2[0-3]):([0-5]\d)\b", _replace_24h, message)
    spoken = re.sub(
        r"\b(1[0-2]|[1-9]):00\s*(AM|PM)\b",
        r"\1 \2",
        spoken,
        flags=re.IGNORECASE,
    )
    # Speak counts cleanly ("6 Veg Executive Thali", never "6 ex") and pause cleanly on dots.
    spoken = re.sub(r"\b(\d+)\s*[×]\s*", r"\1 ", spoken)
    spoken = re.sub(r"\s*·\s*", ", ", spoken)
    # Avoid reading long confirmation receipt IDs aloud in voice output.
    spoken = re.sub(r"\s*\((?:CAB|FOD|ONDC)-[0-9a-f]{6,}\)", "", spoken, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", spoken).strip()


def _build_speech_contents(message: str, language: str) -> list[types.Part]:
    spoken = _prepare_spoken_text(message)
    style = (
        "Native speaker from India speaking warm, natural Hinglish with an authentic Indian accent. Read times like 6 PM cleanly, keep pacing brisk, and pronounce rupee amounts clearly."
        if language == "hinglish"
        else "Native speaker from India speaking crisp, warm Indian English with an authentic Indian accent. Read times like 6 PM cleanly, keep pacing natural, and pronounce rupee amounts clearly."
    )
    return [
        types.Part(
            text=spoken,
            speech_metadata=types.SpeechMetadata(style=style),
        )
    ]


def _extract_wav_audio(result: object) -> bytes:
    for candidate in getattr(result, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", None) or []:
            inline_data = getattr(part, "inline_data", None)
            data = getattr(inline_data, "data", None) or b""
            if inline_data and data.startswith(b"RIFF"):
                return data
    raise ValueError("Vertex did not return WAV audio.")


async def _generate_tts_wav(
    async_client: genai.client.AsyncClient,
    settings: Settings,
    message: str,
    *,
    language: str,
) -> bytes:
    result = await async_client.models.generate_content(
        model=settings.tts_model,
        contents=_build_speech_contents(message, language),
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                language_code=_tts_language_code(settings, language),
                voice_config=types.VoiceConfig(voice=settings.tts_voice_name),
            ),
        ),
    )
    return _extract_wav_audio(result)


class SpeechService:
    """Reuse a persistent Vertex TTS client with in-flight deduplication and bounded LRU caching."""

    def __init__(self, settings: Settings, *, cache_size: int = 64) -> None:
        self.settings = settings
        self._cache_size = max(1, cache_size)
        self._cache: OrderedDict[tuple[str, str, str, str, str], bytes] = OrderedDict()
        self._inflight: dict[tuple[str, str, str, str, str], asyncio.Task[bytes]] = {}
        self._prefetch_tasks: set[asyncio.Task[None]] = set()
        self._client: Optional[genai.Client] = None
        self._client_lock = asyncio.Lock()
        self._closed = False

    def _cache_key(self, message: str, language: str) -> tuple[str, str, str, str, str]:
        return (
            self.settings.tts_model,
            self.settings.tts_location,
            self.settings.tts_voice_name,
            _tts_language_code(self.settings, language),
            message.strip(),
        )

    async def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        async with self._client_lock:
            if self._client is None:
                self._client = await asyncio.to_thread(
                    build_genai_client,
                    self.settings,
                    location=self.settings.tts_location,
                    api_version="v1",
                )
        return self._client

    def _store_cache(self, key: tuple[str, str, str, str, str], audio: bytes) -> None:
        self._cache[key] = audio
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    async def synthesize(self, message: str, *, language: str = "en") -> bytes:
        clean = (message or "").strip()
        if not clean:
            raise ValueError("Speech message must not be empty.")
        key = self._cache_key(clean, language)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        task = self._inflight.get(key)
        started = time.perf_counter()
        cache_hit = False
        if task is None:
            async def _produce() -> bytes:
                client = await self._get_client()
                return await _generate_tts_wav(
                    client.aio, self.settings, clean, language=language
                )

            task = asyncio.create_task(_produce())
            self._inflight[key] = task

            def _on_done(done_task: asyncio.Task[bytes]) -> None:
                if self._inflight.get(key) is done_task:
                    self._inflight.pop(key, None)
                if not done_task.cancelled():
                    exc = done_task.exception()
                    if exc is None:
                        self._store_cache(key, done_task.result())

            task.add_done_callback(_on_done)
        else:
            cache_hit = True

        audio = await asyncio.shield(task)
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        if cache_hit:
            logger.debug("Reused in-flight TTS for %s after %dms", language, elapsed_ms)
        else:
            logger.info("Vertex TTS %dB in %dms (lang=%s)", len(audio), elapsed_ms, language)
        return audio

    def prefetch(self, message: str, *, language: str = "en") -> None:
        """Warm TTS audio in the background so playback starts immediately."""
        clean = (message or "").strip()
        if (
            self._closed
            or not clean
            or self.settings.cloud_ready_reason is not None
        ):
            return
        key = self._cache_key(clean, language)
        if key in self._cache or key in self._inflight:
            return

        async def _warm() -> None:
            try:
                await self.synthesize(clean, language=language)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.debug("Background TTS prefetch skipped (%s)", type(exc).__name__)

        task = asyncio.create_task(_warm())
        self._prefetch_tasks.add(task)
        task.add_done_callback(self._prefetch_tasks.discard)

    async def close(self) -> None:
        self._closed = True
        for task in list(self._prefetch_tasks):
            task.cancel()
        for task in list(self._inflight.values()):
            task.cancel()
        for task in list(self._prefetch_tasks) + list(self._inflight.values()):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._prefetch_tasks.clear()
        self._inflight.clear()
        if self._client is not None:
            client = self._client
            self._client = None
            with contextlib.suppress(Exception):
                await client.aio.aclose()
            with contextlib.suppress(Exception):
                client.close()


async def synthesize_reply(settings: Settings, message: str, *, language: str = "en") -> bytes:
    """One-shot TTS helper using Indian English/Hinglish voice configuration."""
    client = build_genai_client(settings, location=settings.tts_location, api_version="v1")
    try:
        async with client.aio as async_client:
            return await _generate_tts_wav(async_client, settings, message, language=language)
    finally:
        client.close()
