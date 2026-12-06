"""Run one optional, billable Gemini Live connection check on Vertex AI."""

import asyncio
import sys

from google.genai import types

from backend.config import Settings
from backend.genai_client import build_genai_client


async def receive_audio(settings: Settings) -> int:
    """Return the size of the first audio frame received from the configured Live model."""
    sync_client = build_genai_client(settings)
    try:
        async with sync_client.aio as client:
            async with client.live.connect(
                model=settings.live_model, config={"response_modalities": ["AUDIO"]}
            ) as session:
                await session.send_client_content(
                    turns=types.Content(
                        role="user", parts=[types.Part(text="Please say hello.")]
                    ),
                    turn_complete=True,
                )
                async for event in session.receive():
                    content = event.server_content
                    if content and content.model_turn:
                        for part in content.model_turn.parts or []:
                            blob = part.inline_data
                            if (
                                blob
                                and (blob.mime_type or "").startswith("audio/")
                                and blob.data
                            ):
                                return len(blob.data)
    finally:
        sync_client.close()
    raise RuntimeError("The turn ended without an audio frame.")


def main() -> int:
    settings = Settings()
    if not settings.gcp_project_id:
        print(
            "Set GCP_PROJECT_ID in .env or your shell to select the credited project.",
            file=sys.stderr,
        )
        return 2
    try:
        size = asyncio.run(asyncio.wait_for(receive_audio(settings), timeout=30))
    except asyncio.TimeoutError:
        print("No Vertex audio frame within 30 seconds.", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Vertex check failed ({type(error).__name__}): {error}", file=sys.stderr)
        return 1
    print(
        f"Received {size} audio bytes from {settings.live_model} in {settings.gcp_location}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
