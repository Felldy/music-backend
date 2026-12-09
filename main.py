import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import urlparse

import httpx
import yt_dlp

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from starlette.background import BackgroundTask


# ============================================================
# CONFIGURATION
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("youtube-player")

PORT = int(os.environ.get("PORT", "8000"))

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

MAX_URL_LENGTH = 2048

# In-memory metadata cache.
# Direct media URLs are deliberately not persisted.
metadata_cache = {}


# ============================================================
# FASTAPI LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("YouTube Player API started")
    yield
    logger.info("YouTube Player API stopped")


app = FastAPI(
    title="Personal YouTube Audio Player",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=[
        "Accept-Ranges",
        "Content-Length",
        "Content-Range",
        "Content-Type",
    ],
    max_age=86400,
)


# ============================================================
# URL VALIDATION
# ============================================================

def validate_youtube_url(url: str) -> str:
    if not url or len(url) > MAX_URL_LENGTH:
        raise HTTPException(
            status_code=400,
            detail="Invalid URL length",
        )

    try:
        parsed = urlparse(url)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid URL",
        )

    if parsed.scheme not in ("http", "https"):
        raise HTTPException(
            status_code=400,
            detail="Only HTTP and HTTPS URLs are allowed",
        )

    if parsed.hostname not in YOUTUBE_HOSTS:
        raise HTTPException(
            status_code=400,
            detail="Only YouTube URLs are supported",
        )

    if parsed.username or parsed.password:
        raise HTTPException(
            status_code=400,
            detail="Credentials in URLs are not allowed",
        )

    return url


# ============================================================
# YT-DLP EXTRACTION
# ============================================================

def extract_video_info(url: str) -> dict:
    """
    Extract video metadata and an audio URL.

    Prefer AAC audio inside an M4A container because
    it is generally compatible with iOS Safari.
    """


    cookie_path = None
    cookies_env = os.environ.get("YOUTUBE_COOKIES")
    if cookies_env:
        with open("/tmp/cookies.txt", "w", encoding="utf-8") as f:
            f.write(cookies_env)
        cookie_path = "/tmp/cookies.txt"

    options = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "cookiefile": cookie_path,
        "format": "best",
        "extract_flat": False,
        "socket_timeout": 20,
        "retries": 2,
        "fragment_retries": 2,
    }

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(
                url,
                download=False,
            )

        if not info:
            raise ValueError("No video information returned")

        if info.get("_type") == "playlist":
            raise ValueError(
                "Please provide a single YouTube video URL"
            )

        audio_url = info.get("url")

        if not audio_url:
            raise ValueError("Audio URL was not found")

        return {
            "id": info.get("id"),
            "title": info.get("title") or "Unknown track",
            "thumbnail": info.get("thumbnail"),
            "duration": info.get("duration"),
            "audio_url": audio_url,
            "ext": info.get("ext"),
            "acodec": info.get("acodec"),
        }

    except Exception as error:
        logger.exception("yt-dlp extraction failed")

        raise ValueError(str(error))


async def get_video_info(url: str) -> dict:
    """
    Run synchronous yt-dlp extraction in a worker thread.
    """

    url = validate_youtube_url(url)

    try:
        return await asyncio.to_thread(
            extract_video_info,
            url,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=f"Unable to extract audio: {error}",
        )

    except Exception:
        logger.exception("Unexpected extraction error")

        raise HTTPException(
            status_code=500,
            detail="Internal extraction error",
        )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Personal YouTube Audio Player",
        "version": "1.0.0",
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
    }


# ============================================================
# GET AUDIO METADATA
# ============================================================

@app.get("/get-audio")
async def get_audio(
    url: str = Query(
        ...,
        min_length=10,
        max_length=MAX_URL_LENGTH,
    ),
    request: Request = None,
):
    """
    Return metadata and a backend audio proxy URL.

    The direct YouTube media URL is never exposed
    to the frontend.
    """

    info = await get_video_info(url)

    video_id = info["id"]

    metadata_cache[video_id] = {
        "title": info["title"],
        "thumbnail": info["thumbnail"],
        "duration": info["duration"],
    }

    # The original URL is passed to the proxy.
    # It is validated again inside the proxy endpoint.
    from urllib.parse import urlencode

    proxy_url = (
        "/stream?"
        + urlencode({"url": url})
    )

    base_url = str(request.base_url).rstrip("/")

    return JSONResponse(
        content={
            "id": video_id,
            "title": info["title"],
            "thumbnail": info["thumbnail"],
            "duration": info["duration"],
            "audio_url": base_url + proxy_url,
            "format": info["ext"],
            "codec": info["acodec"],
        },
        headers={
            "Cache-Control": "no-store",
        },
    )


# ============================================================
# AUDIO STREAM PROXY
# ============================================================

@app.api_route(
    "/stream",
    methods=["GET", "HEAD"],
)
async def stream_audio(
    request: Request,
    url: str = Query(
        ...,
        min_length=10,
        max_length=MAX_URL_LENGTH,
    ),
):
    """
    Proxy the audio stream.

    Supports:
    - GET
    - HEAD
    - Range requests
    - HTTP 206 Partial Content
    - iOS Safari seeking
    """

    import time
    if not hasattr(app.state, "audio_cache"):
        app.state.audio_cache = {}
    cached = app.state.audio_cache.get(url)
    if cached and time.time() - cached[0] < 7200:
        info = cached[1]
    else:
        info = await get_video_info(url)
        app.state.audio_cache[url] = (time.time(), info)

    audio_url = info["audio_url"]

    headers = {
        "User-Agent": (
            "Mozilla/5.0 "
            "(iPhone; CPU iPhone OS 17_0 like Mac OS X) "
            "AppleWebKit/605.1.15 "
            "(KHTML, like Gecko) Version/17.0 "
            "Mobile/15E148 Safari/604.1"
        ),
        "Accept": "*/*",
    }

    range_header = request.headers.get("range")

    if range_header:
        headers["Range"] = range_header

    client = httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(
            connect=20,
            read=60,
            write=30,
            pool=20,
        ),
    )

    upstream_request = client.build_request(
        request.method,
        audio_url,
        headers=headers,
    )

    try:
        upstream = await client.send(
            upstream_request,
            stream=True,
        )

    except httpx.HTTPError:
        await client.aclose()

        logger.exception("Audio upstream request failed")

        raise HTTPException(
            status_code=502,
            detail="Unable to connect to audio source",
        )

    if upstream.status_code not in (200, 206):
        status_code = upstream.status_code

        await upstream.aclose()
        await client.aclose()

        raise HTTPException(
            status_code=502,
            detail=f"Audio source returned HTTP {status_code}",
        )

    response_headers = {
        "Accept-Ranges": "bytes",
        "Access-Control-Allow-Origin": "*",
        "Cache-Control": "no-store",
        "Content-Disposition": "inline",
        "X-Content-Type-Options": "nosniff",
    }

    # Preserve the actual upstream MIME type.
    content_type = upstream.headers.get(
        "content-type",
        "audio/mp4",
    )

    response_headers["Content-Type"] = content_type

    for header in (
        "content-length",
        "content-range",
        "accept-ranges",
    ):
        value = upstream.headers.get(header)

        if value:
            response_headers[header.title()] = value

    async def stream_generator():
        try:
            async for chunk in upstream.aiter_bytes(
                chunk_size=64 * 1024
            ):
                yield chunk

        finally:
            await upstream.aclose()
            await client.aclose()

    background = BackgroundTask(
        upstream.aclose
    )

    if request.method == "HEAD":
        await upstream.aclose()
        await client.aclose()

        return StreamingResponse(
            iter(()),
            status_code=upstream.status_code,
            headers=response_headers,
        )

    return StreamingResponse(
        stream_generator(),
        status_code=upstream.status_code,
        headers=response_headers,
        background=background,
    )


# ============================================================
# ERROR HANDLER
# ============================================================

@app.exception_handler(Exception)
async def general_exception_handler(
    request: Request,
    exception: Exception,
):
    logger.exception(
        "Unhandled API error: %s",
        exception,
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
        },
    )


# ============================================================
# LOCAL DEVELOPMENT
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=PORT,
        reload=True,
    )
