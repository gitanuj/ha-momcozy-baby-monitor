"""A loopback server that hands a camera to ffmpeg-based consumers as MPEG-TS."""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from typing import TYPE_CHECKING

from aiohttp import web

from .const import LOGGER
from .mpegts_muxer import MomcozyBabyMonitorMpegTsMuxer

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from homeassistant.core import HomeAssistant
    from tuya_ipc_p2p_sdk import CameraStream

# The camera sends a couple of frames a second and a JPEG sequence carries no
# timestamps, so an encoder times the frames off its own assumed rate and
# stream time advances several times faster than the clock. Feeding the latest
# frame at a fixed cadence — repeating it whenever the camera goes quiet —
# gives the encoder presentation times that match the times frames really have.
OUTPUT_FRAME_RATE = 10
_FRAME_INTERVAL_SECONDS = 1 / OUTPUT_FRAME_RATE

# Keyframes every two seconds, so a consumer that joins mid-stream starts
# decoding quickly and Home Assistant can cut HLS segments.
_KEYFRAME_INTERVAL_SECONDS = 2

# How long a consumer waits for the first frame of a cold session before the
# server gives up on it.
_WARMUP_SECONDS = 45

# MPEG-TS adds four header bytes to every 184 of payload — a little over two
# percent, rounded up here — and the margin covers the tables ahead of the key
# frame and the start of the frame after it, which is what tells ffmpeg the key
# frame is complete.
_PROBE_OVERHEAD_DIVISOR = 32
_PROBE_MARGIN_BYTES = 16384

_H265 = "h265"

_READ_CHUNK_BYTES = 65536
_SHUTDOWN_GRACE_SECONDS = 2


def encoder_arguments() -> list[str]:
    """
    Return the ffmpeg arguments that turn the JPEG sequence into MPEG-TS H.264.

    A camera that sends JPEG images has nothing else to offer, and every
    consumer that matters — Home Assistant's own HLS pipeline, the HomeKit
    bridges — needs H.264:
    handing them MJPEG produces a playlist no browser decodes and an accessory
    with nothing to show. Quality per bit is traded for speed because this
    runs alongside everything else on the host.
    """
    return [
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "error",
        "-f",
        "mjpeg",
        "-framerate",
        str(OUTPUT_FRAME_RATE),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        # The camera writes a JFIF density of 640x480 in "aspect ratio" units,
        # which decodes as a pixel aspect ratio of 4:3 — so a 640x480 frame
        # claims to be displayed at 16:9 and every player stretches it. The
        # pixels are square; the header is wrong. Declaring that here is what
        # keeps the picture 4:3, and snapshots never showed the fault because
        # an <img> ignores the field entirely.
        "-vf",
        "setsar=1",
        "-bf",
        "0",
        "-g",
        str(OUTPUT_FRAME_RATE * _KEYFRAME_INTERVAL_SECONDS),
        "-f",
        "mpegts",
        "pipe:1",
    ]


def transcoder_arguments(keyframe_bytes: int) -> list[str]:
    """
    Return the ffmpeg arguments that turn MPEG-TS H.265 into MPEG-TS H.264.

    Browsers are what decide this: outside Safari few of them play H.265,
    over WebRTC or over HLS, and Home Assistant shows a camera whose codec
    the browser cannot decode as a spinner with no explanation. H.264 plays
    in all of them. The input is the pass-through stream, so the encoder is
    given the camera's own timestamps rather than left to guess a frame rate.

    ffmpeg reads a fixed amount of an MPEG-TS input before it produces
    anything, however early it has found what it needs, and at a camera's
    bitrate its default amount is many seconds of video. The stream opens with
    a key frame, which holds everything there is to find, so the amount is cut
    to the size of that frame plus a margin for the packets wrapped around it.
    """
    probe_bytes = (
        keyframe_bytes + keyframe_bytes // _PROBE_OVERHEAD_DIVISOR + _PROBE_MARGIN_BYTES
    )
    return [
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "error",
        "-fflags",
        "+nobuffer",
        "-probesize",
        str(probe_bytes),
        "-analyzeduration",
        "0",
        "-f",
        "mpegts",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "0",
        "-force_key_frames",
        f"expr:gte(t,n_forced*{_KEYFRAME_INTERVAL_SECONDS})",
        "-f",
        "mpegts",
        "pipe:1",
    ]


class MomcozyBabyMonitorStreamServer:
    """
    Serves each camera as MPEG-TS on the loopback interface.

    Home Assistant's own consumers reach a camera through the entity, but
    anything built on ffmpeg — the ``stream`` integration, the HomeKit
    bridges — is a separate process that can only be handed a URL. This is
    that URL.

    A camera that sends JPEG images is transcoded to H.264, because those
    consumers do not accept MJPEG. One encoder runs per connected consumer
    rather than one shared by all: at that camera's resolution and frame rate
    an encoder costs very little, and a consumer that joins late gets its own
    clean start instead of the middle of somebody else's stream.

    A camera that sends H.264 is passed through untouched: its frames are only
    wrapped in MPEG-TS, which costs nothing. A camera that sends H.265 is
    transcoded to H.264 while somebody is watching, because most browsers do
    not play H.265; an installation whose viewers all do can turn that off and
    have the stream passed through as well.

    It listens on the loopback interface only, and each camera sits behind a
    path token minted per config entry, so the stream is not readable by
    anything that cannot already read this integration's memory.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        streams: dict[str, CameraStream],
        ffmpeg_binary: str,
        *,
        transcode_h265: bool = True,
    ) -> None:
        """Describe the streams to serve; no port is bound until one is asked for."""
        self._hass = hass
        self._streams = streams
        self._ffmpeg_binary = ffmpeg_binary
        self._transcode_h265 = transcode_h265
        self._token = secrets.token_urlsafe(16)
        self._consumer_listeners: dict[str, Callable[[], None]] = {}
        self._runner: web.AppRunner | None = None
        self._port: int | None = None
        self._lock = asyncio.Lock()

    def add_consumer_listener(
        self, device_id: str, listener: Callable[[], None]
    ) -> Callable[[], None]:
        """
        Call ``listener`` whenever a consumer of one camera connects or leaves.

        A consumer brings a stopped session up, and whoever releases idle
        sessions has to hear about it. Returns what removes the listener.
        """
        self._consumer_listeners[device_id] = listener

        def remove() -> None:
            if self._consumer_listeners.get(device_id) is listener:
                del self._consumer_listeners[device_id]

        return remove

    def _notify_consumer(self, device_id: str) -> None:
        """Tell the camera's listener that a consumer came or went."""
        listener = self._consumer_listeners.get(device_id)
        if listener is not None:
            listener()

    async def async_url(self, device_id: str) -> str | None:
        """
        Return the URL one camera is served on, binding the port on first use.

        Nothing listens until an ffmpeg consumer actually asks for a source,
        so an installation whose cameras are only ever viewed through Home
        Assistant never opens a port at all.
        """
        if device_id not in self._streams:
            return None
        async with self._lock:
            if self._runner is None:
                await self._async_start()
        if self._port is None:
            return None
        return f"http://127.0.0.1:{self._port}/{self._token}/{device_id}"

    async def _async_start(self) -> None:
        """Bind an ephemeral loopback port and start serving."""
        application = web.Application()
        application.router.add_get("/{token}/{device_id}", self._async_serve)
        runner = web.AppRunner(application)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self._runner = runner
        self._port = _bound_port(site)
        LOGGER.debug("Serving ffmpeg consumers on 127.0.0.1:%s", self._port)

    async def async_stop(self) -> None:
        """Stop serving and release the port, if one was ever bound."""
        async with self._lock:
            runner = self._runner
            self._runner = None
            self._port = None
        if runner is not None:
            await runner.cleanup()

    async def _async_serve(self, request: web.Request) -> web.StreamResponse:
        """Encode one camera for as long as the consumer keeps reading."""
        if request.match_info["token"] != self._token:
            raise web.HTTPNotFound
        device_id = request.match_info["device_id"]
        stream = self._streams.get(device_id)
        if stream is None:
            raise web.HTTPNotFound

        self._notify_consumer(device_id)
        try:
            return await self._async_serve_stream(request, stream)
        finally:
            self._notify_consumer(device_id)

    async def _async_serve_stream(
        self, request: web.Request, stream: CameraStream
    ) -> web.StreamResponse:
        """Bring the session up if need be and serve what the camera sends."""
        if not stream.running:
            await stream.async_start()
        if await stream.async_wait_for_frame(_WARMUP_SECONDS) is None:
            keyframe = stream.last_keyframe
            if keyframe is None:
                raise web.HTTPServiceUnavailable
            if keyframe.codec == _H265 and self._transcode_h265:
                return await self._async_serve_encoded(
                    request,
                    transcoder_arguments(len(keyframe.data)),
                    _async_feed_video(stream),
                )
            return await _async_serve_video(request, stream)
        return await self._async_serve_encoded(
            request, encoder_arguments(), _async_feed_images(stream)
        )

    async def _async_serve_encoded(
        self,
        request: web.Request,
        arguments: list[str],
        source: AsyncIterator[bytes],
    ) -> web.StreamResponse:
        """Run one encoder over a source for as long as the consumer reads."""
        process = await asyncio.create_subprocess_exec(
            self._ffmpeg_binary,
            *arguments,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        response = web.StreamResponse(
            headers={"Content-Type": "video/mp2t", "Cache-Control": "no-cache"}
        )
        await response.prepare(request)

        feeder = asyncio.create_task(_async_feed_encoder(process, source))
        try:
            await _async_forward_encoder(process, response)
        finally:
            feeder.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await feeder
            await _async_terminate(process)
        return response


async def _async_serve_video(
    request: web.Request, stream: CameraStream
) -> web.StreamResponse:
    """
    Pass one camera's video stream through for as long as the consumer reads.

    The response ends with the session: the next one is a new stream, and a
    consumer that reconnects gets it from its first key frame.
    """
    response = web.StreamResponse(
        headers={"Content-Type": "video/mp2t", "Cache-Control": "no-cache"}
    )
    await response.prepare(request)
    with contextlib.suppress(
        TimeoutError, ConnectionResetError, ConnectionError, BrokenPipeError
    ):
        async for packets in _async_feed_video(stream):
            await response.write(packets)
    return response


async def _async_feed_video(stream: CameraStream) -> AsyncIterator[bytes]:
    """Yield one camera's video stream as MPEG-TS, until its session ends."""
    muxer: MomcozyBabyMonitorMpegTsMuxer | None = None
    async for frame in stream.async_video_frames():
        if muxer is None:
            muxer = MomcozyBabyMonitorMpegTsMuxer(frame.codec)
        yield muxer.mux(frame)


async def _async_feed_images(stream: CameraStream) -> AsyncIterator[bytes]:
    """Yield the latest JPEG at a steady cadence, for as long as it is read."""
    while True:
        frame = stream.last_frame
        if frame is not None:
            yield frame
        await asyncio.sleep(_FRAME_INTERVAL_SECONDS)


async def _async_feed_encoder(
    process: asyncio.subprocess.Process, source: AsyncIterator[bytes]
) -> None:
    """Write a source to the encoder, and close its input when the source ends."""
    stdin = process.stdin
    if stdin is None:
        return
    with contextlib.suppress(
        BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError
    ):
        async for chunk in source:
            stdin.write(chunk)
            await stdin.drain()
        stdin.close()


async def _async_forward_encoder(
    process: asyncio.subprocess.Process, response: web.StreamResponse
) -> None:
    """Copy the encoder's output to the consumer until either side goes away."""
    stdout = process.stdout
    if stdout is None:
        return
    with contextlib.suppress(
        TimeoutError, ConnectionResetError, ConnectionError, BrokenPipeError
    ):
        while chunk := await stdout.read(_READ_CHUNK_BYTES):
            await response.write(chunk)


async def _async_terminate(process: asyncio.subprocess.Process) -> None:
    """Stop one encoder, killing it if it does not go quietly."""
    if process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        process.terminate()
    try:
        async with asyncio.timeout(_SHUTDOWN_GRACE_SECONDS):
            await process.wait()
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()


def _bound_port(site: web.TCPSite) -> int | None:
    """Read back the ephemeral port aiohttp actually bound."""
    name = site.name
    _, _, port = name.rpartition(":")
    return int(port) if port.isdigit() else None
