"""Run both YOLO pipelines directly from Cloudflare SFU WebRTC tracks."""
import asyncio
import hashlib
import logging
import math
import os
import queue
import threading
import sys
from pathlib import Path

import numpy as np
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
import requests

from pipeline_runner import MLPipeline, load_config_from_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtls_datagrams import DTLS_MAX_DATAGRAM_LENGTH, pack_dtls_records
from trace_diagnostics import DiagnosticTrace

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("direct-frame-runner")
if os.getenv("SFU_PROTOCOL_DEBUG", "0").strip().lower() in {"1", "true", "yes", "on"}:
    logging.getLogger("aiortc.rtcdtlstransport").setLevel(logging.DEBUG)
    logging.getLogger("aiortc.rtcpeerconnection").setLevel(logging.INFO)
    logging.getLogger("aioice").setLevel(logging.INFO)
    logger.info("SFU DTLS transport debug enabled; SDP and ICE/TURN protocol dumps remain disabled")


def enable_relay_only_for_diagnostics():
    """Restrict aioice gathering to TURN candidates for one diagnostic run."""
    from aioice import ice
    from aiortc import rtcicetransport

    original_connection = rtcicetransport.Connection

    def relay_connection(*args, **kwargs):
        kwargs["transport_policy"] = ice.TransportPolicy.RELAY
        return original_connection(*args, **kwargs)

    rtcicetransport.Connection = relay_connection
    logger.warning("SFU diagnostic relay-only ICE enabled; host and STUN candidates disabled")


if os.getenv("SFU_RELAY_ONLY_DIAGNOSTIC", "0").strip().lower() in {"1", "true", "yes", "on"}:
    enable_relay_only_for_diagnostics()


def enable_dtls_datagram_tracing():
    """Log DTLS datagram direction and size, without recording packet contents."""
    from aiortc import rtcdtlstransport

    original_write_ssl = rtcdtlstransport.RTCDtlsTransport._write_ssl
    original_recv_next = rtcdtlstransport.RTCDtlsTransport._recv_next

    async def traced_write_ssl(transport):
        ice_transport = transport.transport
        original_send = ice_transport._send

        async def traced_send(data):
            logger.info(
                "SFU DTLS datagram sent: role=%s state=%s bytes=%d",
                getattr(transport, "_role", None), transport.state, len(data),
            )
            return await original_send(data)

        ice_transport._send = traced_send
        try:
            await original_write_ssl(transport)
        finally:
            ice_transport._send = original_send

    async def traced_recv_next(transport):
        ice_transport = transport.transport
        original_recv = ice_transport._recv

        async def traced_recv():
            data = await original_recv()
            logger.info(
                "SFU DTLS datagram received: role=%s state=%s bytes=%d",
                getattr(transport, "_role", None), transport.state, len(data),
            )
            return data

        ice_transport._recv = traced_recv
        try:
            await original_recv_next(transport)
        finally:
            ice_transport._recv = original_recv

    rtcdtlstransport.RTCDtlsTransport._write_ssl = traced_write_ssl
    rtcdtlstransport.RTCDtlsTransport._recv_next = traced_recv_next
    logger.warning("SFU DTLS datagram tracing enabled; contents and ICE credentials are not logged")


def enable_dtls_datagram_packing():
    """Keep OpenSSL DTLS records intact and below the path-safe datagram size."""
    from aiortc import rtcdtlstransport
    from OpenSSL import SSL

    original_start = rtcdtlstransport.RTCDtlsTransport.start

    async def start_with_safe_mtu(transport, remote_parameters):
        original_set_state = transport._set_state

        def set_state(state):
            if state == rtcdtlstransport.State.CONNECTING:
                if transport._ssl is None:
                    raise RuntimeError("DTLS SSL connection is missing before handshake")
                transport._ssl.set_options(SSL.OP_NO_QUERY_MTU)
                transport._ssl.set_ciphertext_mtu(DTLS_MAX_DATAGRAM_LENGTH)
            original_set_state(state)

        transport._set_state = set_state
        try:
            await original_start(transport, remote_parameters)
        finally:
            transport._set_state = original_set_state

    async def write_ssl(transport):
        data = b""
        try:
            while True:
                data += transport._ssl.bio_read(1500)
        except SSL.Error:
            pass

        for datagram in pack_dtls_records(data):
            await transport.transport._send(datagram)
            transport._RTCDtlsTransport__tx_bytes += len(datagram)
            transport._RTCDtlsTransport__tx_packets += 1

    rtcdtlstransport.RTCDtlsTransport.start = start_with_safe_mtu
    rtcdtlstransport.RTCDtlsTransport._write_ssl = write_ssl
    logger.info(
        "SFU DTLS record packing enabled; maximum datagram size=%d bytes",
        DTLS_MAX_DATAGRAM_LENGTH,
    )


enable_dtls_datagram_packing()


if os.getenv("SFU_DTLS_DATAGRAM_TRACE", "0").strip().lower() in {"1", "true", "yes", "on"}:
    enable_dtls_datagram_tracing()


class FrameSource:
    """OpenCV-compatible, bounded latest-frame source for one camera track."""
    def __init__(self, width=1280, height=720):
        self.frames = queue.Queue(maxsize=1)
        self.width, self.height = width, height
        self.closed = False

    def push(self, frame):
        if self.closed:
            return
        try:
            self.frames.put_nowait(frame)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            self.frames.put_nowait(frame)

    def read(self):
        while not self.closed:
            try:
                return True, self.frames.get(timeout=1)
            except queue.Empty:
                continue
        return False, None

    def isOpened(self):
        return not self.closed

    def get(self, prop):
        import cv2
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        if prop == cv2.CAP_PROP_FPS:
            return 25
        return 0

    def release(self):
        self.closed = True


def signaling(method, path, timeout=40, **kwargs):
    response = requests.request(
        method, f"{os.environ['PI_API_URL'].rstrip('/')}{path}",
        headers={"CF-Access-Client-Id": os.environ["CF_ACCESS_CLIENT_ID"],
                 "CF-Access-Client-Secret": os.environ["CF_ACCESS_CLIENT_SECRET"]},
        timeout=timeout, **kwargs)
    if not response.ok:
        error = requests.HTTPError(f"{response.status_code} {response.reason}: {response.text[:500]}")
        error.response = response
        raise error
    return response.json() if response.content else {}


def refresh_session_context(pipelines):
    session_context = None
    try:
        context = signaling("GET", "/api/session/context", timeout=5)
        location = context.get("location") if context.get("active") else None
        if (
            isinstance(context.get("user_id"), str)
            and context["user_id"].strip()
            and isinstance(context.get("device_id"), str)
            and context["device_id"].strip()
            and isinstance(location, dict)
            and isinstance(location.get("latitude"), (int, float))
            and not isinstance(location.get("latitude"), bool)
            and math.isfinite(location["latitude"])
            and -90 <= location["latitude"] <= 90
            and isinstance(location.get("longitude"), (int, float))
            and not isinstance(location.get("longitude"), bool)
            and math.isfinite(location["longitude"])
            and -180 <= location["longitude"] <= 180
        ):
            session_context = {
                "active": True,
                "user_id": context["user_id"],
                "device_id": context["device_id"],
                "location": {
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                },
            }
    except requests.RequestException as error:
        logger.warning("Could not refresh Pi session context: %s", error)

    for pipeline in pipelines:
        pipeline.config.session_context = session_context


async def create_subscription_with_retry(publisher_id, attempts=20, delay=2, tracks=("cam0", "cam1")):
    for attempt in range(1, attempts + 1):
        try:
            return signaling("POST", "/api/sfu/subscribe", json={
                "publisher_session_id": publisher_id,
                "tracks": list(tracks),
            })
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            body = exc.response.text if exc.response is not None else str(exc)
            if status != 502 or attempt == attempts:
                raise
            logger.warning("SFU subscription not ready (attempt %d/%d, HTTP %s): %s",
                           attempt, attempts, status, body[:300])
            await asyncio.sleep(delay)

async def wait_for_ice(pc, timeout=20, trace=None):
    if trace:
        trace.emit("ice", "gathering_started", {"state": pc.iceGatheringState})
    if pc.iceGatheringState == "complete":
        if trace:
            trace.emit("ice", "gathering_completed", {"state": pc.iceGatheringState})
            trace.emit("ice", "candidates", _candidate_inventory(pc))
        return
    event = asyncio.Event()

    @pc.on("icegatheringstatechange")
    async def on_ice():
        if pc.iceGatheringState == "complete":
            event.set()

    await asyncio.wait_for(event.wait(), timeout)
    if trace:
        trace.emit("ice", "gathering_completed", {"state": pc.iceGatheringState})
        trace.emit("ice", "candidates", _candidate_inventory(pc))


def _candidate_inventory(pc):
    candidates = []
    seen = set()
    for transceiver in pc.getTransceivers():
        ice = transceiver.receiver.transport.transport
        gatherer = ice.iceGatherer
        for candidate in gatherer.getLocalCandidates():
            key = (candidate.ip, candidate.port, candidate.type, candidate.protocol)
            if key in seen:
                continue
            seen.add(key)
            candidates.append({"type": candidate.type, "protocol": candidate.protocol,
                               "address": candidate.ip, "port": candidate.port,
                               "related_address": candidate.relatedAddress,
                               "related_port": candidate.relatedPort})
    return {"count": len(candidates), "items": candidates}


def log_peer_connection(pc, label, trace=None):
    @pc.on("icegatheringstatechange")
    async def on_ice_gathering_state():
        logger.info("SFU %s ICE gathering state: %s", label, pc.iceGatheringState)
        if trace:
            trace.emit("ice", "gathering_state", {"state": pc.iceGatheringState})

    @pc.on("iceconnectionstatechange")
    async def on_ice_connection_state():
        logger.info("SFU %s ICE connection state: %s", label, pc.iceConnectionState)
        if trace:
            trace.emit("ice", "connection_state", {"state": pc.iceConnectionState})
            _trace_selected_pairs(pc, trace)

    @pc.on("connectionstatechange")
    async def on_connection_state():
        logger.info("SFU %s peer connection state: %s", label, pc.connectionState)
        if trace:
            trace.emit("peer", "connection_state", {"state": pc.connectionState})


def _trace_selected_pairs(pc, trace):
    pairs = []
    seen = set()
    for transceiver in pc.getTransceivers():
        ice = transceiver.receiver.transport.transport
        connection = getattr(ice, "_connection", None)
        nominated = getattr(connection, "_nominated", {})
        for component, pair in nominated.items():
            key = (pair.local_addr, pair.remote_addr)
            if key in seen:
                continue
            seen.add(key)
            pairs.append({"component": component, "local": pair.local_addr,
                          "local_type": pair.local_candidate.type,
                          "remote": pair.remote_addr,
                          "remote_type": pair.remote_candidate.type,
                          "protocol": getattr(pair.protocol, "transport", None).__class__.__name__
                          if getattr(pair.protocol, "transport", None) else "unknown"})
    trace.emit("ice", "selected_pairs", {"available": bool(pairs), "items": pairs})

def log_redacted_sdp_transport(label, sdp):
    """Log SDP transport roles and fingerprint hashes without ICE secrets."""
    sections = []
    current = {"mid": "session", "setup": [], "fingerprints": [], "ice_ufrag": False, "ice_pwd": False}
    for line in sdp.splitlines():
        if line.startswith("m="):
            sections.append(current)
            current = {"mid": "unknown", "setup": [], "fingerprints": [], "ice_ufrag": False, "ice_pwd": False}
        elif line.startswith("a=mid:"):
            current["mid"] = line[6:]
        elif line.startswith("a=setup:"):
            current["setup"].append(line[8:])
        elif line.startswith("a=fingerprint:"):
            fingerprint = line[len("a=fingerprint:"):]
            current["fingerprints"].append(hashlib.sha256(fingerprint.encode("ascii")).hexdigest()[:12])
        elif line.startswith("a=ice-ufrag:"):
            current["ice_ufrag"] = True
        elif line.startswith("a=ice-pwd:"):
            current["ice_pwd"] = True
    sections.append(current)
    session = sections[0] if sections and sections[0]["mid"] == "session" else None
    media_sections = [section for section in sections if section["mid"] != "session"]
    logger.info("SFU subscriber %s SDP transport summary: ice_lite=%s", label,
                any(line == "a=ice-lite" for line in sdp.splitlines()))
    for section in media_sections:
        setups = section["setup"] or (session["setup"] if session else [])
        fingerprints = section["fingerprints"] or (session["fingerprints"] if session else [])
        logger.info(
            "SFU subscriber %s SDP MID %s: setup=%s fingerprints_sha256=%s ice_ufrag_present=%s ice_pwd_present=%s",
            label, section["mid"], setups, fingerprints,
            section["ice_ufrag"] or bool(session and session["ice_ufrag"]),
            section["ice_pwd"] or bool(session and session["ice_pwd"]),
        )

def log_dtls_roles(pc):
    roles = []
    for transceiver in pc.getTransceivers():
        transport = transceiver.receiver.transport
        roles.append({
            "mid": transceiver.mid,
            "dtls_role": getattr(transport, "_role", None),
            "dtls_state": getattr(transport, "state", None),
        })
    logger.info("SFU subscriber negotiated DTLS roles: %s", roles)

def log_selected_ice_pairs(pc):
    pairs = []
    seen = set()
    for transceiver in pc.getTransceivers():
        dtls_transport = transceiver.receiver.transport
        ice_transport = getattr(dtls_transport, "transport", None)
        connection = getattr(ice_transport, "_connection", None)
        for pair in getattr(connection, "_check_list", ()):
            if not getattr(pair, "nominated", False):
                continue
            key = (pair.local_addr, pair.remote_addr)
            if key in seen:
                continue
            seen.add(key)
            local = pair.local_candidate
            remote = pair.remote_candidate
            pairs.append({
                "mid": transceiver.mid,
                "local": pair.local_addr,
                "local_type": getattr(local, "type", None),
                "remote": pair.remote_addr,
                "remote_type": getattr(remote, "type", None),
                "protocol": getattr(pair.protocol, "__class__", type(pair.protocol)).__name__,
            })
    logger.info("SFU subscriber nominated ICE candidate pairs: %s", pairs or "not available")

async def wait_for_connection(pc, timeout=15):
    logger.info("SFU subscriber waiting for connection (ICE=%s, peer=%s)", pc.iceConnectionState, pc.connectionState)
    if pc.connectionState in ("connected", "failed", "closed"):
        if pc.connectionState != "connected":
            raise RuntimeError(
                f"SFU subscriber ended in state {pc.connectionState} (ICE={pc.iceConnectionState})"
            )
        return
    event = asyncio.Event()

    @pc.on("connectionstatechange")
    async def on_state():
        if pc.connectionState in ("connected", "failed", "closed"):
            event.set()

    # State may change between the initial check and listener registration.
    # Recheck after attaching the listener so a terminal transition cannot be missed.
    if pc.connectionState in ("connected", "failed", "closed"):
        event.set()

    try:
        await asyncio.wait_for(event.wait(), timeout)
    except asyncio.TimeoutError:
        transports = [
            f"mid={transceiver.mid}:dtls={transceiver.receiver.transport.state}"
            for transceiver in pc.getTransceivers()
            if transceiver.receiver.transport is not None
        ]
        try:
            stats = await pc.getStats()
            inbound = [
                {
                    "mid": report.mid,
                    "kind": report.kind,
                    "packetsReceived": report.packetsReceived,
                    "bytesReceived": report.bytesReceived,
                }
                for report in stats.values()
                if report.type == "inbound-rtp"
            ]
        except Exception:
            inbound = ["stats unavailable"]
        logger.error(
            "SFU subscriber connection timed out (ICE=%s, peer=%s, DTLS=%s, roles=%s, inboundRtp=%s)",
            pc.iceConnectionState,
            pc.connectionState,
            transports,
            [
                {
                    "mid": transceiver.mid,
                    "role": getattr(transceiver.receiver.transport, "_role", None),
                    "state": transceiver.receiver.transport.state,
                }
                for transceiver in pc.getTransceivers()
                if transceiver.receiver.transport is not None
            ],
            inbound,
        )
        log_selected_ice_pairs(pc)
        raise
    if pc.connectionState != "connected":
        raise RuntimeError(f"SFU subscriber ended in state {pc.connectionState} (ICE={pc.iceConnectionState})")


async def run():
    trace_path = os.getenv("SFU_DIAGNOSTIC_JSONL", "").strip()
    trace = DiagnosticTrace(trace_path) if trace_path else None
    outcome = "failed"
    failure_type = None
    requested_tracks = tuple(
        name.strip()
        for name in os.getenv("SFU_SUBSCRIBE_TRACKS", "cam0,cam1").split(",")
        if name.strip()
    )
    if not requested_tracks or any(name not in {"cam0", "cam1"} for name in requested_tracks):
        raise ValueError("SFU_SUBSCRIBE_TRACKS must contain cam0 and/or cam1")
    sources = {name: FrameSource() for name in requested_tracks}
    pipelines = []
    threads = []
    pc = None
    publisher_id = subscriber_id = None
    try:
        if trace:
            trace.emit("session", "runner_started", {"tracks": list(requested_tracks)})
        base = load_config_from_env()
        for index, name in enumerate(requested_tracks):
            config = type(base)(**{**base.__dict__, "pipeline_id": f"primary-stream-{index + 1}",
                "pipeline_type": "primary", "stream_url": f"webrtc://{name}",
                "output_stream_url": os.getenv(f"STREAM_{index + 1}_OUTPUT_URL")})
            pipeline = MLPipeline(config, frame_source=sources[name])
            pipelines.append(pipeline)
            threads.append(threading.Thread(
                target=pipeline.run,
                name=f"ml-{name}",
                daemon=True,
            ))
        refresh_session_context(pipelines)
        for thread in threads:
            thread.start()

        publication = signaling("POST", "/api/sfu/publish")
        publisher_id = publication["session_id"]
        subscription = await create_subscription_with_retry(publisher_id, tracks=requested_tracks)
        subscriber_id = subscription["subscriber_session_id"]
        track_names = {str(track["mid"]): track["trackName"] for track in subscription.get("tracks", [])
                       if track.get("mid") is not None and track.get("trackName") in sources}
        ice_servers = [RTCIceServer(urls=["stun:stun.cloudflare.com:3478"])]
        turn_urls = [url.strip() for url in os.getenv("CF_SFU_TURN_URLS", "").split(",") if url.strip()]
        turn_username = os.getenv("CF_SFU_TURN_USERNAME", "").strip()
        turn_credential = os.getenv("CF_SFU_TURN_CREDENTIAL", "").strip()
        if turn_urls:
            if not turn_username or not turn_credential:
                raise RuntimeError("CF_SFU_TURN_USERNAME and CF_SFU_TURN_CREDENTIAL are required when CF_SFU_TURN_URLS is set")
            ice_servers.append(RTCIceServer(urls=turn_urls, username=turn_username, credential=turn_credential))
            logger.info("SFU subscriber configured with TURN relay (%d URL(s))", len(turn_urls))
            if trace:
                trace.emit("turn", "configured", {"urls": [_safe_turn_url(url) for url in turn_urls],
                                                     "protocols": [_turn_transport(url) for url in turn_urls]})
                trace.emit("turn", "allocation_visibility", {
                    "status": "not_instrumented",
                    "reason": "TURN allocation internals are private and no exact-version callback is safely exposed",
                })
        else:
            logger.warning("SFU subscriber has no TURN server configured; using STUN only")
            if trace:
                trace.emit("turn", "not_configured", {})
        pc = RTCPeerConnection(RTCConfiguration(iceServers=ice_servers))
        log_peer_connection(pc, "subscriber", trace)
        if trace:
            for transceiver in pc.getTransceivers():
                transport = transceiver.receiver.transport
                transport.on("statechange", lambda transport=transport: trace.emit(
                    "dtls", "state", {"state": transport.state,
                                       "role": getattr(transport, "_role", None)}))
            trace.emit("dtls", "datagram_visibility", {
                "status": "not_instrumented",
                "reason": "packet tuples cannot be attributed reliably without altering private transport hooks",
            })

        @pc.on("track")
        def on_track(track):
            transceiver = next((item for item in pc.getTransceivers() if item.receiver.track.id == track.id), None)
            name = track_names.get(str(transceiver.mid)) if transceiver else None
            logger.info("SFU subscriber received track id=%s mid=%s camera=%s", track.id,
                        transceiver.mid if transceiver else None, name)
            if trace:
                trace.emit("media", "track_received", {"kind": track.kind,
                            "mid": transceiver.mid if transceiver else None,
                            "camera": name})
            if name is None:
                logger.error("Received SFU track without a known camera mapping")
                return
            async def consume():
                frame_count = 0
                try:
                    while True:
                        video_frame = await track.recv()
                        sources[name].push(video_frame.to_ndarray(format="bgr24"))
                        frame_count += 1
                        if frame_count == 1:
                            logger.info("First SFU video frame received for %s", name)
                            if trace:
                                trace.emit("media", "first_frame", {"camera": name})
                except MediaStreamError:
                    logger.warning("SFU video track ended for %s after %d frame(s)", name, frame_count)
                except Exception:
                    logger.exception("SFU video track consumer failed for %s", name)
                    raise
            asyncio.create_task(consume())

        logger.info("SFU subscriber remote SDP received; tracks advertised: %s", track_names)
        if trace:
            trace.emit("session", "remote_description", {"type": subscription["sessionDescription"].get("type")})
        log_redacted_sdp_transport("remote-offer", subscription["sessionDescription"]["sdp"])
        await pc.setRemoteDescription(RTCSessionDescription(**subscription["sessionDescription"]))
        await pc.setLocalDescription(await pc.createAnswer())
        if trace:
            trace.emit("session", "local_description", {"type": pc.localDescription.type})
        log_redacted_sdp_transport("local-answer", pc.localDescription.sdp)
        log_dtls_roles(pc)
        logger.info("SFU subscriber local SDP answer created; ICE gathering=%s", pc.iceGatheringState)
        await wait_for_ice(pc, trace=trace)
        logger.info("SFU subscriber ICE gathering complete")
        answer_result = signaling(
            "PUT", f"/api/sfu/subscribe/{subscriber_id}/answer",
            json={"sessionDescription": {"type": pc.localDescription.type, "sdp": pc.localDescription.sdp}},
        )
        logger.info("SFU subscriber renegotiation accepted by Pi API: %s", answer_result)
        if trace:
            trace.emit("session", "answer_submitted", {"accepted": True})
        try:
            await wait_for_connection(pc)
        except asyncio.TimeoutError:
            keep_diagnostic_alive = os.getenv("SFU_DIAGNOSTIC_KEEPALIVE", "0").strip().lower() in {
                "1", "true", "yes", "on",
            }
            if not keep_diagnostic_alive:
                raise
            logger.warning(
                "SFU diagnostic timed out; keeping peer connection alive for packet capture"
            )
            await asyncio.Event().wait()
        logger.info("Direct SFU frames feeding YOLO cam0 and cam1; no RTSP input bridge")
        outcome = "connected"
        while True:
            await asyncio.sleep(5)
            refresh_session_context(pipelines)
            for name, thread in zip(requested_tracks, threads):
                if not thread.is_alive():
                    raise RuntimeError(
                        f"ML pipeline thread for {name} exited; check preceding pipeline error"
                    )
    except Exception as error:
        failure_type = type(error).__name__
        if trace:
            trace.emit("session", "exception", {"error_type": failure_type})
        raise
    finally:
        for source in sources.values():
            source.release()
        for pipeline in pipelines:
            pipeline.running = False
        for thread in threads:
            thread.join(timeout=5)
        if pc:
            await pc.close()
        if subscriber_id:
            try:
                signaling("DELETE", f"/api/sfu/subscribe/{subscriber_id}")
            except Exception:
                logger.exception("Failed to close subscriber session")
        if publisher_id:
            try:
                signaling("DELETE", "/api/sfu/publish")
            except Exception:
                logger.exception("Failed to stop publisher")
        if trace:
            trace.close(outcome, failure_type)


def _turn_transport(url):
    lowered = url.lower()
    if "transport=tcp" in lowered or lowered.startswith("turns:"):
        return "tcp" if "transport=tcp" in lowered else "tls"
    return "udp"


def _safe_turn_url(url):
    """Keep only TURN scheme, hostname and port; omit query and userinfo."""
    from urllib.parse import urlsplit
    candidate = url.replace("turn:", "//", 1).replace("turns:", "//", 1)
    parsed = urlsplit(candidate)
    host = parsed.hostname or "unknown"
    port = parsed.port
    return f"turn://{host}" + (f":{port}" if port else "")


if __name__ == "__main__":
    asyncio.run(run())
