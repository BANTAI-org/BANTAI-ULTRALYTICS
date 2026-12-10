"""
ML Pipeline Runner with H.264 stream processing and health monitoring.
Supports primary and backup pipeline modes with Redis coordination.
"""

import os
import sys
import time
import signal
import logging
import json
import math
import tempfile
import subprocess
import threading
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import jwt
from ultralytics import YOLO
import redis
import requests

from bytetrack import ByteTracker
from service_jwt import sign_service_jwt

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Pipeline configuration from environment."""
    pipeline_id: str
    pipeline_type: str  # 'primary' or 'backup'
    stream_url: str
    model_path: str
    redis_host: str
    redis_port: int
    health_check_interval: int
    stream_timeout: int
    output_stream_url: Optional[str]
    enable_tracking: bool = True
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    # Evidence upload (R2)
    evidence_upload_enabled: bool = False
    evidence_api_base_url: Optional[str] = None
    evidence_api_prefix: str = '/api/v1'
    evidence_jwt_private_key: Optional[str] = None
    evidence_jwt_algorithm: str = 'RS256'
    evidence_jwt_issuer: Optional[str] = None
    evidence_jwt_audience: Optional[str] = None
    evidence_jwt_subject: Optional[str] = None
    evidence_jwt_ttl_seconds: int = 300
    evidence_jwt_key_id: Optional[str] = None
    session_context: Optional[Dict[str, Any]] = None
    evidence_no_detect_timeout: float = 5.0  # seconds
    evidence_pre_buffer_seconds: float = 10.0  # keep buffer before first detection
    evidence_use_nvdec: bool = True  # prefer hardware decode (nvdec)
    use_turn: bool = False
    turn_server: Optional[str] = None
    turn_username: Optional[str] = None
    turn_password: Optional[str] = None


class StreamHealthMonitor:
    """Monitors stream health and reports status to Redis."""
    
    def __init__(self, redis_client: redis.Redis, pipeline_id: str):
        self.redis = redis_client
        self.pipeline_id = pipeline_id
        self.last_frame_time = time.time()
        self.frame_count = 0
        
    def update(self, frame_received: bool):
        """Update health status."""
        if frame_received:
            self.last_frame_time = time.time()
            self.frame_count += 1
            
        # Update Redis with health status
        health_data = {
            'last_frame_time': self.last_frame_time,
            'frame_count': self.frame_count,
            'status': 'healthy' if frame_received else 'degraded'
        }
        self.redis.hset(f'pipeline:{self.pipeline_id}:health', mapping=health_data)
        self.redis.expire(f'pipeline:{self.pipeline_id}:health', 30)
        
    def is_healthy(self, timeout: int) -> bool:
        """Check if stream is healthy."""
        return (time.time() - self.last_frame_time) < timeout


class EvidenceUploader:
    """Handle evidence clipping and multipart upload to NestJS/R2."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.enabled = bool(
            config.evidence_upload_enabled and config.evidence_api_base_url
        )
        self.session = requests.Session()

    def _api_url(self, path: str) -> str:
        base_url = self.config.evidence_api_base_url.rstrip('/')
        prefix = self.config.evidence_api_prefix.strip('/')
        if prefix and not base_url.endswith(f'/{prefix}'):
            base_url = f'{base_url}/{prefix}'
        return f'{base_url}{path}'

    def _auth_headers(
        self,
        context: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, str]]:
        config = self.config
        if (
            context is None
            or not isinstance(context.get('user_id'), str)
            or not isinstance(context.get('device_id'), str)
        ):
            logger.error("No rider/device identity is available for service JWT")
            return None

        try:
            token = sign_service_jwt(
                private_key=config.evidence_jwt_private_key or '',
                algorithm=config.evidence_jwt_algorithm,
                issuer=config.evidence_jwt_issuer or '',
                audience=config.evidence_jwt_audience or '',
                subject=config.evidence_jwt_subject or '',
                ttl_seconds=config.evidence_jwt_ttl_seconds,
                user_id=context['user_id'],
                device_id=context['device_id'],
                key_id=config.evidence_jwt_key_id,
            )
        except (jwt.PyJWTError, TypeError, ValueError) as error:
            logger.error("Could not sign service JWT: %s", error)
            return None
        return {'Authorization': f'Bearer {token}'}

    def _has_active_session(self, context: Optional[Dict[str, Any]]) -> bool:
        return bool(context and context.get('active') is True)

    def _validate_active_context(
        self,
        context: Optional[Dict[str, Any]],
        threat_type: Optional[str],
        confidence: Optional[float],
    ) -> bool:
        if not self._has_active_session(context) or context is None:
            logger.error("No active Pi session context for evidence")
            return False
        location = context.get('location')
        if (
            not isinstance(context.get('user_id'), str)
            or not context['user_id'].strip()
            or not isinstance(context.get('device_id'), str)
            or not context['device_id'].strip()
            or not isinstance(location, dict)
            or not isinstance(location.get('latitude'), (int, float))
            or isinstance(location.get('latitude'), bool)
            or not math.isfinite(location.get('latitude'))
            or not -90 <= location.get('latitude') <= 90
            or not isinstance(location.get('longitude'), (int, float))
            or isinstance(location.get('longitude'), bool)
            or not math.isfinite(location.get('longitude'))
            or not -180 <= location.get('longitude') <= 180
            or threat_type not in ('GUN', 'BLADE')
            or not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            logger.error("Incomplete Pi ride context; refusing incident evidence")
            return False
        return True

    def initiate_multipart(
        self,
        file_name: str,
        content_type: str = 'video/mp4',
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        try:
            url = self._api_url('/storage/edge/evidence/multipart/initiate')
            if not context or not isinstance(context.get('device_id'), str):
                logger.error("Missing device serial for edge multipart initiation")
                return None
            body = {
                'hardware_serial': context['device_id'].strip(),
                'fileName': file_name,
                'contentType': content_type,
            }
            headers = self._auth_headers(context)
            if headers is None:
                return None
            resp = self.session.post(
                url,
                json=body,
                headers=headers,
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            logger.error(f"Failed to initiate multipart upload: {e}")
            return None
    
    def sign_parts(
        self,
        key: str,
        upload_id: str,
        part_numbers: List[int],
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        try:
            url = self._api_url('/storage/edge/evidence/multipart/sign-parts')
            headers = self._auth_headers(context)
            if headers is None:
                return None
            resp = self.session.post(
                url,
                json={
                    'key': key,
                    'uploadId': upload_id,
                    'partNumbers': part_numbers,
                },
                headers=headers,
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get('urls') or data
        except requests.RequestException as e:
            logger.error(f"Failed to sign parts: {e}")
            return None
    
    def complete_multipart(
        self,
        key: str,
        upload_id: str,
        parts: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        try:
            url = self._api_url('/storage/edge/evidence/multipart/complete')
            headers = self._auth_headers(context)
            if headers is None:
                return False
            resp = self.session.post(
                url,
                json={
                    'key': key,
                    'uploadId': upload_id,
                    'parts': parts,
                },
                headers=headers,
                timeout=30,
            )
            resp.raise_for_status()
            return True
        except requests.RequestException as e:
            logger.error(f"Failed to complete multipart upload: {e}")
            return False
    
    def upload_file_multipart(
        self,
        file_path: str,
        file_name: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        threat_type: Optional[str] = None,
        confidence: Optional[float] = None,
    ) -> bool:
        if not self.enabled:
            logger.warning("Evidence upload disabled or missing config")
            return False
        if not self._validate_active_context(context, threat_type, confidence):
            return False
        if self._auth_headers(context) is None:
            return False
        if not os.path.exists(file_path):
            logger.error(f"Evidence file not found: {file_path}")
            return False
        file_name = file_name or os.path.basename(file_path)
        init = self.initiate_multipart(file_name, context=context)
        if not init:
            return False
        upload_id = init.get('uploadId')
        key = init.get('objectKey') or init.get('key')
        if not upload_id or not key:
            logger.error(f"Invalid initiate response: {init}")
            return False
        part_size = 5 * 1024 * 1024  # 5MB
        part_numbers = []
        with open(file_path, 'rb') as f:
            i = 1
            while True:
                chunk = f.read(part_size)
                if not chunk:
                    break
                part_numbers.append(i)
                i += 1
        urls_info = self.sign_parts(key, upload_id, part_numbers, context=context)
        if not urls_info or len(urls_info) != len(part_numbers):
            logger.error("Failed to get presigned URLs for all parts")
            return False
        parts = []
        with open(file_path, 'rb') as f:
            for idx, pn in enumerate(part_numbers):
                chunk = f.read(part_size)
                url = urls_info[idx].get('url') if isinstance(urls_info[idx], dict) else urls_info[idx]
                try:
                    resp = requests.put(url, data=chunk, timeout=60)
                    resp.raise_for_status()
                    etag = resp.headers.get('ETag') or resp.headers.get('etag')
                    parts.append({'PartNumber': pn, 'ETag': etag or ''})
                except requests.RequestException as e:
                    logger.error(f"Failed to upload part {pn}: {e}")
                    return False
        if not self.complete_multipart(key, upload_id, parts, context=context):
            return False
        return self.create_incident(
            key,
            context,
            threat_type,
            confidence,
        )

    def create_incident(
        self,
        evidence_key: str,
        context: Optional[Dict[str, Any]],
        threat_type: Optional[str],
        confidence: Optional[float],
    ) -> bool:
        if (
            not self._validate_active_context(context, threat_type, confidence)
            or context is None
        ):
            return False
        headers = self._auth_headers(context)
        if headers is None:
            return False
        location = context.get('location')
        try:
            response = self.session.post(
                self._api_url('/incidents/edge'),
                json={
                    'trigger_source': 'EDGE_AI',
                    'hardware_serial': context['device_id'].strip(),
                    'threat_type': threat_type,
                    'threat_category': 'HAZARD',
                    'confidence_level': confidence,
                    'location': {
                        'latitude': location['latitude'],
                        'longitude': location['longitude'],
                    },
                    'evidence': [
                        {'key': evidence_key, 'type': 'video'},
                    ],
                },
                headers=headers,
                timeout=30,
            )
            response.raise_for_status()
            return True
        except requests.RequestException as error:
            logger.error("Failed to create service-authenticated EDGE_AI incident: %s", error)
            return False


class MLPipeline:
    """ML inference pipeline with H.264 stream processing."""
    
    def __init__(self, config: PipelineConfig, frame_source=None):
        self.config = config
        self.running = False
        self.model = None
        self.capture = frame_source
        self.writer = None
        self.output_process = None
        self.output_stdin = None
        self.redis = None
        self.health_monitor = None
        self.tracker = None
        self.evidence_uploader = EvidenceUploader(config) if config.evidence_upload_enabled else None
        # Evidence buffering
        self.frame_buffer: List[Tuple[float, np.ndarray]] = []
        self.first_detection_time: Optional[float] = None
        self.last_detection_time: Optional[float] = None
        self.recording_evidence = False
        self.evidence_clip_path: Optional[str] = None
        self.evidence_writer = None
        self.evidence_context: Optional[Dict[str, Any]] = None
        self.evidence_threat_type: Optional[str] = None
        self.evidence_confidence: Optional[float] = None
        self.buffer_max_seconds = max(30.0, config.evidence_pre_buffer_seconds + 60.0)
        
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self._signal_handler)
            signal.signal(signal.SIGTERM, self._signal_handler)
        
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}, shutting down...")
        self.running = False
        
    def _build_capture(self):
        """Open video capture with nvdec/turn support if configured."""
        url = self.config.stream_url
        logger.info(f"Opening stream: {url}")
        if self.config.use_turn and self.config.turn_server:
            logger.info(f"Using TURN server config: {self.config.turn_server}")
        if self.config.evidence_use_nvdec:
            # Try to prefer hardware decode; OpenCV with ffmpeg may use hardware if available
            os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'hwaccel;cuda|hwaccel_device;0')
        if self.capture is not None:
            return self.capture
        self.capture = cv2.VideoCapture(url)
        if not self.capture.isOpened():
            # Fallback: try with default options
            self.capture = cv2.VideoCapture(url)
        return self.capture
    
    def _start_output_publisher(self, width: int, height: int, fps: int):
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
            "-pix_fmt", "yuv420p", "-f", "rtsp", "-rtsp_transport", "tcp",
            self.config.output_stream_url,
        ]
        try:
            self.output_process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=None, bufsize=0,
            )
        except OSError as exc:
            raise RuntimeError(f"Failed to start FFmpeg output publisher: {exc}") from exc
        if self.output_process.poll() is not None:
            raise RuntimeError(
                f"FFmpeg output publisher exited immediately with code {self.output_process.returncode}"
            )
        self.output_stdin = self.output_process.stdin
        logger.info("FFmpeg output publisher started for %s", self.config.output_stream_url)

    def initialize(self):
        """Initialize pipeline components."""
        logger.info(f"Initializing {self.config.pipeline_type} pipeline {self.config.pipeline_id}")
        
        # Connect to Redis
        self.redis = redis.Redis(
            host=self.config.redis_host,
            port=self.config.redis_port,
            decode_responses=True
        )
        self.redis.ping()
        logger.info("Connected to Redis")
        
        # Initialize health monitor
        self.health_monitor = StreamHealthMonitor(self.redis, self.config.pipeline_id)
        
        # Load ML model
        logger.info(f"Loading model from {self.config.model_path}")
        self.model = YOLO(self.config.model_path)
        logger.info("Model loaded successfully")
        
        # Initialize ByteTracker
        if self.config.enable_tracking:
            logger.info("Initializing ByteTrack tracker")
            self.tracker = ByteTracker(
                track_thresh=self.config.track_thresh,
                track_buffer=self.config.track_buffer,
                match_thresh=self.config.match_thresh,
                frame_rate=30
            )
            logger.info("ByteTrack initialized")
        
        # Open input stream
        self._build_capture()
        
        if not self.capture.isOpened():
            raise RuntimeError(f"Failed to open stream: {self.config.stream_url}")
            
        # Get stream properties
        fps = int(self.capture.get(cv2.CAP_PROP_FPS)) or 30
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"Stream properties: {width}x{height} @ {fps}fps")
        self.fps = fps
        self.frame_size = (width, height)
        
        # Publish processed frames with FFmpeg; OpenCV does not reliably push RTSP.
        if self.config.output_stream_url:
            self._start_output_publisher(width, height, fps)
            
        # Register pipeline in Redis
        self.redis.hset(f'pipeline:{self.config.pipeline_id}', mapping={
            'type': self.config.pipeline_type,
            'status': 'running',
            'stream_url': self.config.stream_url,
            'started_at': time.time()
        })
        
        self.running = True
        logger.info("Pipeline initialized successfully")
        
    def _armed_detections(self, results) -> List[Dict[str, Any]]:
        detections = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            class_name = str(results.names[class_id]).strip().lower()
            if 'gun' in class_name or 'firearm' in class_name:
                threat_type = 'GUN'
            elif 'knife' in class_name or 'blade' in class_name:
                threat_type = 'BLADE'
            else:
                continue
            detections.append({
                'threat_type': threat_type,
                'confidence': float(box.conf[0]),
            })
        return detections

    def _snapshot_session_context(self) -> Optional[Dict[str, Any]]:
        context = self.config.session_context
        if not context or context.get('active') is not True:
            return None
        snapshot = dict(context)
        location = context.get('location')
        snapshot['location'] = dict(location) if isinstance(location, dict) else None
        return snapshot

    def _update_evidence_buffer(
        self,
        frame: np.ndarray,
        armed_detections: List[Dict[str, Any]],
        ts: float,
    ):
        if not self.evidence_uploader or not self.evidence_uploader.enabled:
            return
        has_detection = bool(armed_detections)
        # Add to buffer (ring buffer)
        self.frame_buffer.append((ts, frame.copy()))
        # Trim buffer
        if self.frame_buffer:
            cutoff = ts - self.buffer_max_seconds
            while self.frame_buffer and self.frame_buffer[0][0] < cutoff:
                self.frame_buffer.pop(0)
        if has_detection:
            self.last_detection_time = ts
            if self.evidence_context is None:
                self.evidence_context = self._snapshot_session_context()
            strongest_detection = max(
                armed_detections,
                key=lambda detection: detection['confidence'],
            )
            if (
                self.evidence_confidence is None
                or strongest_detection['confidence'] > self.evidence_confidence
            ):
                self.evidence_threat_type = strongest_detection['threat_type']
                self.evidence_confidence = strongest_detection['confidence']
            if not self.recording_evidence:
                self.first_detection_time = ts
                self.recording_evidence = True
                self.evidence_context = self._snapshot_session_context()
                logger.info(f"Evidence recording started at {ts}")
                # Start evidence writer from buffered frames if possible
                self._start_evidence_writer(ts)
        else:
            # Check timeout
            if self.recording_evidence and self.last_detection_time:
                if ts - self.last_detection_time >= self.config.evidence_no_detect_timeout:
                    logger.info(f"No detection for {self.config.evidence_no_detect_timeout}s - finalizing evidence clip")
                    self._finalize_evidence_clip()
    
    def _start_evidence_writer(self, start_ts: float):
        try:
            fps = getattr(self, 'fps', 30)
            size = getattr(self, 'frame_size', None)
            if not size and self.capture:
                w = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                size = (w, h)
            if not size:
                return
            tmpdir = tempfile.gettempdir()
            fname = f"evidence_{self.config.pipeline_id}_{int(time.time())}.mp4"
            self.evidence_clip_path = os.path.join(tmpdir, fname)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.evidence_writer = cv2.VideoWriter(self.evidence_clip_path, fourcc, fps, size)
            # Write buffered frames from start of detection window
            if self.first_detection_time:
                for fts, fframe in self.frame_buffer:
                    if fts >= self.first_detection_time - 0.01:  # include from first detection start
                        self.evidence_writer.write(fframe)
        except Exception as e:
            logger.error(f"Failed to start evidence writer: {e}")
            self.evidence_writer = None
            self.evidence_clip_path = None
    
    def _write_evidence_frame(self, frame: np.ndarray):
        if self.recording_evidence and self.evidence_writer is not None:
            try:
                self.evidence_writer.write(frame)
            except Exception as e:
                logger.error(f"Failed to write evidence frame: {e}")
    
    def _finalize_evidence_clip(self):
        try:
            if self.evidence_writer:
                self.evidence_writer.release()
                self.evidence_writer = None
            clip_path = self.evidence_clip_path
            context = self.evidence_context
            threat_type = self.evidence_threat_type
            confidence = self.evidence_confidence
            self.recording_evidence = False
            self.first_detection_time = None
            self.last_detection_time = None
            self.evidence_clip_path = None
            self.evidence_context = None
            self.evidence_threat_type = None
            self.evidence_confidence = None
            if clip_path and os.path.exists(clip_path) and self.evidence_uploader:
                logger.info(f"Uploading evidence clip: {clip_path}")
                # Try to upload in background thread would be better, but keep simple
                try:
                    self.evidence_uploader.upload_file_multipart(
                        clip_path,
                        context=context,
                        threat_type=threat_type,
                        confidence=confidence,
                    )
                except Exception as e:
                    logger.error(f"Evidence upload failed: {e}")
                finally:
                    try:
                        os.remove(clip_path)
                    except Exception:
                        pass
        except Exception as e:
            logger.error(f"Failed to finalize evidence clip: {e}")
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process frame with ML model and ByteTrack tracking."""
        results = self.model(frame, verbose=False)[0]
        
        annotated_frame = frame.copy()
        armed_detections = self._armed_detections(results)
        has_detection = bool(armed_detections)
        
        if self.config.enable_tracking and len(results.boxes) > 0:
            # Prepare detections for ByteTrack: [x1, y1, x2, y2, score, class_id]
            detections = []
            for box in results.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                detections.append([x1, y1, x2, y2, conf, cls])
                
            detections = np.array(detections)
            
            # Update tracker
            tracks = self.tracker.update(detections)
            
            # Draw tracked objects
            track_data = []
            for track in tracks:
                x1, y1, x2, y2 = map(int, track.tlbr)
                track_id = track.track_id
                score = track.score
                cls = track.cls
                
                # Color based on track ID for consistency
                color = self._get_track_color(track_id)
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label with track ID
                label = f"ID:{track_id} {results.names[cls]} {score:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                
                # Draw label background
                cv2.rectangle(
                    annotated_frame,
                    (x1, y1 - label_size[1] - 10),
                    (x1 + label_size[0], y1),
                    color,
                    -1
                )
                
                # Draw label text
                cv2.putText(
                    annotated_frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
                )
                
                track_data.append({
                    'track_id': track_id,
                    'class': results.names[cls],
                    'score': float(score),
                    'bbox': [int(x1), int(y1), int(x2), int(y2)]
                })
                
            # Store tracking data in Redis
            detection_data = {
                'count': len(tracks),
                'timestamp': time.time(),
                'tracked_objects': str(track_data)
            }
            self.redis.hset(f'pipeline:{self.config.pipeline_id}:detections', mapping=detection_data)
            
        elif len(results.boxes) > 0:
            # No tracking - just draw detections
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = f"{results.names[cls]} {conf:.2f}"
                
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )
                
            # Store detections in Redis
            detection_data = {
                'count': len(results.boxes),
                'timestamp': time.time(),
                'classes': ','.join([results.names[int(b.cls[0])] for b in results.boxes])
            }
            self.redis.hset(f'pipeline:{self.config.pipeline_id}:detections', mapping=detection_data)
        else:
            has_detection = False
            detection_data = {
                'count': 0,
                'timestamp': time.time(),
                'classes': ''
            }
            self.redis.hset(f'pipeline:{self.config.pipeline_id}:detections', mapping=detection_data)
        
        # Evidence handling
        try:
            ts = time.time()
            self._update_evidence_buffer(frame, armed_detections, ts)
            self._write_evidence_frame(frame)
        except Exception as e:
            logger.error(f"Evidence handling error: {e}")
        
        return annotated_frame
    
    def _get_track_color(self, track_id: int) -> Tuple[int, int, int]:
        """Get consistent color for track ID."""
        # Generate color based on track ID
        np.random.seed(track_id)
        color = tuple(map(int, np.random.randint(50, 255, 3)))
        return color
        
    def run(self):
        """Main pipeline loop."""
        try:
            self.initialize()
            
            frame_count = 0
            last_health_check = time.time()
            
            while self.running:
                ret, frame = self.capture.read()
                
                if not ret:
                    logger.warning("Failed to read frame from stream")
                    self.health_monitor.update(False)
                    
                    # Check if stream is down
                    if not self.health_monitor.is_healthy(self.config.stream_timeout):
                        logger.error("Stream timeout detected")
                        self.redis.publish('stream:failure', self.config.pipeline_id)
                        break
                        
                    time.sleep(0.1)
                    continue
                    
                # Update health status
                self.health_monitor.update(True)
                
                # Process frame with ML model
                processed_frame = self.process_frame(frame)
                
                # Write to output stream
                if self.output_process:
                    if self.output_process.poll() is not None:
                        raise RuntimeError(
                            f"FFmpeg output publisher exited with code {self.output_process.returncode}"
                        )
                    try:
                        self.output_stdin.write(np.ascontiguousarray(processed_frame).tobytes())
                    except (BrokenPipeError, OSError) as exc:
                        raise RuntimeError(f"FFmpeg output publisher pipe failed: {exc}") from exc
                    
                frame_count += 1
                
                # Periodic health check
                if time.time() - last_health_check > self.config.health_check_interval:
                    logger.info(f"Processed {frame_count} frames, stream healthy")
                    last_health_check = time.time()
                    
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            self.redis.publish('pipeline:error', f"{self.config.pipeline_id}:{str(e)}")
            
        finally:
            self.cleanup()
            
    def cleanup(self):
        """Clean up resources."""
        logger.info("Cleaning up pipeline resources")
        
        if self.capture:
            self.capture.release()
            
        if self.writer:
            self.writer.release()

        if self.output_process:
            if self.output_stdin and not self.output_stdin.closed:
                self.output_stdin.close()
            try:
                self.output_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.output_process.terminate()
                try:
                    self.output_process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.output_process.kill()
                    self.output_process.wait()
            self.output_process = None
            self.output_stdin = None
            
        if self.redis:
            self.redis.hset(f'pipeline:{self.config.pipeline_id}', 'status', 'stopped')
            
        logger.info("Pipeline stopped")


def load_config_from_env() -> PipelineConfig:
    """Load configuration from environment variables."""
    return PipelineConfig(
        pipeline_id=os.getenv('PIPELINE_ID', 'pipeline-1'),
        pipeline_type=os.getenv('PIPELINE_TYPE', 'primary'),
        stream_url=os.getenv('STREAM_URL', 'rtsp://localhost:8554/stream'),
        model_path=os.getenv('MODEL_PATH', '/app/weights/best.pt'),
        redis_host=os.getenv('REDIS_HOST', 'redis'),
        redis_port=int(os.getenv('REDIS_PORT', '6379')),
        health_check_interval=int(os.getenv('HEALTH_CHECK_INTERVAL', '10')),
        stream_timeout=int(os.getenv('STREAM_TIMEOUT', '30')),
        output_stream_url=os.getenv('OUTPUT_STREAM_URL'),
        enable_tracking=os.getenv('ENABLE_TRACKING', 'true').lower() == 'true',
        track_thresh=float(os.getenv('TRACK_THRESH', '0.5')),
        track_buffer=int(os.getenv('TRACK_BUFFER', '30')),
        match_thresh=float(os.getenv('MATCH_THRESH', '0.8')),
        evidence_upload_enabled=os.getenv('EVIDENCE_UPLOAD_ENABLED', 'false').lower() == 'true',
        evidence_api_base_url=os.getenv('EVIDENCE_API_BASE_URL') or os.getenv('NESTJS_API_URL') or os.getenv('API_BASE_URL'),
        evidence_api_prefix=os.getenv('EVIDENCE_API_PREFIX', '/api/v1'),
        evidence_jwt_private_key=os.getenv('EVIDENCE_JWT_PRIVATE_KEY'),
        evidence_jwt_algorithm=os.getenv('EVIDENCE_JWT_ALGORITHM', 'RS256'),
        evidence_jwt_issuer=os.getenv('EVIDENCE_JWT_ISSUER'),
        evidence_jwt_audience=os.getenv('EVIDENCE_JWT_AUDIENCE'),
        evidence_jwt_subject=os.getenv('EVIDENCE_JWT_SUBJECT'),
        evidence_jwt_ttl_seconds=int(os.getenv('EVIDENCE_JWT_TTL_SECONDS', '300')),
        evidence_jwt_key_id=os.getenv('EVIDENCE_JWT_KEY_ID'),
        evidence_no_detect_timeout=float(os.getenv('EVIDENCE_NO_DETECT_TIMEOUT', '5.0')),
        evidence_pre_buffer_seconds=float(os.getenv('EVIDENCE_PRE_BUFFER_SECONDS', '10.0')),
        evidence_use_nvdec=os.getenv('EVIDENCE_USE_NVDEC', 'true').lower() == 'true',
        use_turn=os.getenv('USE_TURN', 'false').lower() == 'true',
        turn_server=os.getenv('TURN_SERVER') or os.getenv('TURN_URL'),
        turn_username=os.getenv('TURN_USERNAME'),
        turn_password=os.getenv('TURN_PASSWORD'),
    )


if __name__ == '__main__':
    config = load_config_from_env()
    pipeline = MLPipeline(config)
    pipeline.run()
