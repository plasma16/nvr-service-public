#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import os
import shutil
import signal
import sqlite3
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


CAMERA_CSV = "cctv_list.csv"
MODEL_PATH = "yolo26n.pt"
DB_PATH = "nvr_events.db"
TRAIN_SCRIPT = "train_custom_yolo.py"
USERNAME = ""
PASSWORD = ""
PORT = 80
RTSP_PORT = 554
USE_HTTPS = False
SNAPSHOT_PATHS = ["/cgi-bin/snapshot.cgi?channel=1"]
RTSP_URL_TEMPLATE = "rtsp://{username}:{password}@{camera_ip}:{port}/cam/realmonitor?channel=1&subtype=0"
DEFAULT_NTP_SERVER = "pool.ntp.org"
CONNECT_TIMEOUT = 5
MAX_TIME = 15
MAX_WORKERS = 8
DEFAULT_PERIOD_SECONDS = 60
CONFIDENCE_THRESHOLD = 0.25
PUDDLE_CONFIDENCE_THRESHOLD = 0.35
TRACK_MAX_DISTANCE = 150.0
TRACK_STALE_SECONDS = 900
TARGET_CLASSES = {"person", "dog", "cat"}
PUDDLE_CLASS_NAME = "water_puddle"
PUDDLE_MODEL_LABEL_ALIASES = {"water_puddle", "puddle", "water", "wet_floor", "spill"}
ROBOFLOW_PUDDLE_PROJECT_ID = "water-detection-rsipr"
ROBOFLOW_PUDDLE_MODEL_VERSION = "12"
STORAGE_DIR = "storage"
ALL_SNAPSHOTS_DIR = "all"
DETECTED_SNAPSHOTS_DIR = "detected"
MANUAL_SORT_ORDER_FILE = "manual_sort_order.json"
NVR_CHANNEL_MAP_FILE = "nvr_channel_map.json"
UPDATE_RESTART_STATUS_FILE = "update_restart_status.json"
MANUAL_LABELS_DIR = "training_data"
MANUAL_LABELS_POSITIVES_DIR = "positives"
MANUAL_LABELS_NEGATIVES_DIR = "negatives"
MANUAL_TRAINING_OUTPUT_DIR = "manual_training"
DEFAULT_CAMERA_ORDER_LAST_OCTETS = [
    "129", "15", "130", "131", "133", "132", "55", "14", "38", "91",
    "154", "21", "53", "16", "170", "158", "157", "149", "150", "104",
    "137", "139", "140", "125", "41", "127",
]
MIN_FREE_DISK_GB = 250
MIN_FREE_DISK_RATIO = 0.10
DOG_POOP_CONFIDENCE_MIN = 0.35
DOG_POOP_MIN_WIDTH_HEIGHT_RATIO = 1.15
DOG_POOP_MIN_BOTTOM_RATIO = 0.60
DOG_POOP_GIF_FRAME_COUNT = 6
DOG_POOP_GIF_FRAME_DELAY_SECONDS = 1.0
DOG_POOP_GIF_FRAME_DURATION_MS = 700
DOG_POOP_CONFIRMATION_FRAMES = 4
PERSON_CLIP_SECONDS = 10
MAX_VIDEO_CLIP_SECONDS = 300
PERSON_CLIP_MAX_FPS = 12.0
DEFAULT_AC_VACANCY_SECONDS = 300


def preferred_yolo_device(explicit_device: str = "") -> str | None:
    if explicit_device:
        return explicit_device
    try:
        import torch
    except Exception:
        return None
    try:
        return "0" if torch.cuda.is_available() else None
    except Exception:
        return None
MAX_AC_LAST_SEEN_AGE_SECONDS = 24 * 60 * 60
RUNAWAY_DOG_FOLLOWUP_COUNT = 3
RUNAWAY_DOG_FOLLOWUP_SECONDS = 3
ENABLE_RUNAWAY_DOG_ALERTS = False
JPEG_STDERR_LOCK = threading.Lock()
THUMBNAIL_MAX_DIMENSION = 480
PROGRESSIVE_JPEG_QUALITY = 82
THUMBNAIL_JPEG_QUALITY = 68
SLIDER_HISTORY_MAX_ROWS_DETECTED = 50000
SLIDER_HISTORY_MAX_ROWS_ALL = 8000
LIGHTS_OFF_MEAN_BRIGHTNESS_THRESHOLD = 55.0
DISPLAY_TIMEZONE = timezone(timedelta(hours=8), name="GMT+8")
CAMERA_IP_PREFIX = "192.168.1."
ENABLE_BASEMENT_DOOR_OPEN_DETECTION = False
DOOR_MONITOR_CAMERA_IP = f"{CAMERA_IP_PREFIX}21"
DOOR_CLOSED_SAMPLE_FILE = "door_closed.jpg"
DOOR_OPEN_SAMPLE_FILE = "door_open.jpg"
DOOR_ROI_X = 1024
DOOR_ROI_Y = 74
DOOR_ROI_WIDTH = 164
DOOR_ROI_HEIGHT = 27
DOOR_STATE_MIN_SCORE_DELTA = 1.5
DOOR_OPEN_ALERT_DELAY_SECONDS = 120
GYM_EXIT_CAMERA_IP = f"{CAMERA_IP_PREFIX}132"
GYM_EXIT_ZONE_MIN_X_RATIO = 0.50
GYM_EXIT_ZONE_MIN_Y_RATIO = 0.50
MANUAL_TRAINING_CLASS_NAMES = ["person", "dog", "cat"]
MANUAL_TRAINING_EPOCHS = 10
MANUAL_TRAINING_BATCH = 8
MANUAL_TRAINING_WORKERS = 2
TELEGRAM_STATIC_CAMERA_GROUPS = {
    "games_room": ["131", "130", "133"],
    "football_field": ["104"],
    "pool": ["170", "158", "157"],
    "b2": ["21", "53", "16"],
    "guardhouse": ["38", "91"],
}
TELEGRAM_AC_ACTIONS = {
    "gym_off": ("gym", False),
    "gym_on": ("gym", True),
    "function_room_off": ("function_room", False),
    "function_room_on": ("function_room", True),
}


class NvrHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


def find_listening_pids_on_port(port: int) -> list[int]:
    if not sys.platform.startswith("linux"):
        return []
    try:
        result = subprocess.run(
            ["netstat", "-nlp"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if result.returncode != 0:
        return []
    pids: list[int] = []
    suffix = f":{port}"
    for line in result.stdout.splitlines():
        if "LISTEN" not in line or suffix not in line:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        local_address = parts[3]
        pid_program = parts[6]
        if not local_address.endswith(suffix):
            continue
        pid_text = pid_program.split("/", 1)[0].strip()
        if not pid_text.isdigit():
            continue
        pid = int(pid_text)
        if pid > 0 and pid != os.getpid() and pid not in pids:
            pids.append(pid)
    return pids


def force_drop_port_listener(port: int) -> list[int]:
    killed: list[int] = []
    for pid in find_listening_pids_on_port(port):
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except OSError:
            continue
    if killed:
        time.sleep(1.0)
    return killed


def parse_env_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip().strip('"').strip("'")
    if not key:
        return None
    return key, value


def load_env_files(base_dir: Path) -> None:
    for name in (".env", ".env.secrets"):
        path = base_dir / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            parsed = parse_env_line(line)
            if parsed is None:
                continue
            key, value = parsed
            os.environ[key] = value


def env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def parse_timestamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def format_display_timestamp(value: str | None) -> str:
    if not value:
        return "never"
    return parse_timestamp(value).astimezone(DISPLAY_TIMEZONE).strftime("%Y-%m-%d %H:%M:%S GMT+8")


def day_bounds_utc(date_value: str) -> tuple[str, str]:
    day_start_local = datetime.strptime(date_value, "%Y-%m-%d").replace(tzinfo=DISPLAY_TIMEZONE)
    day_end_local = day_start_local + timedelta(days=1)
    day_start_utc = day_start_local.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    day_end_utc = day_end_local.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return day_start_utc, day_end_utc


def normalize_camera_reference(camera_ref: str | None) -> str | None:
    if not camera_ref:
        return None
    value = camera_ref.strip()
    if not value:
        return None
    if value.isdigit():
        return f"{CAMERA_IP_PREFIX}{value}"
    if value.startswith(CAMERA_IP_PREFIX):
        return value
    return value


def normalize_room_key(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def default_camera_order(camera_ips: list[str]) -> list[str]:
    preferred = [normalize_camera_reference(item) for item in DEFAULT_CAMERA_ORDER_LAST_OCTETS]
    normalized_preferred = [item for item in preferred if item]
    ordered: list[str] = []
    seen: set[str] = set()
    for camera_ip in normalized_preferred + sorted(camera_ips):
        if camera_ip and camera_ip in camera_ips and camera_ip not in seen:
            ordered.append(camera_ip)
            seen.add(camera_ip)
    return ordered


def html_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self._config_cache: dict[str, str] | None = None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS config (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_id INTEGER,
                    camera_ip TEXT NOT NULL,
                    captured_at TEXT NOT NULL,
                    labels_json TEXT NOT NULL,
                    detections_json TEXT NOT NULL,
                    original_path TEXT,
                    annotated_path TEXT,
                    original_image BLOB NOT NULL,
                    annotated_image BLOB NOT NULL,
                    sent_at TEXT,
                    telegram_sent_at TEXT
                );
                CREATE TABLE IF NOT EXISTS snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_ip TEXT NOT NULL,
                    captured_at TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    detection_count INTEGER NOT NULL DEFAULT 0,
                    labels_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS idx_detections_captured_at
                    ON detections(captured_at DESC);
                CREATE INDEX IF NOT EXISTS idx_detections_camera_time
                    ON detections(camera_ip, captured_at DESC);
                CREATE INDEX IF NOT EXISTS idx_detections_snapshot_id
                    ON detections(snapshot_id);
                CREATE INDEX IF NOT EXISTS idx_snapshots_captured_at
                    ON snapshots(captured_at DESC);
                CREATE INDEX IF NOT EXISTS idx_snapshots_camera_time
                    ON snapshots(camera_ip, captured_at DESC);
                """
            )
            self._ensure_column(conn, "detections", "snapshot_id", "INTEGER")
            self._ensure_column(conn, "detections", "original_path", "TEXT")
            self._ensure_column(conn, "detections", "annotated_path", "TEXT")
            self._ensure_column(conn, "detections", "telegram_sent_at", "TEXT")

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, column_def: str) -> None:
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_def}")
            conn.commit()

    def get_config(self) -> dict[str, str]:
        with self.lock, self._connect() as conn:
            if self._config_cache is None:
                rows = conn.execute("SELECT key, value FROM config").fetchall()
                self._config_cache = {str(row["key"]): str(row["value"]) for row in rows}
            return dict(self._config_cache)

    def set_config(self, key: str, value: str) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO config (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )
            conn.commit()
            if self._config_cache is None:
                self._config_cache = {}
            self._config_cache[str(key)] = str(value)

    def insert_detection(
        self,
        snapshot_id: int | None,
        camera_ip: str,
        captured_at: str,
        labels_json: str,
        detections_json: str,
        original_path: str | None,
        annotated_path: str | None,
        original_image: bytes,
        annotated_image: bytes,
    ) -> int:
        with self.lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detections (
                    snapshot_id,
                    camera_ip,
                    captured_at,
                    labels_json,
                    detections_json,
                    original_path,
                    annotated_path,
                    original_image,
                    annotated_image
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    camera_ip,
                    captured_at,
                    labels_json,
                    detections_json,
                    original_path,
                    annotated_path,
                    original_image,
                    annotated_image,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def insert_snapshot(
        self,
        camera_ip: str,
        captured_at: str,
        image_path: str,
        file_size: int,
        detection_count: int = 0,
        labels_json: str = "[]",
    ) -> int:
        with self.lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO snapshots (
                    camera_ip,
                    captured_at,
                    image_path,
                    file_size,
                    detection_count,
                    labels_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (camera_ip, captured_at, image_path, file_size, detection_count, labels_json),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def update_snapshot_detection_status(self, snapshot_id: int, detection_count: int, labels_json: str) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE snapshots
                SET detection_count = ?, labels_json = ?
                WHERE id = ?
                """,
                (detection_count, labels_json, snapshot_id),
            )
            conn.commit()

    def mark_sent(self, detection_id: int) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                "UPDATE detections SET sent_at = ? WHERE id = ?",
                (utc_now_iso(), detection_id),
            )
            conn.commit()

    def mark_telegram_sent(self, detection_id: int) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                "UPDATE detections SET telegram_sent_at = ? WHERE id = ?",
                (utc_now_iso(), detection_id),
            )
            conn.commit()

    def get_detection(self, detection_id: int) -> sqlite3.Row | None:
        with self.lock, self._connect() as conn:
            return conn.execute("SELECT * FROM detections WHERE id = ?", (detection_id,)).fetchone()

    def get_snapshot(self, snapshot_id: int) -> sqlite3.Row | None:
        with self.lock, self._connect() as conn:
            return conn.execute("SELECT * FROM snapshots WHERE id = ?", (snapshot_id,)).fetchone()

    def list_snapshot_paths(self) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute("SELECT id, camera_ip, captured_at, image_path FROM snapshots").fetchall()

    def list_detection_paths(self) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute(
                "SELECT id, camera_ip, captured_at, original_path, annotated_path FROM detections"
            ).fetchall()

    def update_snapshot_paths(self, updates: list[tuple[str, int]]) -> None:
        if not updates:
            return
        with self.lock, self._connect() as conn:
            conn.executemany("UPDATE snapshots SET image_path = ? WHERE id = ?", updates)
            conn.commit()

    def update_detection_paths(self, updates: list[tuple[str | None, str | None, int]]) -> None:
        if not updates:
            return
        with self.lock, self._connect() as conn:
            conn.executemany(
                "UPDATE detections SET original_path = ?, annotated_path = ? WHERE id = ?",
                updates,
            )
            conn.commit()

    def latest_snapshot(self, camera_ip: str | None = None) -> sqlite3.Row | None:
        sql = "SELECT * FROM snapshots"
        params: list[Any] = []
        if camera_ip:
            sql += " WHERE camera_ip = ?"
            params.append(camera_ip)
        sql += " ORDER BY captured_at DESC LIMIT 1"
        with self.lock, self._connect() as conn:
            return conn.execute(sql, params).fetchone()

    def latest_detection(self, camera_ip: str | None = None, require_pooping: bool = False) -> sqlite3.Row | None:
        sql = "SELECT * FROM detections"
        where = []
        params: list[Any] = []
        if camera_ip:
            where.append("camera_ip = ?")
            params.append(camera_ip)
        if require_pooping:
            where.append("detections_json LIKE ?")
            params.append('%"pooping_likely": true%')
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY captured_at DESC LIMIT 1"
        with self.lock, self._connect() as conn:
            return conn.execute(sql, params).fetchone()

    def latest_person_detection(self, camera_ip: str) -> sqlite3.Row | None:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT *
                FROM detections
                WHERE camera_ip = ?
                  AND detections_json LIKE ?
                ORDER BY captured_at DESC
                LIMIT 1
                """,
                (camera_ip, '%"class_name": "person"%'),
            ).fetchone()

    def latest_person_detection_between(
        self,
        camera_ip: str,
        captured_at_start: str,
        captured_at_end: str,
    ) -> sqlite3.Row | None:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT *
                FROM detections
                WHERE camera_ip = ?
                  AND captured_at >= ?
                  AND captured_at <= ?
                  AND detections_json LIKE ?
                ORDER BY captured_at DESC
                LIMIT 1
                """,
                (camera_ip, captured_at_start, captured_at_end, '%"class_name": "person"%'),
            ).fetchone()

    def list_detections(
        self,
        *,
        date_value: str | None = None,
        camera_ip: str | None = None,
        captured_at_start: str | None = None,
        captured_at_end: str | None = None,
        offset: int = 0,
        limit: int = 40,
    ) -> list[sqlite3.Row]:
        where = []
        params: list[Any] = []
        if date_value:
            where.append("date(replace(replace(captured_at, 'T', ' '), 'Z', '')) = ?")
            params.append(date_value)
        if camera_ip:
            where.append("camera_ip = ?")
            params.append(camera_ip)
        if captured_at_start:
            where.append("captured_at >= ?")
            params.append(captured_at_start)
        if captured_at_end:
            where.append("captured_at < ?")
            params.append(captured_at_end)
        sql = "SELECT id, camera_ip, captured_at, labels_json, detections_json, sent_at, telegram_sent_at, snapshot_id FROM detections"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY captured_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self.lock, self._connect() as conn:
            return conn.execute(sql, params).fetchall()

    def list_snapshots(
        self,
        *,
        date_value: str | None = None,
        camera_ip: str | None = None,
        captured_at_start: str | None = None,
        captured_at_end: str | None = None,
        offset: int = 0,
        limit: int = 40,
    ) -> list[sqlite3.Row]:
        where = []
        params: list[Any] = []
        if date_value:
            where.append("date(replace(replace(captured_at, 'T', ' '), 'Z', '')) = ?")
            params.append(date_value)
        if camera_ip:
            where.append("camera_ip = ?")
            params.append(camera_ip)
        if captured_at_start:
            where.append("captured_at >= ?")
            params.append(captured_at_start)
        if captured_at_end:
            where.append("captured_at < ?")
            params.append(captured_at_end)
        sql = "SELECT id, camera_ip, captured_at, image_path, file_size, detection_count, labels_json FROM snapshots"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY captured_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self.lock, self._connect() as conn:
            return conn.execute(sql, params).fetchall()

    def latest_snapshots_by_camera(
        self,
        *,
        camera_ips: list[str] | None = None,
        captured_at_start: str | None = None,
        captured_at_end: str | None = None,
    ) -> list[sqlite3.Row]:
        where = []
        params: list[Any] = []
        if camera_ips:
            placeholders = ",".join("?" for _ in camera_ips)
            where.append(f"camera_ip IN ({placeholders})")
            params.extend(camera_ips)
        if captured_at_start:
            where.append("captured_at >= ?")
            params.append(captured_at_start)
        if captured_at_end:
            where.append("captured_at < ?")
            params.append(captured_at_end)
        where_clause = f"WHERE {' AND '.join(where)}" if where else ""
        sql = f"""
            SELECT s.id, s.camera_ip, s.captured_at, s.image_path, s.file_size, s.detection_count, s.labels_json
            FROM snapshots s
            INNER JOIN (
                SELECT camera_ip, MAX(captured_at) AS max_captured_at
                FROM snapshots
                {where_clause}
                GROUP BY camera_ip
            ) latest
              ON latest.camera_ip = s.camera_ip
             AND latest.max_captured_at = s.captured_at
            ORDER BY s.captured_at DESC, s.id DESC
        """
        with self.lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        by_camera: dict[str, sqlite3.Row] = {}
        for row in rows:
            by_camera.setdefault(str(row["camera_ip"]), row)
        return list(by_camera.values())

    def latest_detections_by_camera(
        self,
        *,
        camera_ips: list[str] | None = None,
        captured_at_start: str | None = None,
        captured_at_end: str | None = None,
    ) -> list[sqlite3.Row]:
        where = []
        params: list[Any] = []
        if camera_ips:
            placeholders = ",".join("?" for _ in camera_ips)
            where.append(f"camera_ip IN ({placeholders})")
            params.extend(camera_ips)
        if captured_at_start:
            where.append("captured_at >= ?")
            params.append(captured_at_start)
        if captured_at_end:
            where.append("captured_at < ?")
            params.append(captured_at_end)
        where_clause = f"WHERE {' AND '.join(where)}" if where else ""
        sql = f"""
            SELECT d.id, d.camera_ip, d.captured_at, d.labels_json, d.detections_json, d.sent_at, d.telegram_sent_at, d.snapshot_id
            FROM detections d
            INNER JOIN (
                SELECT camera_ip, MAX(captured_at) AS max_captured_at
                FROM detections
                {where_clause}
                GROUP BY camera_ip
            ) latest
              ON latest.camera_ip = d.camera_ip
             AND latest.max_captured_at = d.captured_at
            ORDER BY d.captured_at DESC, d.id DESC
        """
        with self.lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        by_camera: dict[str, sqlite3.Row] = {}
        for row in rows:
            by_camera.setdefault(str(row["camera_ip"]), row)
        return list(by_camera.values())

    def list_snapshots_in_window(
        self,
        *,
        camera_ip: str,
        captured_at_start: str,
        captured_at_end: str,
        limit: int = 200,
    ) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT id, camera_ip, captured_at, image_path, file_size, detection_count, labels_json
                FROM snapshots
                WHERE camera_ip = ?
                  AND captured_at >= ?
                  AND captured_at <= ?
                ORDER BY captured_at ASC
                LIMIT ?
                """,
                (camera_ip, captured_at_start, captured_at_end, limit),
            ).fetchall()

    def list_snapshots_since(
        self,
        *,
        camera_ip: str,
        captured_at_start: str,
        limit: int = 5000,
    ) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT id, camera_ip, captured_at, image_path, file_size, detection_count, labels_json
                FROM snapshots
                WHERE camera_ip = ?
                  AND captured_at >= ?
                ORDER BY captured_at ASC
                LIMIT ?
                """,
                (camera_ip, captured_at_start, limit),
            ).fetchall()

    def available_dates(self, table: str = "snapshots") -> list[str]:
        with self.lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT substr(captured_at, 1, 10) AS day FROM {table} ORDER BY day DESC"
            ).fetchall()
        return [row["day"] for row in rows]

    def camera_list(self, table: str = "snapshots") -> list[str]:
        with self.lock, self._connect() as conn:
            rows = conn.execute(f"SELECT DISTINCT camera_ip FROM {table} ORDER BY camera_ip").fetchall()
        return [row["camera_ip"] for row in rows]

    def oldest_snapshots(self, limit: int = 50) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT id, image_path
                FROM snapshots
                ORDER BY captured_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def detections_for_snapshot(self, snapshot_id: int) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute(
                "SELECT id, annotated_path, original_path FROM detections WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchall()

    def delete_detections_for_snapshot(self, snapshot_id: int) -> None:
        with self.lock, self._connect() as conn:
            conn.execute("DELETE FROM detections WHERE snapshot_id = ?", (snapshot_id,))
            conn.commit()

    def delete_detections_for_capture(self, camera_ip: str, captured_at: str, snapshot_id: int | None = None) -> None:
        with self.lock, self._connect() as conn:
            if snapshot_id is not None and snapshot_id > 0:
                conn.execute(
                    "DELETE FROM detections WHERE snapshot_id = ? OR (camera_ip = ? AND captured_at = ?)",
                    (snapshot_id, camera_ip, captured_at),
                )
            else:
                conn.execute(
                    "DELETE FROM detections WHERE camera_ip = ? AND captured_at = ?",
                    (camera_ip, captured_at),
                )
            conn.commit()

    def delete_snapshot(self, snapshot_id: int) -> None:
        with self.lock, self._connect() as conn:
            conn.execute("DELETE FROM detections WHERE snapshot_id = ?", (snapshot_id,))
            conn.execute("DELETE FROM snapshots WHERE id = ?", (snapshot_id,))
            conn.commit()

    def oldest_capture_days(self, limit: int = 3) -> list[str]:
        with self.lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT day
                FROM (
                    SELECT DISTINCT substr(captured_at, 1, 10) AS day FROM snapshots
                    UNION
                    SELECT DISTINCT substr(captured_at, 1, 10) AS day FROM detections
                )
                WHERE day IS NOT NULL AND day != ''
                ORDER BY day ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [str(row["day"]) for row in rows if row["day"]]

    def snapshots_for_day(self, day: str) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT id, image_path
                FROM snapshots
                WHERE substr(captured_at, 1, 10) = ?
                """,
                (day,),
            ).fetchall()

    def detections_for_day(self, day: str) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT id, annotated_path, original_path
                FROM detections
                WHERE substr(captured_at, 1, 10) = ?
                """,
                (day,),
            ).fetchall()

    def delete_day(self, day: str) -> tuple[int, int]:
        with self.lock, self._connect() as conn:
            detections_deleted = conn.execute(
                "DELETE FROM detections WHERE substr(captured_at, 1, 10) = ?",
                (day,),
            ).rowcount
            snapshots_deleted = conn.execute(
                "DELETE FROM snapshots WHERE substr(captured_at, 1, 10) = ?",
                (day,),
            ).rowcount
            conn.commit()
        return max(0, int(snapshots_deleted or 0)), max(0, int(detections_deleted or 0))


@dataclass
class Track:
    track_id: int
    class_name: str
    centroid: tuple[float, float]
    last_seen: datetime


class SnapshotTracker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.next_track_id = 1
        self.tracks_by_camera: dict[str, list[Track]] = {}

    def assign(self, camera_ip: str, class_name: str, centroid: tuple[float, float], captured_at: datetime) -> int:
        with self.lock:
            camera_tracks = self.tracks_by_camera.setdefault(camera_ip, [])
            cutoff = captured_at - timedelta(seconds=TRACK_STALE_SECONDS)
            camera_tracks[:] = [track for track in camera_tracks if track.last_seen >= cutoff]
            best_track: Track | None = None
            best_distance = TRACK_MAX_DISTANCE
            for track in camera_tracks:
                if track.class_name != class_name:
                    continue
                distance = math.dist(track.centroid, centroid)
                if distance <= best_distance:
                    best_distance = distance
                    best_track = track
            if best_track is not None:
                best_track.centroid = centroid
                best_track.last_seen = captured_at
                return best_track.track_id
            track = Track(self.next_track_id, class_name, centroid, captured_at)
            self.next_track_id += 1
            camera_tracks.append(track)
            return track.track_id


class AppState:
    def __init__(self, base_dir: Path, args: argparse.Namespace) -> None:
        self.base_dir = base_dir
        self.csv_path = base_dir / args.csv
        self.model_path = base_dir / args.model
        self.train_script_path = base_dir / TRAIN_SCRIPT
        self.db = Database(base_dir / args.db)
        self.storage_root = base_dir / STORAGE_DIR
        self.all_snapshots_dir = self.storage_root / ALL_SNAPSHOTS_DIR
        self.detected_snapshots_dir = self.storage_root / DETECTED_SNAPSHOTS_DIR
        self.manual_sort_order_path = self.base_dir / MANUAL_SORT_ORDER_FILE
        self.nvr_channel_map_path = self.base_dir / NVR_CHANNEL_MAP_FILE
        self._nvr_channel_map_cache: dict[str, Any] = {}
        self._nvr_channel_map_mtime_ns: int | None = None
        self.update_restart_status_path = self.base_dir / UPDATE_RESTART_STATUS_FILE
        self.training_data_root = self.base_dir / MANUAL_LABELS_DIR
        self.manual_positive_dir = self.training_data_root / MANUAL_LABELS_POSITIVES_DIR
        self.manual_negative_dir = self.training_data_root / MANUAL_LABELS_NEGATIVES_DIR
        self.manual_training_output_dir = self.base_dir / MANUAL_TRAINING_OUTPUT_DIR
        self.door_reference_templates = load_door_reference_templates(self.base_dir)
        self.all_snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.detected_snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.manual_positive_dir.mkdir(parents=True, exist_ok=True)
        self.manual_negative_dir.mkdir(parents=True, exist_ok=True)
        self.manual_training_output_dir.mkdir(parents=True, exist_ok=True)
        self.tracker = SnapshotTracker()
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency 'ultralytics'. Install it before starting the NVR service."
            ) from exc
        self.model_lock = threading.Lock()
        self.retrain_lock = threading.Lock()
        self.retrain_running = False
        self.retrain_pending = False
        self.model = YOLO(str(self.model_path))
        self.confidence = args.conf
        self.max_workers = args.max_workers
        self.username = args.username
        self.password = args.password
        self.http_port = args.http_port
        self.stop_event = threading.Event()
        self.capture_event = threading.Event()
        self.state_lock = threading.Lock()
        self.last_cycle_started_at: str | None = None
        self.last_cycle_finished_at: str | None = None
        self.last_cycle_summary: dict[str, Any] = {}
        self.last_cleanup_summary: dict[str, Any] = {}
        self.last_system_action: dict[str, Any] = {}
        self.last_rescan_summary: dict[str, Any] = {}
        self.last_ac_watch_summary: dict[str, Any] = {}
        self.ac_watch_runtime: dict[str, dict[str, Any]] = {}
        self.door_alert_runtime: dict[str, Any] = {
            "state": "unknown",
            "alert_sent": False,
            "captured_at": None,
            "last_closed_at": None,
            "first_open_at": None,
            "recheck_after_at": None,
            "open_score": None,
            "closed_score": None,
        }
        self.pending_telegram_video_request: dict[str, Any] | None = None
        self.restart_command: list[str] = []
        self.server: ThreadingHTTPServer | None = None
        self.cameras = self._load_cameras()
        self._ensure_defaults(args.period_seconds)
        self._promote_restart_status_after_startup()

    def _ensure_defaults(self, default_period: int) -> None:
        config = self.db.get_config()
        if "period_seconds" not in config:
            self.db.set_config("period_seconds", str(default_period))
        if "webhook_url" not in config:
            self.db.set_config("webhook_url", "")
        if "telegram_bot_token" not in config:
            self.db.set_config("telegram_bot_token", os.environ.get("TELEGRAM_BOT_TOKEN", ""))
        if "telegram_chat_id" not in config:
            self.db.set_config("telegram_chat_id", os.environ.get("TELEGRAM_CHAT_ID", ""))
        if "telegram_update_offset" not in config:
            self.db.set_config("telegram_update_offset", "0")
        if "ac_watch_config_json" not in config:
            self.db.set_config("ac_watch_config_json", "{}")
        if "manual_sort_order_json" not in config:
            self.db.set_config(
                "manual_sort_order_json",
                json.dumps(
                    {
                        "all": [],
                        "detected": [],
                        "preferred_camera_order": default_camera_order(self.cameras),
                    }
                ),
            )
        if "exclusion_zones_json" not in config:
            self.db.set_config("exclusion_zones_json", "{}")
        if "camera_ntp_server" not in config:
            self.db.set_config("camera_ntp_server", DEFAULT_NTP_SERVER)
        if "puddle_alert_state_json" not in config:
            self.db.set_config("puddle_alert_state_json", "{}")
        if not self.manual_sort_order_path.exists():
            self._write_manual_sort_order_file(
                {
                    "all": [],
                    "detected": [],
                    "preferred_camera_order": default_camera_order(self.cameras),
                }
            )

    def _load_cameras(self) -> list[str]:
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Camera CSV not found: {self.csv_path}. Create it locally from cctv_list.example.csv."
            )
        with self.csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if "ip" not in (reader.fieldnames or []):
                raise ValueError(f"CSV file {self.csv_path} must include an 'ip' column")
            cameras = [(row.get("ip") or "").strip() for row in reader]
        return [camera for camera in cameras if camera]

    def get_period_seconds(self) -> int:
        value = self.db.get_config().get("period_seconds", str(DEFAULT_PERIOD_SECONDS))
        try:
            return max(1, int(value))
        except ValueError:
            return DEFAULT_PERIOD_SECONDS

    def load_nvr_channel_map(self) -> dict[str, Any]:
        if not self.nvr_channel_map_path.exists():
            self._nvr_channel_map_cache = {}
            self._nvr_channel_map_mtime_ns = None
            return {}
        try:
            stat = self.nvr_channel_map_path.stat()
        except OSError:
            self._nvr_channel_map_cache = {}
            self._nvr_channel_map_mtime_ns = None
            return {}
        mtime_ns = int(stat.st_mtime_ns)
        if self._nvr_channel_map_mtime_ns == mtime_ns:
            return self._nvr_channel_map_cache
        try:
            data = json.loads(self.nvr_channel_map_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._nvr_channel_map_cache = {}
            self._nvr_channel_map_mtime_ns = mtime_ns
            return {}
        normalized = data if isinstance(data, dict) else {}
        self._nvr_channel_map_cache = normalized
        self._nvr_channel_map_mtime_ns = mtime_ns
        return normalized

    def resolve_playback_target(self, camera_ip: str) -> tuple[str, int, dict[str, Any] | None]:
        normalized_camera_ip = normalize_camera_reference(camera_ip) or camera_ip
        mapping = self.load_nvr_channel_map()
        candidates: list[tuple[int, str, int, dict[str, Any]]] = []
        for nvr_ip, nvr_data in mapping.items():
            if not isinstance(nvr_data, dict):
                continue
            channels = nvr_data.get("channels")
            if not isinstance(channels, dict):
                continue
            for channel_text, channel_data in channels.items():
                if not isinstance(channel_data, dict):
                    continue
                mapped_camera_ip = normalize_camera_reference(str(channel_data.get("camera_ip", "")).strip())
                mapped_camera_number = str(channel_data.get("camera_number", "")).strip()
                if normalized_camera_ip != mapped_camera_ip and normalized_camera_ip != normalize_camera_reference(mapped_camera_number):
                    continue
                try:
                    channel_number = int(channel_text)
                except (TypeError, ValueError):
                    continue
                metadata = {
                    "nvr_ip": nvr_ip,
                    "channel": channel_number,
                    "camera_ip": mapped_camera_ip or normalized_camera_ip,
                    "camera_number": mapped_camera_number,
                    "nvr_number": nvr_data.get("nvr_number"),
                    "notes": channel_data.get("notes"),
                    "preferred_for_playback": bool(channel_data.get("preferred_for_playback")),
                }
                priority = 1 if metadata["preferred_for_playback"] else 0
                candidates.append((priority, nvr_ip, channel_number, metadata))
        if candidates:
            candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
            _, selected_nvr_ip, selected_channel_number, selected_metadata = candidates[0]
            return selected_nvr_ip, selected_channel_number, selected_metadata
        return normalized_camera_ip, 1, None

    def set_period_seconds(self, value: int) -> int:
        value = max(1, int(value))
        self.db.set_config("period_seconds", str(value))
        return value

    def get_webhook_url(self) -> str:
        return self.db.get_config().get("webhook_url", "").strip()

    def set_webhook_url(self, value: str) -> str:
        self.db.set_config("webhook_url", value.strip())
        return value.strip()

    def get_telegram_bot_token(self) -> str:
        return self.db.get_config().get("telegram_bot_token", "").strip()

    def set_telegram_bot_token(self, value: str) -> str:
        self.db.set_config("telegram_bot_token", value.strip())
        return value.strip()

    def get_telegram_chat_id(self) -> str:
        return self.db.get_config().get("telegram_chat_id", "").strip()

    def set_telegram_chat_id(self, value: str) -> str:
        self.db.set_config("telegram_chat_id", value.strip())
        return value.strip()

    def telegram_is_configured(self) -> bool:
        return bool(self.get_telegram_bot_token() and self.get_telegram_chat_id())

    def get_sensibo_token(self) -> str:
        return os.environ.get("SENSIBO_TOKEN", "").strip()

    def sensibo_is_configured(self) -> bool:
        return bool(self.get_sensibo_token())

    def get_roboflow_api_key(self) -> str:
        return os.environ.get("ROBOFLOW_API_KEY", "").strip()

    def get_puddle_project_id(self) -> str:
        return os.environ.get("ROBOFLOW_PUDDLE_PROJECT_ID", ROBOFLOW_PUDDLE_PROJECT_ID).strip()

    def get_puddle_model_version(self) -> str:
        return os.environ.get("ROBOFLOW_PUDDLE_MODEL_VERSION", ROBOFLOW_PUDDLE_MODEL_VERSION).strip()

    def puddle_inference_is_configured(self) -> bool:
        return bool(self.get_roboflow_api_key() and self.get_puddle_project_id() and self.get_puddle_model_version())

    def get_telegram_update_offset(self) -> int:
        value = self.db.get_config().get("telegram_update_offset", "0").strip()
        try:
            return max(0, int(value))
        except ValueError:
            return 0

    def set_telegram_update_offset(self, value: int) -> int:
        value = max(0, int(value))
        self.db.set_config("telegram_update_offset", str(value))
        return value

    def get_camera_ntp_server(self) -> str:
        return self.db.get_config().get("camera_ntp_server", DEFAULT_NTP_SERVER).strip() or DEFAULT_NTP_SERVER

    def set_camera_ntp_server(self, value: str) -> str:
        cleaned = value.strip() or DEFAULT_NTP_SERVER
        self.db.set_config("camera_ntp_server", cleaned)
        return cleaned

    def get_ac_watch_config(self) -> dict[str, dict[str, Any]]:
        raw = self.db.get_config().get("ac_watch_config_json", "{}")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        if not isinstance(data, dict):
            return {}
        normalized: dict[str, dict[str, Any]] = {}
        for key, value in data.items():
            if not isinstance(value, dict):
                continue
            if "camera_ips" in value or "sensibo_pod_ids" in value:
                normalized[key] = {
                    "enabled": bool(value.get("enabled")),
                    "camera_ips": [str(item).strip() for item in value.get("camera_ips", []) if str(item).strip()],
                    "sensibo_pod_ids": [str(item).strip() for item in value.get("sensibo_pod_ids", []) if str(item).strip()],
                    "vacancy_seconds": max(30, int(value.get("vacancy_seconds", DEFAULT_AC_VACANCY_SECONDS))),
                }
            else:
                # Backward compatibility for old per-camera config entries.
                normalized[f"Room {key}"] = {
                    "enabled": bool(value.get("enabled")),
                    "camera_ips": [str(key).strip()],
                    "sensibo_pod_ids": [str(value.get("sensibo_pod_id", "")).strip()] if str(value.get("sensibo_pod_id", "")).strip() else [],
                    "vacancy_seconds": max(30, int(value.get("vacancy_seconds", DEFAULT_AC_VACANCY_SECONDS))),
                }
        return normalized

    def get_puddle_alert_state(self) -> dict[str, dict[str, Any]]:
        raw = self.db.get_config().get("puddle_alert_state_json", "{}")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        if not isinstance(data, dict):
            return {}
        normalized: dict[str, dict[str, Any]] = {}
        for camera_ip, value in data.items():
            if not isinstance(value, dict):
                continue
            normalized[str(camera_ip).strip()] = {
                "silenced": bool(value.get("silenced")),
                "detected_at": str(value.get("detected_at", "")).strip(),
                "detection_id": int(value.get("detection_id", 0) or 0),
            }
        return normalized

    def set_puddle_alert_state(self, state_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        self.db.set_config("puddle_alert_state_json", json.dumps(state_map))
        return state_map

    def mark_puddle_alert_silenced(self, camera_ip: str, detected_at: str, detection_id: int) -> dict[str, dict[str, Any]]:
        state_map = self.get_puddle_alert_state()
        state_map[camera_ip] = {
            "silenced": True,
            "detected_at": detected_at,
            "detection_id": int(detection_id),
        }
        return self.set_puddle_alert_state(state_map)

    def clear_puddle_alert_silence(self, camera_ip: str | None = None) -> dict[str, dict[str, Any]]:
        state_map = self.get_puddle_alert_state()
        if camera_ip:
            state_map.pop(camera_ip, None)
        else:
            state_map = {}
        return self.set_puddle_alert_state(state_map)

    def set_ac_watch_config(self, config: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        self.db.set_config("ac_watch_config_json", json.dumps(config))
        return config

    def get_manual_sort_order(self) -> dict[str, Any]:
        file_data = self._load_manual_sort_order_file()
        db_raw = self.db.get_config().get("manual_sort_order_json", "{}")
        try:
            db_data = json.loads(db_raw)
        except json.JSONDecodeError:
            db_data = {}
        if not isinstance(file_data, dict):
            file_data = {}
        if not isinstance(db_data, dict):
            db_data = {}
        data = file_data if file_data else db_data
        normalized: dict[str, Any] = {
            "all": [],
            "detected": [],
            "preferred_camera_order": default_camera_order(self.cameras),
        }
        if isinstance(data.get("all"), list):
            normalized["all"] = [int(item) for item in data.get("all", []) if str(item).isdigit()]
        if isinstance(data.get("detected"), list):
            normalized["detected"] = [int(item) for item in data.get("detected", []) if str(item).isdigit()]
        if isinstance(data.get("preferred_camera_order"), list):
            preferred = [str(item).strip() for item in data.get("preferred_camera_order", []) if str(item).strip()]
            if preferred:
                normalized["preferred_camera_order"] = preferred
        if normalized and file_data != normalized:
            self._write_manual_sort_order_file(normalized)
        if normalized and db_data != normalized:
            self.db.set_config("manual_sort_order_json", json.dumps(normalized))
        return normalized

    def set_manual_sort_order_for_view(self, view_name: str, ids: list[int]) -> dict[str, Any]:
        data = self.get_manual_sort_order()
        data[view_name] = ids
        self.db.set_config("manual_sort_order_json", json.dumps(data))
        self._write_manual_sort_order_file(data)
        return data

    def _load_manual_sort_order_file(self) -> dict[str, Any]:
        if not self.manual_sort_order_path.exists():
            return {}
        try:
            return json.loads(self.manual_sort_order_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_manual_sort_order_file(self, data: dict[str, Any]) -> None:
        try:
            self.manual_sort_order_path.write_text(
                json.dumps(data, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except OSError:
            pass

    def get_exclusion_zones(self) -> dict[str, list[dict[str, Any]]]:
        raw = self.db.get_config().get("exclusion_zones_json", "{}")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        if not isinstance(data, dict):
            return {}
        normalized: dict[str, list[dict[str, Any]]] = {}
        for camera_ip, zones in data.items():
            if not isinstance(zones, list):
                continue
            clean_zones: list[dict[str, Any]] = []
            for zone in zones:
                if not isinstance(zone, dict):
                    continue
                try:
                    x = float(zone.get("x", 0.0))
                    y = float(zone.get("y", 0.0))
                    w = float(zone.get("w", 0.0))
                    h = float(zone.get("h", 0.0))
                except (TypeError, ValueError):
                    continue
                labels = zone.get("labels", ["person"])
                if isinstance(labels, str):
                    labels = [labels]
                if x < 0 or y < 0 or w <= 0 or h <= 0:
                    continue
                clean_zones.append(
                    {
                        "x": min(1.0, x),
                        "y": min(1.0, y),
                        "w": min(1.0, w),
                        "h": min(1.0, h),
                        "labels": [str(label).strip() for label in labels if str(label).strip()],
                        "name": str(zone.get("name", "")).strip(),
                    }
                )
            normalized[str(camera_ip).strip()] = clean_zones
        return normalized

    def set_exclusion_zones(self, config: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
        self.db.set_config("exclusion_zones_json", json.dumps(config))
        return config

    def update_camera_exclusion_zones(self, camera_ip: str, zones: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        camera_ip = camera_ip.strip()
        if not camera_ip:
            raise ValueError("Camera IP is required")
        config = self.get_exclusion_zones()
        config[camera_ip] = zones
        return self.set_exclusion_zones(config)
    def update_ac_watch_room(
        self,
        room_name: str,
        *,
        enabled: bool,
        camera_ips: list[str] | None = None,
        sensibo_pod_ids: list[str] | None = None,
        vacancy_seconds: int = DEFAULT_AC_VACANCY_SECONDS,
    ) -> dict[str, dict[str, Any]]:
        room_name = room_name.strip()
        if not room_name:
            raise ValueError("Room name is required")
        config = self.get_ac_watch_config()
        config[room_name] = {
            "enabled": bool(enabled),
            "camera_ips": [item.strip() for item in (camera_ips or []) if item.strip()],
            "sensibo_pod_ids": [item.strip() for item in (sensibo_pod_ids or []) if item.strip()],
            "vacancy_seconds": max(30, int(vacancy_seconds)),
        }
        return self.set_ac_watch_config(config)

    def find_ac_watch_rooms_for_camera(self, camera_ip: str) -> list[tuple[str, dict[str, Any]]]:
        matches: list[tuple[str, dict[str, Any]]] = []
        for room_name, config in self.get_ac_watch_config().items():
            if camera_ip in config.get("camera_ips", []):
                matches.append((room_name, config))
        return matches

    def status(self) -> dict[str, Any]:
        disk = shutil.disk_usage(self.base_dir)
        with self.state_lock:
            with self.retrain_lock:
                retrain_queue = {
                    "running": self.retrain_running,
                    "pending": self.retrain_pending,
                    "positive_dir": str(self.manual_positive_dir),
                    "negative_dir": str(self.manual_negative_dir),
                    "output_dir": str(self.manual_training_output_dir),
                    "model_path": str(self.model_path),
                }
            return {
                "cameras": len(self.cameras),
                "period_seconds": self.get_period_seconds(),
                "webhook_url": self.get_webhook_url(),
                "telegram_bot_token_configured": bool(self.get_telegram_bot_token()),
                "telegram_chat_id": self.get_telegram_chat_id(),
                "telegram_enabled": self.telegram_is_configured(),
                "sensibo_enabled": self.sensibo_is_configured(),
                "puddle_inference_enabled": self.puddle_inference_is_configured(),
                "ac_watch_config": self.get_ac_watch_config(),
                "camera_ntp_server": self.get_camera_ntp_server(),
                "puddle_alert_state": self.get_puddle_alert_state(),
                "manual_sort_order": self.get_manual_sort_order(),
                "last_cycle_started_at": self.last_cycle_started_at,
                "last_cycle_finished_at": self.last_cycle_finished_at,
                "last_cycle_summary": self.last_cycle_summary,
                "last_cleanup_summary": self.last_cleanup_summary,
                "last_system_action": self.last_system_action,
                "last_rescan_summary": self.last_rescan_summary,
                "last_ac_watch_summary": self.last_ac_watch_summary,
                "door_alert_runtime": self.door_alert_runtime,
                "retrain_queue": retrain_queue,
                "update_restart_status": self.read_update_restart_status(),
                "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            }

    def request_capture_now(self) -> None:
        self.capture_event.set()

    def clear_oldest_stored_days(self, days_to_clear: int = 3) -> dict[str, Any]:
        target_days = self.db.oldest_capture_days(limit=max(1, days_to_clear))
        if not target_days:
            result = {
                "action": "clear_oldest_stored_days",
                "status": "noop",
                "days_requested": max(1, days_to_clear),
                "days_cleared": 0,
                "days": [],
                "snapshots_deleted": 0,
                "detections_deleted": 0,
                "files_deleted": 0,
                "missing_files": 0,
                "at": utc_now_iso(),
                "message": "No stored snapshot/detection days found.",
            }
            with self.state_lock:
                self.last_system_action = result
            return result

        snapshot_rows: list[sqlite3.Row] = []
        detection_rows: list[sqlite3.Row] = []
        for day in target_days:
            snapshot_rows.extend(self.db.snapshots_for_day(day))
            detection_rows.extend(self.db.detections_for_day(day))

        files_deleted = 0
        missing_files = 0
        for row in snapshot_rows:
            image_path = Path(row["image_path"]) if row["image_path"] else None
            if image_path is None:
                continue
            if image_path.exists():
                try:
                    image_path.unlink()
                    files_deleted += 1
                except OSError:
                    pass
            else:
                missing_files += 1
        for row in detection_rows:
            for key in ("annotated_path", "original_path"):
                file_path = Path(row[key]) if row[key] else None
                if file_path is None:
                    continue
                if file_path.exists():
                    try:
                        file_path.unlink()
                        files_deleted += 1
                    except OSError:
                        pass
                else:
                    missing_files += 1

        snapshots_deleted = 0
        detections_deleted = 0
        for day in target_days:
            day_snapshots_deleted, day_detections_deleted = self.db.delete_day(day)
            snapshots_deleted += day_snapshots_deleted
            detections_deleted += day_detections_deleted

        result = {
            "action": "clear_oldest_stored_days",
            "status": "success",
            "days_requested": max(1, days_to_clear),
            "days_cleared": len(target_days),
            "days": target_days,
            "snapshots_deleted": snapshots_deleted,
            "detections_deleted": detections_deleted,
            "files_deleted": files_deleted,
            "missing_files": missing_files,
            "at": utc_now_iso(),
            "message": f"Cleared oldest {len(target_days)} day(s): {', '.join(target_days)}",
        }
        with self.state_lock:
            self.last_system_action = result
        return result

    def read_update_restart_status(self) -> dict[str, Any]:
        if not self.update_restart_status_path.exists():
            return {}
        try:
            payload = json.loads(self.update_restart_status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def write_update_restart_status(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.update_restart_status_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return payload

    def _promote_restart_status_after_startup(self) -> None:
        payload = self.read_update_restart_status()
        if payload.get("action") != "update_restart":
            return
        if payload.get("status") not in {"scheduled", "restarting"}:
            return
        updated = {
            **payload,
            "status": "success",
            "restarted_at": utc_now_iso(),
            "message": "Pulled latest changes from GitHub and restarted successfully.",
        }
        self.write_update_restart_status(updated)
        self.last_system_action = updated

    def manual_label_image_path(self, snapshot_id: int, suffix: str) -> Path:
        return self.manual_positive_dir / f"snapshot_{snapshot_id}{suffix}"

    def load_manual_snapshot_labels(self, snapshot_id: int) -> list[dict[str, Any]]:
        label_path = self.manual_label_image_path(snapshot_id, ".txt")
        if not label_path.exists():
            return []
        labels: list[dict[str, Any]] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5 or not parts[0].isdigit():
                continue
            class_id = int(parts[0])
            if not 0 <= class_id < len(MANUAL_TRAINING_CLASS_NAMES):
                continue
            try:
                x_center, y_center, width, height = [float(value) for value in parts[1:]]
            except ValueError:
                continue
            labels.append(
                {
                    "class_name": MANUAL_TRAINING_CLASS_NAMES[class_id],
                    "x_center": x_center,
                    "y_center": y_center,
                    "width": width,
                    "height": height,
                }
            )
        return labels

    def save_manual_labels_for_snapshot(self, snapshot_id: int, labels: list[dict[str, Any]]) -> dict[str, Any]:
        snapshot_row = self.db.get_snapshot(snapshot_id)
        if snapshot_row is None:
            raise ValueError(f"Snapshot {snapshot_id} not found")
        image_bytes = read_image_payload(snapshot_row["image_path"], None)
        if image_bytes is None:
            raise ValueError("Snapshot image file is no longer available")
        normalized_labels: list[dict[str, Any]] = []
        label_lines: list[str] = []
        for item in labels:
            class_name = str(item.get("class_name", "")).strip().lower()
            if class_name not in MANUAL_TRAINING_CLASS_NAMES:
                raise ValueError(f"Unsupported class name: {class_name}")
            try:
                x_center = float(item.get("x_center"))
                y_center = float(item.get("y_center"))
                width = float(item.get("width"))
                height = float(item.get("height"))
            except (TypeError, ValueError):
                raise ValueError("Each label must include numeric x_center, y_center, width, and height")
            for value_name, value in {
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
            }.items():
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{value_name} must be between 0 and 1")
            if width <= 0.0 or height <= 0.0:
                raise ValueError("width and height must be greater than 0")
            class_id = MANUAL_TRAINING_CLASS_NAMES.index(class_name)
            label_lines.append(yolo_label_line(class_id, x_center, y_center, width, height))
            normalized_labels.append(
                {
                    "class_name": class_name,
                    "x_center": x_center,
                    "y_center": y_center,
                    "width": width,
                    "height": height,
                }
            )
        if normalized_labels:
            image_path = self.manual_label_image_path(snapshot_id, ".jpg")
            label_path = self.manual_label_image_path(snapshot_id, ".txt")
            save_gallery_image(image_path, image_bytes, write_thumbnail=False)
            label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            negative_image_path = self.manual_negative_dir / f"snapshot_{snapshot_id}.jpg"
            negative_label_path = self.manual_negative_dir / f"snapshot_{snapshot_id}.txt"
            negative_image_path.unlink(missing_ok=True)
            make_thumbnail_path(negative_image_path).unlink(missing_ok=True)
            negative_label_path.unlink(missing_ok=True)
        else:
            image_path = self.manual_negative_dir / f"snapshot_{snapshot_id}.jpg"
            label_path = self.manual_negative_dir / f"snapshot_{snapshot_id}.txt"
            save_gallery_image(image_path, image_bytes, write_thumbnail=False)
            label_path.write_text("", encoding="utf-8")
            positive_image_path = self.manual_label_image_path(snapshot_id, ".jpg")
            positive_label_path = self.manual_label_image_path(snapshot_id, ".txt")
            positive_image_path.unlink(missing_ok=True)
            make_thumbnail_path(positive_image_path).unlink(missing_ok=True)
            positive_label_path.unlink(missing_ok=True)
        self.schedule_manual_retrain()
        return {
            "snapshot_id": snapshot_id,
            "image_path": str(image_path),
            "label_path": str(label_path),
            "labels_saved": len(normalized_labels),
            "classes": sorted({item["class_name"] for item in normalized_labels}),
        }

    def mark_snapshot_as_false_detection(self, detection_id: int) -> dict[str, Any]:
        detection_row = self.db.get_detection(detection_id)
        if detection_row is None:
            raise ValueError(f"Detection {detection_id} not found")
        snapshot_id = int(detection_row["snapshot_id"] or 0)
        if snapshot_id <= 0:
            raise ValueError("This detection is not linked to a snapshot")
        snapshot_row = self.db.get_snapshot(snapshot_id)
        if snapshot_row is None:
            raise ValueError(f"Snapshot {snapshot_id} not found")
        image_bytes = read_image_payload(snapshot_row["image_path"], None)
        if image_bytes is None:
            raise ValueError("Snapshot image file is no longer available")
        negative_image_path = self.manual_negative_dir / f"snapshot_{snapshot_id}.jpg"
        negative_label_path = self.manual_negative_dir / f"snapshot_{snapshot_id}.txt"
        save_gallery_image(negative_image_path, image_bytes, write_thumbnail=False)
        negative_label_path.write_text("", encoding="utf-8")
        self.db.update_snapshot_detection_status(snapshot_id, 0, "[]")
        self.db.delete_detections_for_capture(
            snapshot_row["camera_ip"],
            snapshot_row["captured_at"],
            snapshot_id=snapshot_id,
        )
        positive_image_path = self.manual_label_image_path(snapshot_id, ".jpg")
        positive_label_path = self.manual_label_image_path(snapshot_id, ".txt")
        positive_image_path.unlink(missing_ok=True)
        make_thumbnail_path(positive_image_path).unlink(missing_ok=True)
        positive_label_path.unlink(missing_ok=True)
        self.schedule_manual_retrain()
        return {
            "detection_id": detection_id,
            "snapshot_id": snapshot_id,
            "negative_image_path": str(negative_image_path),
            "negative_label_path": str(negative_label_path),
            "camera_ip": snapshot_row["camera_ip"],
            "captured_at": snapshot_row["captured_at"],
        }

    def schedule_manual_retrain(self) -> None:
        with self.retrain_lock:
            if self.retrain_running:
                self.retrain_pending = True
                return
            self.retrain_running = True
            self.retrain_pending = False
        threading.Thread(target=self._manual_retrain_worker, daemon=True).start()

    def _manual_retrain_worker(self) -> None:
        while True:
            started_at = utc_now_iso()
            with self.state_lock:
                self.last_system_action = {
                    "action": "manual_retrain",
                    "status": "running",
                    "started_at": started_at,
                    "positive_dir": str(self.manual_positive_dir),
                }
            try:
                if not self.train_script_path.exists():
                    raise FileNotFoundError(f"Training script not found: {self.train_script_path}")
                command = [
                    sys.executable,
                    str(self.train_script_path),
                    "--positive-dir",
                    str(self.manual_positive_dir),
                    "--negative-dir",
                    str(self.manual_negative_dir),
                    "--output-dir",
                    str(self.manual_training_output_dir),
                    "--base-model",
                    str(self.model_path),
                    "--class-names",
                    ",".join(MANUAL_TRAINING_CLASS_NAMES),
                    "--epochs",
                    str(MANUAL_TRAINING_EPOCHS),
                    "--batch",
                    str(MANUAL_TRAINING_BATCH),
                    "--workers",
                    str(MANUAL_TRAINING_WORKERS),
                ]
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    cwd=str(self.base_dir),
                    timeout=60 * 60,
                )
                if result.returncode != 0:
                    raise RuntimeError((result.stderr or result.stdout or "training failed").strip()[:4000])
                best_path = self.manual_training_output_dir / "runs" / "custom_yolo26n" / "weights" / "best.pt"
                if not best_path.exists():
                    raise FileNotFoundError(f"Trained weights not found: {best_path}")
                shutil.copy2(best_path, self.model_path)
                from ultralytics import YOLO  # type: ignore
                with self.model_lock:
                    self.model = YOLO(str(self.model_path))
                with self.state_lock:
                    self.last_system_action = {
                        "action": "manual_retrain",
                        "status": "completed",
                        "started_at": started_at,
                        "finished_at": utc_now_iso(),
                        "model_path": str(self.model_path),
                        "best_path": str(best_path),
                    }
            except Exception as exc:
                with self.state_lock:
                    self.last_system_action = {
                        "action": "manual_retrain",
                        "status": "error",
                        "started_at": started_at,
                        "finished_at": utc_now_iso(),
                        "message": str(exc)[:4000],
                    }
            with self.retrain_lock:
                if self.retrain_pending:
                    self.retrain_pending = False
                    continue
                self.retrain_running = False
                break

    def reload_cameras(self) -> list[str]:
        cameras = self._load_cameras()
        with self.state_lock:
            self.cameras = cameras
        return cameras


def make_snapshot_filename(camera_ip: str, captured_at: str, suffix: str = ".jpg") -> str:
    safe_ip = camera_ip.replace(":", "_").replace(".", "-")
    safe_time = captured_at.replace(":", "").replace("-", "").replace("T", "_").replace("Z", "")
    return f"{safe_time}_{safe_ip}{suffix}"


def capture_day_folder(captured_at: str) -> str:
    return captured_at[:10]


def camera_storage_folder(camera_ip: str) -> str:
    return camera_ip.replace(":", "_").replace(".", "-")


def snapshot_storage_path(base_dir: Path, camera_ip: str, captured_at: str, suffix: str = ".jpg") -> Path:
    return (
        base_dir
        / capture_day_folder(captured_at)
        / camera_storage_folder(camera_ip)
        / make_snapshot_filename(camera_ip, captured_at, suffix=suffix)
    )


def powershell_single_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def is_private_ipv4(value: str) -> bool:
    try:
        parsed = ip_address(value)
    except ValueError:
        return False
    return parsed.version == 4 and parsed.is_private


def save_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def make_thumbnail_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_thumb.jpg")


def read_image_payload(path_value: str | None, fallback_blob: bytes | None) -> bytes | None:
    if path_value:
        path = Path(path_value)
        if path.exists():
            return path.read_bytes()
    return fallback_blob


def read_detection_annotated_payload(row: sqlite3.Row) -> bytes | None:
    return read_image_payload(row["annotated_path"], row["annotated_image"])


@contextmanager
def quiet_native_stderr():
    with JPEG_STDERR_LOCK:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        stderr_fd = None
        saved_fd = None
        try:
            stderr_fd = sys.stderr.fileno()
            saved_fd = os.dup(stderr_fd)
            os.dup2(devnull_fd, stderr_fd)
            yield
        finally:
            if saved_fd is not None and stderr_fd is not None:
                os.dup2(saved_fd, stderr_fd)
                os.close(saved_fd)
            os.close(devnull_fd)


def decode_jpeg_quietly(image_bytes: bytes):
    with quiet_native_stderr():
        return cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)


def encode_jpeg_bytes(
    image_array: np.ndarray,
    *,
    quality: int,
    progressive: bool,
) -> bytes | None:
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    if hasattr(cv2, "IMWRITE_JPEG_PROGRESSIVE"):
        params.extend([int(cv2.IMWRITE_JPEG_PROGRESSIVE), 1 if progressive else 0])
    ok, encoded = cv2.imencode(".jpg", image_array, params)
    return encoded.tobytes() if ok else None


def build_jpeg_derivative(
    image_bytes: bytes,
    *,
    max_dimension: int | None = None,
    quality: int = PROGRESSIVE_JPEG_QUALITY,
    progressive: bool = True,
) -> bytes | None:
    image_array = decode_jpeg_quietly(image_bytes)
    if image_array is None:
        return None
    if max_dimension:
        height, width = image_array.shape[:2]
        largest = max(height, width)
        if largest > max_dimension:
            scale = max_dimension / float(largest)
            image_array = cv2.resize(
                image_array,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
    return encode_jpeg_bytes(image_array, quality=quality, progressive=progressive)


def sanitize_jpeg_bytes(image_bytes: bytes) -> bytes | None:
    return build_jpeg_derivative(
        image_bytes,
        quality=PROGRESSIVE_JPEG_QUALITY,
        progressive=True,
    )


def save_gallery_image(path: Path, payload: bytes, *, write_thumbnail: bool = True) -> bytes:
    progressive_payload = build_jpeg_derivative(
        payload,
        quality=PROGRESSIVE_JPEG_QUALITY,
        progressive=True,
    ) or payload
    save_bytes(path, progressive_payload)
    if write_thumbnail:
        thumbnail_payload = build_jpeg_derivative(
            progressive_payload,
            max_dimension=THUMBNAIL_MAX_DIMENSION,
            quality=THUMBNAIL_JPEG_QUALITY,
            progressive=True,
        )
        if thumbnail_payload:
            save_bytes(make_thumbnail_path(path), thumbnail_payload)
    else:
        make_thumbnail_path(path).unlink(missing_ok=True)
    return progressive_payload


def read_image_variant(path_value: str | None, fallback_blob: bytes | None, *, thumbnail: bool = False) -> bytes | None:
    if not thumbnail:
        return read_image_payload(path_value, fallback_blob)
    if path_value:
        source_path = Path(path_value)
        thumb_path = make_thumbnail_path(source_path)
        if thumb_path.exists():
            return thumb_path.read_bytes()
        source_payload = read_image_payload(path_value, fallback_blob)
        if source_payload is None:
            return None
        thumbnail_payload = build_jpeg_derivative(
            source_payload,
            max_dimension=THUMBNAIL_MAX_DIMENSION,
            quality=THUMBNAIL_JPEG_QUALITY,
            progressive=True,
        )
        if thumbnail_payload:
            save_bytes(thumb_path, thumbnail_payload)
            return thumbnail_payload
        return source_payload
    if fallback_blob is None:
        return None
    return build_jpeg_derivative(
        fallback_blob,
        max_dimension=THUMBNAIL_MAX_DIMENSION,
        quality=THUMBNAIL_JPEG_QUALITY,
        progressive=True,
    ) or fallback_blob


def migrate_storage_layout(state: AppState, *, dry_run: bool = False) -> dict[str, int]:
    moved_files = 0
    skipped_rows = 0
    snapshot_updates: list[tuple[str, int]] = []
    detection_updates: list[tuple[str | None, str | None, int]] = []

    for row in state.db.list_snapshot_paths():
        current_path_value = row["image_path"]
        if not current_path_value:
            skipped_rows += 1
            continue
        current_path = Path(current_path_value)
        target_path = snapshot_storage_path(state.all_snapshots_dir, row["camera_ip"], row["captured_at"])
        if str(current_path) != str(target_path):
            if current_path.exists():
                if not dry_run:
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(current_path), str(target_path))
                    current_thumb = make_thumbnail_path(current_path)
                    if current_thumb.exists():
                        shutil.move(str(current_thumb), str(make_thumbnail_path(target_path)))
                moved_files += 1
            snapshot_updates.append((str(target_path), int(row["id"])))

    for row in state.db.list_detection_paths():
        updates_needed = False
        next_original_path = row["original_path"]
        next_annotated_path = row["annotated_path"]

        original_path_value = row["original_path"]
        if original_path_value:
            current_original_path = Path(original_path_value)
            target_original_path = snapshot_storage_path(state.all_snapshots_dir, row["camera_ip"], row["captured_at"])
            if str(current_original_path) != str(target_original_path):
                if current_original_path.exists():
                    if not dry_run:
                        target_original_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(current_original_path), str(target_original_path))
                        current_thumb = make_thumbnail_path(current_original_path)
                        if current_thumb.exists():
                            shutil.move(str(current_thumb), str(make_thumbnail_path(target_original_path)))
                    moved_files += 1
                next_original_path = str(target_original_path)
                updates_needed = True

        annotated_path_value = row["annotated_path"]
        if annotated_path_value:
            current_annotated_path = Path(annotated_path_value)
            target_annotated_path = (
                state.detected_snapshots_dir
                / capture_day_folder(row["captured_at"])
                / camera_storage_folder(row["camera_ip"])
                / current_annotated_path.name
            )
            if str(current_annotated_path) != str(target_annotated_path):
                if current_annotated_path.exists():
                    if not dry_run:
                        target_annotated_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(current_annotated_path), str(target_annotated_path))
                        current_thumb = make_thumbnail_path(current_annotated_path)
                        if current_thumb.exists():
                            shutil.move(str(current_thumb), str(make_thumbnail_path(target_annotated_path)))
                    moved_files += 1
                next_annotated_path = str(target_annotated_path)
                updates_needed = True

        if updates_needed:
            detection_updates.append((next_original_path, next_annotated_path, int(row["id"])))

    if not dry_run:
        state.db.update_snapshot_paths(snapshot_updates)
        state.db.update_detection_paths(detection_updates)

    return {
        "snapshot_rows_updated": len(snapshot_updates),
        "detection_rows_updated": len(detection_updates),
        "files_moved": moved_files,
        "rows_skipped": skipped_rows,
    }


def yolo_label_line(class_id: int, x_center: float, y_center: float, width: float, height: float) -> str:
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def has_person_detection(detections: list[dict[str, Any]]) -> bool:
    return any(det.get("class_name") == "person" for det in detections)


def has_dog_detection(detections: list[dict[str, Any]]) -> bool:
    return any(det.get("class_name") == "dog" for det in detections)


def is_runaway_dog_candidate(detections: list[dict[str, Any]]) -> bool:
    return has_dog_detection(detections) and not has_person_detection(detections)


def person_detected_in_bottom_right_quadrant(detections: list[dict[str, Any]]) -> bool:
    for det in detections:
        if det.get("class_name") != "person":
            continue
        center_x = float(det.get("center_x", 0.0))
        center_y = float(det.get("center_y", 0.0))
        if center_x >= GYM_EXIT_ZONE_MIN_X_RATIO and center_y >= GYM_EXIT_ZONE_MIN_Y_RATIO:
            return True
    return False


def apply_manual_order(rows: list[sqlite3.Row], ordered_ids: list[int]) -> list[sqlite3.Row]:
    if not ordered_ids:
        return rows
    order_index = {item_id: index for index, item_id in enumerate(ordered_ids)}
    return sorted(
        rows,
        key=lambda row: (
            0 if int(row["id"]) in order_index else 1,
            order_index.get(int(row["id"]), 10**9),
            row["captured_at"],
        ),
    )


def build_slider_histories(
    state: AppState,
    *,
    view_mode: str,
    slider_date_value: str | None,
    slider_slot: str | None = None,
    camera_ip: str | None,
    display_cameras: list[str],
    puddle_alert_state: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    camera_histories: dict[str, list[dict[str, Any]]] = {camera: [] for camera in display_cameras}
    if not slider_date_value or not display_cameras:
        return camera_histories
    day_start_utc, day_end_utc = day_bounds_utc(slider_date_value)
    slot_duration_seconds: int | None = None
    if slider_slot:
        slot_hours = {
            "late_night": (0, 4),
            "early_morning": (4, 8),
            "morning": (8, 12),
            "midday": (12, 16),
            "evening": (16, 20),
            "night": (20, 24),
        }.get(slider_slot)
        if slot_hours is not None:
            day_start_dt = datetime.strptime(slider_date_value, "%Y-%m-%d").replace(tzinfo=DISPLAY_TIMEZONE)
            slot_start_local = day_start_dt.replace(hour=slot_hours[0], minute=0, second=0, microsecond=0)
            slot_end_local = day_start_dt.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(hours=slot_hours[1])
            slot_duration_seconds = max(0, int((slot_end_local - slot_start_local).total_seconds()))
            day_start_utc = slot_start_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            day_end_utc = slot_end_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    page_size = 1000
    max_rows = SLIDER_HISTORY_MAX_ROWS_DETECTED if view_mode == "detected" else SLIDER_HISTORY_MAX_ROWS_ALL
    if view_mode == "all" and slot_duration_seconds:
        # Ensure slot histories cover the full slot window even with many cameras.
        period_seconds = max(1, state.get_period_seconds())
        estimated_rows = len(display_cameras) * int(math.ceil(slot_duration_seconds / period_seconds))
        slot_rows_budget = int(estimated_rows * 1.25) + 500
        max_rows = max(max_rows, min(200000, slot_rows_budget))
    offset = 0
    while offset < max_rows:
        if view_mode == "detected":
            page = state.db.list_detections(
                camera_ip=camera_ip,
                captured_at_start=day_start_utc,
                captured_at_end=day_end_utc,
                offset=offset,
                limit=page_size,
            )
        else:
            page = state.db.list_snapshots(
                camera_ip=camera_ip,
                captured_at_start=day_start_utc,
                captured_at_end=day_end_utc,
                offset=offset,
                limit=page_size,
            )
        if not page:
            break
        for row in page:
            if row["camera_ip"] not in camera_histories:
                continue
            if view_mode == "detected":
                details = json.loads(row["detections_json"])
                labels = ", ".join(json.loads(row["labels_json"])) or "none"
                summary = ", ".join(
                    f"{item['class_name']} #{item['track_id']} ({item['confidence']:.2f})"
                    for item in details
                ) or "none"
                pooping_alert = any(item.get("class_name") == "dog" and item.get("pooping_likely") for item in details)
                has_person = any(item.get("class_name") == "person" for item in details)
                puddle_alert = any(item.get("class_name") == PUDDLE_CLASS_NAME for item in details)
                puddle_state = puddle_alert_state.get(row["camera_ip"], {}) if puddle_alert else {}
                if puddle_alert:
                    telegram_status = "silenced" if puddle_state.get("silenced") else (row["telegram_sent_at"] or "eligible")
                else:
                    telegram_status = row["telegram_sent_at"] or ("requires 4-frame confirm" if pooping_alert else "blocked: no trigger")
                camera_histories[row["camera_ip"]].append(
                    {
                        "id": int(row["id"]),
                        "captured_at": row["captured_at"],
                        "display_captured_at": format_display_timestamp(row["captured_at"]),
                        "img_src": f"/image/detection/{row['id']}?kind=annotated&thumb=1",
                        "open_href": f"/image/detection/{row['id']}?kind=annotated",
                        "original_href": f"/image/detection/{row['id']}?kind=original",
                        "labels": labels,
                        "summary": summary,
                        "webhook": row["sent_at"] or "not sent",
                        "pooping": "yes" if pooping_alert else "no",
                        "telegram": telegram_status,
                        "has_person": has_person,
                        "clip_href": f"/video/detection/{row['id']}" if has_person else "",
                        "annotate_href": f"/image/snapshot/{int(row['snapshot_id'])}" if int(row["snapshot_id"] or 0) > 0 else "",
                    }
                )
            else:
                labels = ", ".join(json.loads(row["labels_json"])) or "none"
                camera_histories[row["camera_ip"]].append(
                    {
                        "id": int(row["id"]),
                        "captured_at": row["captured_at"],
                        "display_captured_at": format_display_timestamp(row["captured_at"]),
                        "img_src": f"/image/snapshot/{row['id']}?thumb=1",
                        "open_href": f"/image/snapshot/{row['id']}",
                        "labels": labels,
                        "detection_count": int(row["detection_count"]),
                        "file_size_kb": round(row["file_size"] / 1024, 1),
                    }
                )
        if len(page) < page_size:
            break
        offset += page_size
    for entries in camera_histories.values():
        entries.sort(key=lambda item: item["captured_at"])
    return camera_histories
def cleanup_old_snapshots_if_needed(state: AppState) -> None:
    disk = shutil.disk_usage(state.base_dir)
    minimum_free_bytes = max(int(MIN_FREE_DISK_GB * (1024 ** 3)), int(disk.total * MIN_FREE_DISK_RATIO))
    minimum_free_gb = round(minimum_free_bytes / (1024 ** 3), 2)
    if disk.free >= minimum_free_bytes:
        with state.state_lock:
            state.last_cleanup_summary = {
                "deleted_snapshots": 0,
                "deleted_files": 0,
                "freed_bytes": 0,
                "target_free_gb": minimum_free_gb,
                "free_gb_after": round(disk.free / (1024 ** 3), 2),
            }
        return

    deleted_snapshots = 0
    deleted_files = 0
    freed_bytes = 0

    while True:
        disk = shutil.disk_usage(state.base_dir)
        if disk.free >= minimum_free_bytes:
            break

        oldest_rows = state.db.oldest_snapshots(limit=10)
        if not oldest_rows:
            break

        for snapshot_row in oldest_rows:
            files_to_delete: set[Path] = set()
            image_path = Path(snapshot_row["image_path"])
            if image_path.exists():
                files_to_delete.add(image_path)
            thumb_path = make_thumbnail_path(image_path)
            if thumb_path.exists():
                files_to_delete.add(thumb_path)
            for det_row in state.db.detections_for_snapshot(int(snapshot_row["id"])):
                for candidate in (det_row["annotated_path"], det_row["original_path"]):
                    if candidate:
                        path = Path(candidate)
                        if path.exists():
                            files_to_delete.add(path)
                        thumb_path = make_thumbnail_path(path)
                        if thumb_path.exists():
                            files_to_delete.add(thumb_path)
            for path in files_to_delete:
                try:
                    size = path.stat().st_size
                except FileNotFoundError:
                    size = 0
                path.unlink(missing_ok=True)
                freed_bytes += size
                deleted_files += 1
            state.db.delete_snapshot(int(snapshot_row["id"]))
            deleted_snapshots += 1

            disk = shutil.disk_usage(state.base_dir)
            if disk.free >= minimum_free_bytes:
                break

    final_disk = shutil.disk_usage(state.base_dir)
    with state.state_lock:
        state.last_cleanup_summary = {
            "deleted_snapshots": deleted_snapshots,
            "deleted_files": deleted_files,
            "freed_bytes": freed_bytes,
            "target_free_gb": minimum_free_gb,
            "free_gb_after": round(final_disk.free / (1024 ** 3), 2),
        }


def looks_like_jpeg(payload: bytes) -> bool:
    return payload[:3] == b"\xff\xd8\xff"


def fetch_snapshot(camera_ip: str, state: AppState) -> bytes | None:
    scheme = "https" if USE_HTTPS else "http"
    for snapshot_path in SNAPSHOT_PATHS:
        url = f"{scheme}://{camera_ip}:{PORT}{snapshot_path}"
        command = [
            "curl",
            "--silent",
            "--show-error",
            "--location",
            "--digest",
            "--user",
            f"{state.username}:{state.password}",
            "--connect-timeout",
            str(CONNECT_TIMEOUT),
            "--max-time",
            str(MAX_TIME),
            url,
        ]
        if USE_HTTPS:
            command.insert(-1, "--insecure")
        result = subprocess.run(command, capture_output=True)
        if result.returncode == 0 and looks_like_jpeg(result.stdout):
            return result.stdout
    return None


def has_open_port(ip: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def iter_rescan_candidates(existing_ips: list[str]) -> list[str]:
    prefixes: set[str] = set()
    for ip in existing_ips:
        if not is_private_ipv4(ip):
            continue
        parts = ip.split(".")
        if len(parts) == 4:
            prefixes.add(".".join(parts[:3]))
    candidates = []
    for prefix in sorted(prefixes):
        for host in range(1, 255):
            candidates.append(f"{prefix}.{host}")
    return candidates


def merge_discovered_cameras(csv_path: Path, new_ips: list[str]) -> int:
    rows: list[dict[str, str]] = []
    fieldnames = ["ip", "assessment", "ports", "vendors"]
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
            rows = list(reader)
    existing = {(row.get("ip") or "").strip() for row in rows}
    added = 0
    for ip in new_ips:
        if ip in existing:
            continue
        row = {name: "" for name in fieldnames}
        row["ip"] = ip
        if "assessment" in row:
            row["assessment"] = "DISCOVERED"
        if "ports" in row:
            row["ports"] = "80,37777"
        rows.append(row)
        existing.add(ip)
        added += 1
    if added:
        rows.sort(key=lambda item: tuple(int(part) for part in (item.get("ip") or "999.999.999.999").split(".")))
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return added


def schedule_rescan_nvrs(state: AppState) -> None:
    threading.Thread(target=rescan_nvrs_worker, args=(state,), daemon=True).start()


def rescan_nvrs_worker(state: AppState) -> None:
    started_at = utc_now_iso()
    with state.state_lock:
        current_ips = list(state.cameras)
        state.last_system_action = {
            "action": "rescan_nvr",
            "status": "running",
            "started_at": started_at,
            "message": "Scanning local subnets inferred from current cameras.",
        }

    candidates = iter_rescan_candidates(current_ips)
    existing_set = set(current_ips)
    discovered: list[str] = []
    scanned = 0

    with ThreadPoolExecutor(max_workers=64) as executor:
        futures = {executor.submit(has_open_port, ip, 37777): ip for ip in candidates if ip not in existing_set}
        for future in as_completed(futures):
            ip = futures[future]
            scanned += 1
            try:
                port_open = future.result()
            except Exception:
                port_open = False
            if not port_open:
                continue
            if has_open_port(ip, 80, timeout=0.5):
                discovered.append(ip)

    discovered = sorted(set(discovered), key=lambda item: tuple(int(part) for part in item.split(".")))
    added = merge_discovered_cameras(state.csv_path, discovered)
    reloaded = state.reload_cameras()
    finished_at = utc_now_iso()
    summary = {
        "started_at": started_at,
        "finished_at": finished_at,
        "candidate_ips": len(candidates),
        "scanned_new_ips": scanned,
        "discovered_ips": discovered,
        "new_rows_added": added,
        "total_cameras": len(reloaded),
    }
    with state.state_lock:
        state.last_rescan_summary = summary
        state.last_system_action = {
            "action": "rescan_nvr",
            "status": "completed",
            "started_at": started_at,
            "finished_at": finished_at,
            "message": f"Rescan finished. Added {added} new NVR candidate(s).",
        }


def dog_pooping_heuristic(
    class_name: str,
    confidence: float,
    box: list[int],
    image_shape: tuple[int, int, int],
) -> bool:
    if class_name != "dog" or confidence < DOG_POOP_CONFIDENCE_MIN:
        return False
    x1, y1, x2, y2 = box
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    image_height = max(1, image_shape[0])
    bottom_ratio = y2 / image_height
    width_height_ratio = width / height
    return (
        width_height_ratio >= DOG_POOP_MIN_WIDTH_HEIGHT_RATIO
        and bottom_ratio >= DOG_POOP_MIN_BOTTOM_RATIO
    )


def detection_is_excluded(
    state: AppState,
    camera_ip: str,
    class_name: str,
    box: list[int],
    image_shape: tuple[int, int, int],
) -> bool:
    zones = state.get_exclusion_zones().get(camera_ip, [])
    if not zones:
        return False
    image_height = max(1, image_shape[0])
    image_width = max(1, image_shape[1])
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / image_width
    cy = ((y1 + y2) / 2.0) / image_height
    for zone in zones:
        labels = zone.get("labels", [])
        if labels and class_name not in labels:
            continue
        zx = float(zone.get("x", 0.0))
        zy = float(zone.get("y", 0.0))
        zw = float(zone.get("w", 0.0))
        zh = float(zone.get("h", 0.0))
        if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
            return True
    return False


def image_mean_brightness(image_bytes: bytes) -> float | None:
    image_array = decode_jpeg_quietly(image_bytes)
    if image_array is None:
        return None
    grayscale = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    return float(np.mean(grayscale))


def room_lights_are_off(snapshot_map: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, float]]:
    brightness: dict[str, float] = {}
    if not snapshot_map:
        return False, brightness
    for camera_ip, snapshot_info in snapshot_map.items():
        image_bytes = snapshot_info.get("image_bytes")
        if not isinstance(image_bytes, (bytes, bytearray)):
            return False, {}
        mean_brightness = image_mean_brightness(bytes(image_bytes))
        if mean_brightness is None:
            return False, {}
        brightness[camera_ip] = round(mean_brightness, 2)
    return all(value <= LIGHTS_OFF_MEAN_BRIGHTNESS_THRESHOLD for value in brightness.values()), brightness


def extract_door_roi(image_array: np.ndarray) -> np.ndarray | None:
    if image_array is None or image_array.ndim < 2:
        return None
    height, width = image_array.shape[:2]
    x1 = max(0, min(width, DOOR_ROI_X))
    y1 = max(0, min(height, DOOR_ROI_Y))
    x2 = max(x1, min(width, DOOR_ROI_X + DOOR_ROI_WIDTH))
    y2 = max(y1, min(height, DOOR_ROI_Y + DOOR_ROI_HEIGHT))
    if x2 <= x1 or y2 <= y1:
        return None
    return image_array[y1:y2, x1:x2].copy()


def normalize_door_roi(image_array: np.ndarray) -> np.ndarray | None:
    roi = extract_door_roi(image_array)
    if roi is None or roi.size == 0:
        return None
    grayscale = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(grayscale, (3, 3), 0)


def load_door_reference_templates(base_dir: Path) -> dict[str, np.ndarray]:
    templates: dict[str, np.ndarray] = {}
    for label, filename in (("closed", DOOR_CLOSED_SAMPLE_FILE), ("open", DOOR_OPEN_SAMPLE_FILE)):
        path = base_dir / filename
        if not path.exists():
            continue
        file_bytes = path.read_bytes()
        image_array = decode_jpeg_quietly(file_bytes)
        if image_array is None:
            continue
        normalized_roi = normalize_door_roi(image_array)
        if normalized_roi is not None:
            templates[label] = normalized_roi
    return templates


def detect_door_state(state: AppState, image_bytes: bytes) -> dict[str, Any]:
    image_array = decode_jpeg_quietly(image_bytes)
    if image_array is None:
        return {"state": "unknown", "reason": "decode_failed"}
    current_roi = normalize_door_roi(image_array)
    if current_roi is None:
        return {"state": "unknown", "reason": "roi_missing"}
    templates = state.door_reference_templates
    if "open" not in templates or "closed" not in templates:
        return {"state": "unknown", "reason": "reference_missing"}
    resized_open = cv2.resize(templates["open"], (current_roi.shape[1], current_roi.shape[0]))
    resized_closed = cv2.resize(templates["closed"], (current_roi.shape[1], current_roi.shape[0]))
    open_score = float(np.mean(np.abs(current_roi.astype(np.float32) - resized_open.astype(np.float32))))
    closed_score = float(np.mean(np.abs(current_roi.astype(np.float32) - resized_closed.astype(np.float32))))
    score_delta = abs(open_score - closed_score)
    if score_delta < DOOR_STATE_MIN_SCORE_DELTA:
        resolved_state = "unknown"
    else:
        resolved_state = "open" if open_score < closed_score else "closed"
    return {
        "state": resolved_state,
        "open_score": round(open_score, 3),
        "closed_score": round(closed_score, 3),
        "score_delta": round(score_delta, 3),
    }


def normalize_puddle_class_name(raw_name: str) -> str | None:
    lowered = raw_name.strip().lower()
    if lowered in PUDDLE_MODEL_LABEL_ALIASES:
        return PUDDLE_CLASS_NAME
    return None


def roboflow_puddle_detections(state: AppState, image_bytes: bytes) -> list[dict[str, Any]]:
    if not state.puddle_inference_is_configured():
        return []
    project_id = state.get_puddle_project_id()
    model_version = state.get_puddle_model_version()
    api_key = state.get_roboflow_api_key()
    confidence_percent = max(1, min(100, int(round(PUDDLE_CONFIDENCE_THRESHOLD * 100))))
    endpoint = (
        f"https://detect.roboflow.com/{urllib.parse.quote(project_id)}/{urllib.parse.quote(model_version)}"
        f"?api_key={urllib.parse.quote(api_key)}"
        f"&confidence={confidence_percent}"
        f"&classes=puddle"
        f"&format=json"
    )
    request = urllib.request.Request(
        endpoint,
        data=base64.b64encode(image_bytes),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    predictions = payload.get("predictions", [])
    if not isinstance(predictions, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in predictions:
        if not isinstance(item, dict):
            continue
        class_name = normalize_puddle_class_name(str(item.get("class", "")))
        if class_name is None:
            continue
        try:
            x_center = float(item.get("x", 0.0))
            y_center = float(item.get("y", 0.0))
            width = float(item.get("width", 0.0))
            height = float(item.get("height", 0.0))
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            continue
        if width <= 0 or height <= 0:
            continue
        normalized.append(
            {
                "class_name": class_name,
                "confidence": confidence,
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
            }
        )
    return normalized


def annotate_and_extract(
    state: AppState,
    camera_ip: str,
    captured_at: str,
    image_bytes: bytes,
) -> tuple[list[dict[str, Any]] | None, bytes | None]:
    sanitized_bytes = sanitize_jpeg_bytes(image_bytes)
    if sanitized_bytes is None:
        return None, None
    image_array = decode_jpeg_quietly(sanitized_bytes)
    if image_array is None:
        return None, None
    inference_device = preferred_yolo_device()

    with state.model_lock:
        predict_kwargs = {
            "source": image_array,
            "conf": state.confidence,
            "imgsz": 640,
            "verbose": False,
        }
        if inference_device:
            predict_kwargs["device"] = inference_device
        results = state.model.predict(**predict_kwargs)
    if not results:
        return [], sanitized_bytes

    result = results[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return [], sanitized_bytes

    timestamp = parse_timestamp(captured_at)
    detections: list[dict[str, Any]] = []
    all_labels: set[str] = set()

    for box, conf, cls_id in zip(
        boxes.xyxy.cpu().numpy(),
        boxes.conf.cpu().numpy(),
        boxes.cls.cpu().numpy().astype(int),
    ):
        class_name = result.names.get(int(cls_id), str(cls_id))
        all_labels.add(class_name)
        if class_name not in TARGET_CLASSES:
            continue
        x1, y1, x2, y2 = map(int, box.tolist())
        if x2 <= x1 or y2 <= y1:
            continue
        candidate_box = [x1, y1, x2, y2]
        if detection_is_excluded(state, camera_ip, class_name, candidate_box, image_array.shape):
            continue
        centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        track_id = state.tracker.assign(camera_ip, class_name, centroid, timestamp)
        pooping_likely = dog_pooping_heuristic(class_name, float(conf), candidate_box, image_array.shape)
        detections.append(
            {
                "class_name": class_name,
                "confidence": float(conf),
                "track_id": track_id,
                "box": candidate_box,
                "pooping_likely": pooping_likely,
            }
        )

    for puddle_item in roboflow_puddle_detections(state, sanitized_bytes):
        half_width = puddle_item["width"] / 2.0
        half_height = puddle_item["height"] / 2.0
        x1 = int(round(puddle_item["x_center"] - half_width))
        y1 = int(round(puddle_item["y_center"] - half_height))
        x2 = int(round(puddle_item["x_center"] + half_width))
        y2 = int(round(puddle_item["y_center"] + half_height))
        x1 = max(0, min(image_array.shape[1] - 1, x1))
        y1 = max(0, min(image_array.shape[0] - 1, y1))
        x2 = max(0, min(image_array.shape[1], x2))
        y2 = max(0, min(image_array.shape[0], y2))
        if x2 <= x1 or y2 <= y1:
            continue
        candidate_box = [x1, y1, x2, y2]
        if detection_is_excluded(state, camera_ip, PUDDLE_CLASS_NAME, candidate_box, image_array.shape):
            continue
        centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        track_id = state.tracker.assign(camera_ip, PUDDLE_CLASS_NAME, centroid, timestamp)
        detections.append(
            {
                "class_name": PUDDLE_CLASS_NAME,
                "confidence": float(puddle_item["confidence"]),
                "track_id": track_id,
                "box": candidate_box,
                "pooping_likely": False,
            }
        )

    if not detections or not all_labels.issubset(TARGET_CLASSES):
        return [], sanitized_bytes

    annotated = image_array.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        class_name = det["class_name"]
        if class_name == "person":
            color = (0, 200, 0)
        elif class_name == PUDDLE_CLASS_NAME:
            color = (255, 170, 0)
        else:
            color = (20, 140, 255)
        action_suffix = " poop?" if det.get("pooping_likely") else ""
        label = f"{class_name} #{det['track_id']} {det['confidence']:.2f}{action_suffix}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(annotated, (x1, top), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    ok, encoded = cv2.imencode(".jpg", annotated)
    return detections, encoded.tobytes() if ok else sanitized_bytes


def send_detection_to_webhook(state: AppState, detection_id: int) -> dict[str, Any]:
    webhook_url = state.get_webhook_url()
    if not webhook_url:
        raise ValueError("Webhook URL is not configured")
    row = state.db.get_detection(detection_id)
    if row is None:
        raise ValueError(f"Detection {detection_id} not found")
    annotated_payload = read_image_payload(row["annotated_path"], row["annotated_image"])
    original_payload = read_image_payload(row["original_path"], row["original_image"])
    if annotated_payload is None or original_payload is None:
        raise ValueError("Detection image files are no longer available")

    payload = {
        "id": row["id"],
        "camera_ip": row["camera_ip"],
        "captured_at": row["captured_at"],
        "labels": json.loads(row["labels_json"]),
        "detections": json.loads(row["detections_json"]),
        "annotated_image_base64": base64.b64encode(annotated_payload).decode("ascii"),
        "original_image_base64": base64.b64encode(original_payload).decode("ascii"),
    }
    request = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        body = response.read().decode("utf-8", errors="replace")
    state.db.mark_sent(detection_id)
    return {
        "status": "sent",
        "detection_id": detection_id,
        "webhook_url": webhook_url,
        "response": body[:1000],
    }


def sensibo_get_json(path: str, params: dict[str, Any], token: str) -> dict[str, Any]:
    merged = {"apiKey": token, **params}
    url = f"https://home.sensibo.com/api/v2{path}?{urllib.parse.urlencode(merged)}"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def sensibo_patch_json(path: str, params: dict[str, Any], payload: dict[str, Any], token: str) -> dict[str, Any]:
    merged = {"apiKey": token, **params}
    url = f"https://home.sensibo.com/api/v2{path}?{urllib.parse.urlencode(merged)}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="PATCH",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def sensibo_list_pods(state: AppState) -> list[dict[str, Any]]:
    token = state.get_sensibo_token()
    if not token:
        raise ValueError("SENSIBO_TOKEN is not configured")
    payload = sensibo_get_json("/users/me/pods", {"fields": "id,room,name"}, token)
    result = payload.get("result", [])
    pods: list[dict[str, Any]] = []
    for item in result:
        pods.append(
            {
                "id": str(item.get("id", "")),
                "name": str(item.get("room", {}).get("name") or item.get("name") or item.get("id") or ""),
            }
        )
    return [pod for pod in pods if pod["id"]]


def sensibo_is_ac_on(state: AppState, pod_id: str) -> bool:
    token = state.get_sensibo_token()
    if not token:
        raise ValueError("SENSIBO_TOKEN is not configured")
    payload = sensibo_get_json(f"/pods/{pod_id}/acStates", {"limit": 1, "fields": "status,reason,acState"}, token)
    result = payload.get("result", [])
    if not result:
        return False
    item = result[0]
    ac_state = item.get("acState", {}) if isinstance(item, dict) else {}
    on_value = ac_state.get("on")
    return bool(on_value)


def sensibo_any_ac_on(state: AppState, pod_ids: list[str]) -> tuple[bool, list[str]]:
    active: list[str] = []
    for pod_id in pod_ids:
        try:
            if sensibo_is_ac_on(state, pod_id):
                active.append(pod_id)
        except Exception:
            continue
    return bool(active), active


def sensibo_set_ac_on(state: AppState, pod_id: str, on_value: bool) -> dict[str, Any]:
    token = state.get_sensibo_token()
    if not token:
        raise ValueError("SENSIBO_TOKEN is not configured")
    return sensibo_patch_json(f"/pods/{pod_id}/acStates/on", {}, {"newValue": on_value}, token)


def telegram_api_url(state: AppState, method: str) -> str:
    token = state.get_telegram_bot_token()
    if not token:
        raise ValueError("Telegram bot token is not configured")
    return f"https://api.telegram.org/bot{token}/{method}"


def telegram_command_definitions() -> list[dict[str, str]]:
    return [
        {"command": "start", "description": "Show command help"},
        {"command": "help", "description": "Show command help"},
        {"command": "status", "description": "Show service status"},
        {"command": "latest", "description": "Send latest retrieved photo"},
        {"command": "list_cameras", "description": "Send latest photo for every camera"},
        {"command": "video", "description": "Send a live 10 second camera video"},
        {"command": "debug", "description": "Probe NVR playback channels in a range"},
        {"command": "detected", "description": "Send latest detected photo"},
        {"command": "last_detected", "description": "Send latest detected photo, optional camera"},
        {"command": "rerun_recognition", "description": "Rerun detection on a snapshot id"},
        {"command": "rerun_detect", "description": "Rerun detection for a camera from a time"},
        {"command": "poop", "description": "Send latest poop heuristic match"},
        {"command": "dog", "description": "Send latest dog-only detection"},
        {"command": "gym", "description": "Send gym camera feeds"},
        {"command": "last_person_in_gym", "description": "Send last person detected in gym"},
        {"command": "last_person_in_function_room", "description": "Send last person detected in function room"},
        {"command": "function_room", "description": "Send function room feeds"},
        {"command": "games_room", "description": "Send games room feeds"},
        {"command": "football_field", "description": "Send football field feeds"},
        {"command": "pool", "description": "Send pool camera feeds"},
        {"command": "b2", "description": "Send B2 camera feeds"},
        {"command": "guardhouse", "description": "Send guardhouse feeds"},
        {"command": "ac_control", "description": "Control configured AC rooms"},
        {"command": "status_ac", "description": "Show configured AC room status"},
        {"command": "puddle_silenced", "description": "List silenced puddle cameras"},
        {"command": "puddle_clear", "description": "Clear puddle alert silence"},
        {"command": "enable_door_left_open", "description": "Enable basement door-left-open detection"},
        {"command": "disable_door_left_open", "description": "Disable basement door-left-open detection"},
    ]


def telegram_set_my_commands(state: AppState) -> dict[str, Any]:
    request = urllib.request.Request(
        telegram_api_url(state, "setMyCommands"),
        data=json.dumps({"commands": telegram_command_definitions()}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        body = response.read().decode("utf-8", errors="replace")
    return {"status": "sent", "response": body[:1000]}


def send_telegram_text(state: AppState, text: str) -> dict[str, Any]:
    chat_id = state.get_telegram_chat_id()
    if not chat_id:
        raise ValueError("Telegram chat id is not configured")
    request = urllib.request.Request(
        telegram_api_url(state, "sendMessage"),
        data=json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        body = response.read().decode("utf-8", errors="replace")
    return {"status": "sent", "response": body[:1000]}


def send_telegram_photo_bytes(
    state: AppState,
    photo_bytes: bytes,
    caption: str,
    filename: str = "snapshot.jpg",
) -> dict[str, Any]:
    boundary = f"----CodexTelegram{int(datetime.utcnow().timestamp() * 1000)}"
    body = b"\r\n".join(
        [
            f"--{boundary}".encode("utf-8"),
            b'Content-Disposition: form-data; name="chat_id"',
            b"",
            state.get_telegram_chat_id().encode("utf-8"),
            f"--{boundary}".encode("utf-8"),
            b'Content-Disposition: form-data; name="caption"',
            b"",
            caption.encode("utf-8"),
            f"--{boundary}".encode("utf-8"),
            f'Content-Disposition: form-data; name="photo"; filename="{filename}"'.encode("utf-8"),
            b"Content-Type: image/jpeg",
            b"",
            photo_bytes,
            f"--{boundary}--".encode("utf-8"),
            b"",
        ]
    )
    request = urllib.request.Request(
        telegram_api_url(state, "sendPhoto"),
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        response_body = response.read().decode("utf-8", errors="replace")
    return {"status": "sent", "response": response_body[:1000]}


def send_telegram_animation_bytes(
    state: AppState,
    animation_bytes: bytes,
    caption: str,
    filename: str = "poop-alert.gif",
) -> dict[str, Any]:
    boundary = f"----CodexTelegram{int(datetime.utcnow().timestamp() * 1000)}"
    body = b"\r\n".join(
        [
            f"--{boundary}".encode("utf-8"),
            b'Content-Disposition: form-data; name="chat_id"',
            b"",
            state.get_telegram_chat_id().encode("utf-8"),
            f"--{boundary}".encode("utf-8"),
            b'Content-Disposition: form-data; name="caption"',
            b"",
            caption.encode("utf-8"),
            f"--{boundary}".encode("utf-8"),
            f'Content-Disposition: form-data; name="animation"; filename="{filename}"'.encode("utf-8"),
            b"Content-Type: image/gif",
            b"",
            animation_bytes,
            f"--{boundary}--".encode("utf-8"),
            b"",
        ]
    )
    request = urllib.request.Request(
        telegram_api_url(state, "sendAnimation"),
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        response_body = response.read().decode("utf-8", errors="replace")
    return {"status": "sent", "response": response_body[:1000]}


def send_telegram_video_bytes(
    state: AppState,
    video_bytes: bytes,
    caption: str,
    filename: str = "camera.mp4",
) -> dict[str, Any]:
    boundary = f"----CodexTelegram{int(datetime.utcnow().timestamp() * 1000)}"
    body = b"\r\n".join(
        [
            f"--{boundary}".encode("utf-8"),
            b'Content-Disposition: form-data; name="chat_id"',
            b"",
            state.get_telegram_chat_id().encode("utf-8"),
            f"--{boundary}".encode("utf-8"),
            b'Content-Disposition: form-data; name="caption"',
            b"",
            caption.encode("utf-8"),
            f"--{boundary}".encode("utf-8"),
            f'Content-Disposition: form-data; name="video"; filename="{filename}"'.encode("utf-8"),
            b"Content-Type: video/mp4",
            b"",
            video_bytes,
            f"--{boundary}--".encode("utf-8"),
            b"",
        ]
    )
    request = urllib.request.Request(
        telegram_api_url(state, "sendVideo"),
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        response_body = response.read().decode("utf-8", errors="replace")
    return {"status": "sent", "response": response_body[:1000]}


def _decoded_frame_to_pil(image_bytes: bytes, target_size: tuple[int, int] | None = None) -> Image.Image | None:
    image_array = decode_jpeg_quietly(image_bytes)
    if image_array is None:
        return None
    if target_size and (image_array.shape[1], image_array.shape[0]) != target_size:
        image_array = cv2.resize(image_array, target_size, interpolation=cv2.INTER_AREA)
    rgb_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_array)


def build_animated_gif_bytes(frame_payloads: list[bytes], *, duration_ms: int = DOG_POOP_GIF_FRAME_DURATION_MS) -> bytes:
    if not frame_payloads:
        raise ValueError("No frames available for GIF generation")
    pil_frames: list[Image.Image] = []
    target_size: tuple[int, int] | None = None
    for payload in frame_payloads:
        frame = _decoded_frame_to_pil(payload, target_size=target_size)
        if frame is None:
            continue
        if target_size is None:
            target_size = frame.size
        pil_frames.append(frame)
    if not pil_frames:
        raise ValueError("Unable to decode GIF frames")
    output = io.BytesIO()
    pil_frames[0].save(
        output,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return output.getvalue()


def build_camera_rtsp_url(state: AppState, camera_ip: str) -> str:
    return RTSP_URL_TEMPLATE.format(
        username=urllib.parse.quote(state.username, safe=""),
        password=urllib.parse.quote(state.password, safe=""),
        camera_ip=camera_ip,
        port=RTSP_PORT,
    )


def build_camera_playback_rtsp_url(
    state: AppState,
    camera_ip: str,
    *,
    channel: int = 1,
    start_at: datetime,
    end_at: datetime,
) -> str:
    start_text = start_at.astimezone(DISPLAY_TIMEZONE).strftime("%Y_%m_%d_%H_%M_%S")
    end_text = end_at.astimezone(DISPLAY_TIMEZONE).strftime("%Y_%m_%d_%H_%M_%S")
    return (
        f"rtsp://{urllib.parse.quote(state.username, safe='')}:{urllib.parse.quote(state.password, safe='')}"
        f"@{camera_ip}:{RTSP_PORT}/cam/playback?channel={int(channel)}&starttime={start_text}&endtime={end_text}"
    )


def capture_rtsp_clip_bytes(
    rtsp_url: str,
    *,
    duration_seconds: int = PERSON_CLIP_SECONDS,
) -> tuple[bytes, str]:
    temp_path = None
    try:
        handle = tempfile.NamedTemporaryFile(prefix="nvr_clip_", suffix=".mp4", delete=False)
        temp_path = handle.name
        handle.close()
        ffmpeg_command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-rtsp_transport",
            "tcp",
            "-i",
            rtsp_url,
            "-t",
            str(max(1, int(duration_seconds))),
            "-an",
            "-vf",
            f"fps={PERSON_CLIP_MAX_FPS}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            temp_path,
        ]
        result = subprocess.run(ffmpeg_command, capture_output=True, text=True, timeout=max(45, duration_seconds * 6))
        if result.returncode == 0 and Path(temp_path).exists() and Path(temp_path).stat().st_size > 0:
            return Path(temp_path).read_bytes(), "video/mp4"
        ffmpeg_error = (result.stderr or result.stdout or "").strip()
    except FileNotFoundError:
        ffmpeg_error = "ffmpeg is not installed"
    except subprocess.TimeoutExpired:
        ffmpeg_error = "ffmpeg timed out while reading RTSP stream"
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
    raise ValueError(f"Unable to open RTSP stream ({ffmpeg_error})")


def capture_live_camera_clip_bytes(
    state: AppState,
    camera_ip: str,
    *,
    duration_seconds: int = PERSON_CLIP_SECONDS,
) -> tuple[bytes, str]:
    return capture_rtsp_clip_bytes(
        build_camera_rtsp_url(state, camera_ip),
        duration_seconds=duration_seconds,
    )


def parse_video_request_timestamp(value: str) -> datetime | None:
    text = value.strip()
    if not text or text.lower() == "now":
        return datetime.now(DISPLAY_TIMEZONE)
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%H:%M:%S",
        "%H:%M",
    ]
    for fmt in formats:
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if fmt.startswith("%H"):
            now_local = datetime.now(DISPLAY_TIMEZONE)
            return now_local.replace(
                hour=parsed.hour,
                minute=parsed.minute,
                second=parsed.second,
                microsecond=0,
            )
        return parsed.replace(tzinfo=DISPLAY_TIMEZONE)
    return None


def parse_dashboard_datetime_local(value: str) -> datetime | None:
    text = value.strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        return parsed.replace(tzinfo=DISPLAY_TIMEZONE)
    return None


def parse_channel_range(value: str) -> tuple[int, int] | None:
    text = value.strip()
    if not text or ":" not in text:
        return None
    start_text, end_text = text.split(":", 1)
    if not start_text.strip().isdigit() or not end_text.strip().isdigit():
        return None
    start_channel = int(start_text.strip())
    end_channel = int(end_text.strip())
    if start_channel < 0 or end_channel < start_channel:
        return None
    return start_channel, end_channel


def parse_optional_video_duration(value: str) -> tuple[str, int]:
    text = value.strip()
    if not text:
        return "", PERSON_CLIP_SECONDS
    parts = text.rsplit(" ", 1)
    candidate = parts[-1].strip()
    if len(candidate) >= 3 and candidate.startswith("(") and candidate.endswith(")"):
        duration_text = candidate[1:-1].strip()
        if duration_text.isdigit():
            duration_seconds = max(1, min(MAX_VIDEO_CLIP_SECONDS, int(duration_text)))
            remaining = parts[0].strip() if len(parts) > 1 else ""
            return remaining, duration_seconds
    return text, PERSON_CLIP_SECONDS


def capture_camera_video_for_time(
    state: AppState,
    camera_ip: str,
    start_at: datetime,
    *,
    duration_seconds: int = PERSON_CLIP_SECONDS,
    explicit_channel: int | None = None,
) -> tuple[bytes, str, str, dict[str, Any] | None]:
    now_local = datetime.now(DISPLAY_TIMEZONE)
    playback_metadata: dict[str, Any] | None = None
    if start_at > now_local:
        wait_seconds = (start_at - now_local).total_seconds()
        if state.stop_event.wait(timeout=wait_seconds):
            raise ValueError("Video capture cancelled before scheduled start")
        video_bytes, content_type = capture_live_camera_clip_bytes(
            state,
            camera_ip,
            duration_seconds=duration_seconds,
        )
        return video_bytes, content_type, "live", None
    if abs((start_at - now_local).total_seconds()) <= 5:
        video_bytes, content_type = capture_live_camera_clip_bytes(
            state,
            camera_ip,
            duration_seconds=duration_seconds,
        )
        return video_bytes, content_type, "live", None
    end_at = start_at + timedelta(seconds=duration_seconds)
    playback_host, playback_channel, playback_metadata = state.resolve_playback_target(camera_ip)
    if explicit_channel is not None:
        playback_channel = explicit_channel
    playback_url = build_camera_playback_rtsp_url(
        state,
        playback_host,
        channel=playback_channel,
        start_at=start_at,
        end_at=end_at,
    )
    video_bytes, content_type = capture_rtsp_clip_bytes(
        playback_url,
        duration_seconds=duration_seconds,
    )
    return video_bytes, content_type, "playback", playback_metadata


def set_pending_telegram_video_request(state: AppState, camera_ip: str, duration_seconds: int = PERSON_CLIP_SECONDS) -> None:
    with state.state_lock:
        state.pending_telegram_video_request = {
            "camera_ip": camera_ip,
            "duration_seconds": max(1, min(MAX_VIDEO_CLIP_SECONDS, int(duration_seconds))),
            "requested_at": utc_now_iso(),
        }


def pop_pending_telegram_video_request(state: AppState) -> dict[str, Any] | None:
    with state.state_lock:
        pending = state.pending_telegram_video_request
        state.pending_telegram_video_request = None
        return pending


def peek_pending_telegram_video_request(state: AppState) -> dict[str, Any] | None:
    with state.state_lock:
        if state.pending_telegram_video_request is None:
            return None
        return dict(state.pending_telegram_video_request)


def telegram_video_worker(state: AppState, camera_ip: str, start_at: datetime, duration_seconds: int) -> None:
    try:
        video_bytes, _, source_label, playback_metadata = capture_camera_video_for_time(
            state,
            camera_ip,
            start_at,
            duration_seconds=duration_seconds,
        )
        caption = "\n".join(
            [
                "Camera video",
                f"Camera: {camera_ip}",
                f"Start: {start_at.strftime('%Y-%m-%d %H:%M:%S GMT+8')}",
                f"Duration: {duration_seconds} seconds",
                f"Source: {source_label}",
            ]
        )
        if source_label == "playback":
            if playback_metadata:
                caption += "\n" + f"Playback source: {playback_metadata['nvr_ip']} channel {playback_metadata['channel']}"
            else:
                caption += "\nPlayback source: direct camera playback"
        send_telegram_video_bytes(
            state,
            video_bytes,
            caption,
            filename=f"{camera_ip.replace('.', '-')}_{start_at.strftime('%Y%m%d_%H%M%S')}.mp4",
        )
    except Exception as exc:
        try:
            send_telegram_text(
                state,
                "\n".join(
                    [
                        "Camera video request failed",
                        f"Camera: {camera_ip}",
                        f"Start: {start_at.strftime('%Y-%m-%d %H:%M:%S GMT+8')}",
                        f"Error: {str(exc)[:500]}",
                    ]
                ),
            )
        except Exception:
            pass


def schedule_telegram_video_request(
    state: AppState,
    camera_ip: str,
    start_at: datetime,
    duration_seconds: int = PERSON_CLIP_SECONDS,
) -> None:
    threading.Thread(
        target=telegram_video_worker,
        args=(state, camera_ip, start_at, max(1, min(MAX_VIDEO_CLIP_SECONDS, int(duration_seconds)))),
        daemon=True,
    ).start()


def telegram_debug_playback_worker(
    state: AppState,
    nvr_ip: str,
    channel_start: int,
    channel_end: int,
    start_at: datetime,
) -> None:
    end_at = start_at + timedelta(seconds=PERSON_CLIP_SECONDS)
    successful_channels: list[int] = []
    failed_channels: list[int] = []
    for channel in range(channel_start, channel_end + 1):
        try:
            playback_url = build_camera_playback_rtsp_url(
                state,
                nvr_ip,
                channel=channel,
                start_at=start_at,
                end_at=end_at,
            )
            video_bytes, _ = capture_rtsp_clip_bytes(
                playback_url,
                duration_seconds=PERSON_CLIP_SECONDS,
            )
            successful_channels.append(channel)
            send_telegram_video_bytes(
                state,
                video_bytes,
                "\n".join(
                    [
                        "Playback debug clip",
                        f"NVR: {nvr_ip}",
                        f"Channel: {channel}",
                        f"Start: {start_at.strftime('%Y-%m-%d %H:%M:%S GMT+8')}",
                        f"Duration: {PERSON_CLIP_SECONDS} seconds",
                    ]
                ),
                filename=f"{nvr_ip.replace('.', '-')}_ch{channel}_{start_at.strftime('%Y%m%d_%H%M%S')}.mp4",
            )
        except Exception:
            failed_channels.append(channel)
    summary_lines = [
        "Playback debug summary",
        f"NVR: {nvr_ip}",
        f"Channel range: {channel_start}:{channel_end}",
        f"Start: {start_at.strftime('%Y-%m-%d %H:%M:%S GMT+8')}",
        f"Successful channels: {', '.join(str(item) for item in successful_channels) if successful_channels else 'none'}",
        f"Unsuccessful channels: {', '.join(str(item) for item in failed_channels) if failed_channels else 'none'}",
    ]
    send_telegram_text(state, "\n".join(summary_lines))


def schedule_telegram_debug_playback_request(
    state: AppState,
    nvr_ip: str,
    channel_start: int,
    channel_end: int,
    start_at: datetime,
) -> None:
    threading.Thread(
        target=telegram_debug_playback_worker,
        args=(state, nvr_ip, channel_start, channel_end, start_at),
        daemon=True,
    ).start()


def collect_dog_pooping_gif_frames(
    state: AppState,
    camera_ip: str,
    initial_frame_bytes: bytes,
) -> list[bytes]:
    frames = [initial_frame_bytes]
    for _ in range(max(0, DOG_POOP_GIF_FRAME_COUNT - 1)):
        if state.stop_event.wait(timeout=DOG_POOP_GIF_FRAME_DELAY_SECONDS):
            break
        followup_bytes = fetch_snapshot(camera_ip, state)
        if not followup_bytes:
            continue
        followup_at = utc_now_iso()
        _, annotated_followup = annotate_and_extract(state, camera_ip, followup_at, followup_bytes)
        frames.append(annotated_followup or followup_bytes)
    return frames


def has_dog_pooping_detection(detections: list[dict[str, Any]]) -> bool:
    return any(item.get("class_name") == "dog" and item.get("pooping_likely") for item in detections)


def confirm_dog_pooping_sequence(
    state: AppState,
    camera_ip: str,
    initial_frame_bytes: bytes,
) -> tuple[bool, list[bytes], dict[str, Any]]:
    frames = [initial_frame_bytes]
    followups: list[dict[str, Any]] = []
    required_followups = max(0, DOG_POOP_CONFIRMATION_FRAMES - 1)
    for attempt in range(1, DOG_POOP_GIF_FRAME_COUNT):
        if state.stop_event.wait(timeout=DOG_POOP_GIF_FRAME_DELAY_SECONDS):
            break
        followup_bytes = fetch_snapshot(camera_ip, state)
        if not followup_bytes:
            followups.append({"attempt": attempt, "status": "fetch_failed"})
            if attempt <= required_followups:
                return False, frames, {"reason": "fetch_failed", "followups": followups}
            continue
        followup_at = utc_now_iso()
        detections, annotated_followup = annotate_and_extract(state, camera_ip, followup_at, followup_bytes)
        if detections is None:
            followups.append({"attempt": attempt, "status": "detect_failed", "captured_at": followup_at})
            if attempt <= required_followups:
                return False, frames, {"reason": "detect_failed", "followups": followups}
            continue
        poop_visible = has_dog_pooping_detection(detections)
        frames.append(annotated_followup or followup_bytes)
        followups.append(
            {
                "attempt": attempt,
                "status": "ok",
                "captured_at": followup_at,
                "pooping_visible": poop_visible,
            }
        )
        if attempt <= required_followups and not poop_visible:
            return False, frames, {"reason": "sequence_broken", "followups": followups}
    if len([item for item in followups[:required_followups] if item.get("status") == "ok"]) < required_followups:
        return False, frames, {"reason": "insufficient_confirmation_frames", "followups": followups}
    return True, frames, {"reason": "confirmed", "followups": followups}


def build_pooping_alert_caption(
    *,
    detection_id: int,
    camera_ip: str,
    captured_at: str,
    details: list[dict[str, Any]],
    frame_count: int,
) -> str:
    return "\n".join(
        [
            f"NVR dog pooping alert #{detection_id}",
            f"Camera: {camera_ip}",
            f"Captured: {format_display_timestamp(captured_at)}",
            f"Frames: {frame_count}",
            "Objects: " + ", ".join(
                f"{item['class_name']} #{item['track_id']} ({item['confidence']:.2f})"
                + (" poop?" if item.get("pooping_likely") else "")
                for item in details
            ),
        ]
    )


def send_dog_pooping_gif_alert(
    state: AppState,
    detection_id: int,
    camera_ip: str,
    captured_at: str,
    details: list[dict[str, Any]],
    initial_frame_bytes: bytes,
) -> dict[str, Any]:
    confirmed, frame_payloads, confirmation_info = confirm_dog_pooping_sequence(state, camera_ip, initial_frame_bytes)
    if not confirmed:
        raise ValueError(f"Dog pooping confirmation failed: {confirmation_info.get('reason', 'unknown')}")
    caption = build_pooping_alert_caption(
        detection_id=detection_id,
        camera_ip=camera_ip,
        captured_at=captured_at,
        details=details,
        frame_count=len(frame_payloads),
    )
    if len(frame_payloads) >= 2:
        gif_payload = build_animated_gif_bytes(frame_payloads)
        result = send_telegram_animation_bytes(state, gif_payload, caption)
        state.db.mark_telegram_sent(detection_id)
        return {
            "status": "sent",
            "detection_id": detection_id,
            "frames": len(frame_payloads),
            "response": result["response"],
            "media_type": "gif",
        }
    result = send_telegram_photo_bytes(state, initial_frame_bytes, caption, filename="detection.jpg")
    state.db.mark_telegram_sent(detection_id)
    return {
        "status": "sent",
        "detection_id": detection_id,
        "frames": len(frame_payloads),
        "response": result["response"],
        "media_type": "photo",
    }


def send_detection_to_telegram(state: AppState, detection_id: int) -> dict[str, Any]:
    row = state.db.get_detection(detection_id)
    if row is None:
        raise ValueError(f"Detection {detection_id} not found")
    annotated_payload = read_image_payload(row["annotated_path"], row["annotated_image"])
    if annotated_payload is None:
        raise ValueError("Detection image files are no longer available")

    details = json.loads(row["detections_json"])
    if any(item.get("class_name") == PUDDLE_CLASS_NAME for item in details):
        return send_puddle_alert(state, row)
    if not any(item.get("class_name") == "dog" and item.get("pooping_likely") for item in details):
        raise ValueError("Telegram alerts are limited to dog pooping or puddle matches")
    caption = build_pooping_alert_caption(
        detection_id=int(row["id"]),
        camera_ip=row["camera_ip"],
        captured_at=row["captured_at"],
        details=details,
        frame_count=1,
    )
    result = send_telegram_photo_bytes(state, annotated_payload, caption, filename="detection.jpg")
    state.db.mark_telegram_sent(detection_id)
    return {"status": "sent", "detection_id": detection_id, "response": result["response"]}


def send_row_to_telegram_as_alert(state: AppState, row: sqlite3.Row, caption: str) -> dict[str, Any]:
    annotated_payload = read_detection_annotated_payload(row)
    if annotated_payload is None:
        raise ValueError("Detection image files are no longer available")
    result = send_telegram_photo_bytes(state, annotated_payload, caption, filename="alert.jpg")
    return {"status": "sent", "detection_id": row["id"], "response": result["response"]}


def send_runaway_dog_alert(state: AppState, row: sqlite3.Row) -> dict[str, Any]:
    details = json.loads(row["detections_json"])
    dog_summary = ", ".join(
        f"{item['class_name']} #{item['track_id']} ({item['confidence']:.2f})"
        for item in details
        if item.get("class_name") == "dog"
    ) or "dog"
    caption = "\n".join(
        [
            "Runaway dog alert",
            f"Camera: {row['camera_ip']}",
            f"Captured: {format_display_timestamp(row['captured_at'])}",
            f"Dogs: {dog_summary}",
            f"No human found in {RUNAWAY_DOG_FOLLOWUP_COUNT} follow-up snapshots.",
        ]
    )
    result = send_row_to_telegram_as_alert(state, row, caption)
    state.db.mark_telegram_sent(int(row["id"]))
    return result


def send_puddle_alert(state: AppState, row: sqlite3.Row) -> dict[str, Any]:
    details = json.loads(row["detections_json"])
    puddle_summary = ", ".join(
        f"{item['class_name']} #{item['track_id']} ({item['confidence']:.2f})"
        for item in details
        if item.get("class_name") == PUDDLE_CLASS_NAME
    ) or PUDDLE_CLASS_NAME
    caption = "\n".join(
        [
            "Water puddle detected",
            f"Camera: {row['camera_ip']}",
            f"Captured: {format_display_timestamp(row['captured_at'])}",
            f"Detections: {puddle_summary}",
            "Alert silenced for this camera until cleared.",
        ]
    )
    result = send_row_to_telegram_as_alert(state, row, caption)
    state.db.mark_telegram_sent(int(row["id"]))
    state.mark_puddle_alert_silenced(row["camera_ip"], row["captured_at"], int(row["id"]))
    return result


def send_door_open_alert(
    state: AppState,
    camera_ip: str,
    first_open_at: str,
    last_closed_at: str | None,
    last_person_row: sqlite3.Row | None,
    detection_info: dict[str, Any],
) -> dict[str, Any]:
    common_lines = [
        "Door left open too long",
        f"Camera: {camera_ip}",
        f"Last closed: {format_display_timestamp(last_closed_at) if last_closed_at else 'unknown'}",
        f"First seen open: {format_display_timestamp(first_open_at)}",
        f"Open score: {detection_info.get('open_score', 'n/a')}",
        f"Closed score: {detection_info.get('closed_score', 'n/a')}",
    ]
    if last_person_row is not None:
        caption = "\n".join(
            common_lines
            + [
                f"Last person seen: {format_display_timestamp(last_person_row['captured_at'])}",
            ]
        )
        return send_row_to_telegram_as_alert(state, last_person_row, caption)
    return send_telegram_text(state, "\n".join(common_lines))


def process_door_open_monitoring(
    state: AppState,
    camera_ip: str,
    captured_at: str,
    image_bytes: bytes,
) -> dict[str, Any] | None:
    if not ENABLE_BASEMENT_DOOR_OPEN_DETECTION:
        return None
    if camera_ip != DOOR_MONITOR_CAMERA_IP:
        return None
    detection_info = detect_door_state(state, image_bytes)
    with state.state_lock:
        runtime = dict(state.door_alert_runtime)
    next_runtime = {
        "state": runtime.get("state", "unknown"),
        "captured_at": captured_at,
        "alert_sent": bool(runtime.get("alert_sent", False)),
        "last_closed_at": runtime.get("last_closed_at"),
        "first_open_at": runtime.get("first_open_at"),
        "recheck_after_at": runtime.get("recheck_after_at"),
        "open_score": detection_info.get("open_score"),
        "closed_score": detection_info.get("closed_score"),
    }
    alert_result: dict[str, Any] | None = None
    if detection_info.get("state") == "closed":
        next_runtime["state"] = "closed"
        next_runtime["last_closed_at"] = captured_at
        next_runtime["first_open_at"] = None
        next_runtime["recheck_after_at"] = None
        next_runtime["alert_sent"] = False
    elif detection_info.get("state") == "open":
        next_runtime["state"] = "open"
        first_open_at = str(runtime.get("first_open_at") or captured_at)
        next_runtime["first_open_at"] = first_open_at
        recheck_after_at = str(runtime.get("recheck_after_at") or "")
        if not recheck_after_at:
            recheck_after_at = (
                parse_timestamp(first_open_at) + timedelta(seconds=DOOR_OPEN_ALERT_DELAY_SECONDS)
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        next_runtime["recheck_after_at"] = recheck_after_at
        current_captured_at = parse_timestamp(captured_at)
        if (
            not next_runtime["alert_sent"]
            and state.telegram_is_configured()
            and current_captured_at >= parse_timestamp(recheck_after_at)
        ):
            last_closed_at = str(next_runtime.get("last_closed_at") or "").strip() or None
            search_start_at = last_closed_at or first_open_at
            last_person_row = state.db.latest_person_detection_between(
                camera_ip,
                search_start_at,
                first_open_at,
            )
            alert_result = send_door_open_alert(
                state,
                camera_ip,
                first_open_at,
                last_closed_at,
                last_person_row,
                detection_info,
            )
            next_runtime["alert_sent"] = True
    else:
        next_runtime["state"] = detection_info.get("state", runtime.get("state", "unknown"))
    with state.state_lock:
        state.door_alert_runtime = next_runtime
        state.last_system_action = {
            "action": "door_monitor",
            "camera_ip": camera_ip,
            "captured_at": captured_at,
            **detection_info,
            "last_closed_at": next_runtime.get("last_closed_at"),
            "first_open_at": next_runtime.get("first_open_at"),
            "recheck_after_at": next_runtime.get("recheck_after_at"),
            "alert_sent": next_runtime["alert_sent"],
        }
    return alert_result


def list_silenced_puddle_cameras(state: AppState) -> str:
    state_map = state.get_puddle_alert_state()
    silenced = [(camera_ip, item) for camera_ip, item in state_map.items() if item.get("silenced")]
    if not silenced:
        return "No puddle alerts are currently silenced."
    lines = ["Silenced puddle cameras:"]
    for camera_ip, item in sorted(silenced):
        detected_at = format_display_timestamp(item.get("detected_at"))
        lines.append(f"{camera_ip} - detected {detected_at}")
    return "\n".join(lines)


def telegram_get_updates(state: AppState, timeout_seconds: int = 20) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode(
        {
            "offset": state.get_telegram_update_offset(),
            "timeout": timeout_seconds,
            "allowed_updates": json.dumps(["message"]),
        }
    )
    with urllib.request.urlopen(f"{telegram_api_url(state, 'getUpdates')}?{query}", timeout=timeout_seconds + 10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("result", [])


def send_snapshot_row_to_telegram(state: AppState, row: sqlite3.Row, title: str) -> dict[str, Any]:
    image_bytes = read_image_payload(row["image_path"], None)
    if image_bytes is None:
        raise ValueError("Snapshot image file is no longer available")
    labels = ", ".join(json.loads(row["labels_json"])) or "none"
    caption = "\n".join(
        [
            title,
            f"Camera: {row['camera_ip']}",
            f"Captured: {format_display_timestamp(row['captured_at'])}",
            f"Detections: {row['detection_count']}",
            f"Labels: {labels}",
        ]
    )
    return send_telegram_photo_bytes(state, image_bytes, caption, filename="snapshot.jpg")


def rerun_recognition_on_snapshot(
    state: AppState,
    snapshot_id: int,
    *,
    send_result_to_telegram: bool = True,
) -> dict[str, Any]:
    row = state.db.get_snapshot(snapshot_id)
    if row is None:
        raise ValueError(f"Snapshot {snapshot_id} not found")
    image_bytes = read_image_payload(row["image_path"], None)
    if image_bytes is None:
        raise ValueError("Snapshot image file is no longer available")
    detections, annotated_bytes = annotate_and_extract(state, row["camera_ip"], row["captured_at"], image_bytes)
    if detections is None:
        raise ValueError("Unable to decode or analyze the snapshot")
    labels = sorted({det["class_name"] for det in detections})
    state.db.update_snapshot_detection_status(snapshot_id, len(detections), json.dumps(labels))
    state.db.delete_detections_for_snapshot(snapshot_id)
    if detections:
        summary = ", ".join(
            f"{item['class_name']} #{item['track_id']} ({item['confidence']:.2f})"
            for item in detections
        ) or "none"
        annotated_path = snapshot_storage_path(
            state.detected_snapshots_dir,
            row["camera_ip"],
            row["captured_at"],
            suffix=f"_snapshot{snapshot_id}_rerun_detected.jpg",
        )
        saved_annotated_bytes = save_gallery_image(annotated_path, annotated_bytes or image_bytes)
        detection_id = state.db.insert_detection(
            snapshot_id=snapshot_id,
            camera_ip=row["camera_ip"],
            captured_at=row["captured_at"],
            labels_json=json.dumps(labels),
            detections_json=json.dumps(detections),
            original_path=row["image_path"],
            annotated_path=str(annotated_path),
            original_image=b"",
            annotated_image=b"",
        )
        caption = "\n".join(
            [
                "Rerun object recognition",
                f"Snapshot ID: {snapshot_id}",
                f"Detection ID: {detection_id}",
                f"Camera: {row['camera_ip']}",
                f"Captured: {format_display_timestamp(row['captured_at'])}",
                f"Labels: {', '.join(labels) or 'none'}",
                f"Detections: {summary}",
            ]
        )
        result: dict[str, Any]
        if send_result_to_telegram:
            result = send_telegram_photo_bytes(
                state,
                saved_annotated_bytes,
                caption,
                filename=f"snapshot_{snapshot_id}_rerun.jpg",
            )
        else:
            result = {"status": "updated", "response": ""}
        return {
            "status": "sent" if send_result_to_telegram else "updated",
            "snapshot_id": snapshot_id,
            "detection_id": detection_id,
            "detections": len(detections),
            "labels": labels,
            "response": result["response"],
        }
    caption = "\n".join(
        [
            "Rerun object recognition",
            f"Snapshot ID: {snapshot_id}",
            f"Camera: {row['camera_ip']}",
            f"Captured: {format_display_timestamp(row['captured_at'])}",
            "No target detections found.",
        ]
    )
    result: dict[str, Any]
    if send_result_to_telegram:
        result = send_telegram_photo_bytes(
            state,
            image_bytes,
            caption,
            filename=f"snapshot_{snapshot_id}_rerun.jpg",
        )
    else:
        result = {"status": "updated", "response": ""}
    return {
        "status": "sent" if send_result_to_telegram else "updated",
        "snapshot_id": snapshot_id,
        "detections": 0,
        "labels": [],
        "response": result["response"],
    }


def rerun_recognition_for_camera_since(
    state: AppState,
    camera_ip: str,
    start_at: datetime,
) -> dict[str, Any]:
    snapshots = state.db.list_snapshots_since(
        camera_ip=camera_ip,
        captured_at_start=start_at.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        limit=10000,
    )
    if not snapshots:
        raise ValueError(f"No snapshots found for {camera_ip} from {start_at.strftime('%Y-%m-%d %H:%M:%S GMT+8')} onward.")
    processed = 0
    positives = 0
    failures = 0
    latest_snapshot_id = 0
    latest_detection_id = 0
    labels_seen: set[str] = set()
    for snapshot_row in snapshots:
        latest_snapshot_id = int(snapshot_row["id"])
        try:
            result = rerun_recognition_on_snapshot(
                state,
                int(snapshot_row["id"]),
                send_result_to_telegram=False,
            )
            processed += 1
            positives += 1 if result.get("detections", 0) > 0 else 0
            latest_detection_id = max(latest_detection_id, int(result.get("detection_id", 0) or 0))
            for label in result.get("labels", []):
                labels_seen.add(str(label))
        except Exception:
            failures += 1
    return {
        "camera_ip": camera_ip,
        "start_at": start_at,
        "processed": processed,
        "positives": positives,
        "failures": failures,
        "latest_snapshot_id": latest_snapshot_id,
        "latest_detection_id": latest_detection_id,
        "labels": sorted(labels_seen),
    }


def resolve_room_camera_ips(state: AppState, room_name: str) -> list[str]:
    target_key = normalize_room_key(room_name)
    for configured_room, config in state.get_ac_watch_config().items():
        if normalize_room_key(configured_room) == target_key:
            return [camera for camera in config.get("camera_ips", []) if camera]
    return []


def latest_dog_only_detection(state: AppState, camera_ip: str | None = None) -> sqlite3.Row | None:
    for row in state.db.list_detections(camera_ip=camera_ip, limit=250, offset=0):
        details = json.loads(row["detections_json"])
        has_dog = any(item.get("class_name") == "dog" for item in details)
        has_person = any(item.get("class_name") == "person" for item in details)
        if has_dog and not has_person:
            return row
    return None


def camera_cgi_request(
    state: AppState,
    camera_ip: str,
    path_with_query: str,
    *,
    timeout_seconds: int = 15,
) -> tuple[bool, str]:
    scheme = "https" if USE_HTTPS else "http"
    url = f"{scheme}://{camera_ip}:{PORT}{path_with_query}"
    command = [
        "curl",
        "--silent",
        "--show-error",
        "--location",
        "--digest",
        "--user",
        f"{state.username}:{state.password}",
        "--connect-timeout",
        str(CONNECT_TIMEOUT),
        "--max-time",
        str(timeout_seconds),
        url,
    ]
    if USE_HTTPS:
        command.insert(-1, "--insecure")
    result = subprocess.run(command, capture_output=True, text=True)
    response_text = (result.stdout or result.stderr or "").strip()
    return result.returncode == 0, response_text[:500]


def sync_single_camera_time(state: AppState, camera_ip: str, ntp_server: str) -> dict[str, Any]:
    set_time = datetime.now(DISPLAY_TIMEZONE).strftime("%Y-%m-%d %H:%M:%S")
    ntp_query = urllib.parse.quote(ntp_server, safe="")
    requests = [
        (
            "set_ntp",
            f"/cgi-bin/configManager.cgi?action=setConfig&NTP.Enable=true&NTP.Address={ntp_query}&NTP.Port=123&NTP.UpdatePeriod=60",
        ),
        (
            "set_time",
            f"/cgi-bin/global.cgi?action=setCurrentTime&time={urllib.parse.quote(set_time, safe='')}",
        ),
    ]
    steps: list[dict[str, Any]] = []
    success = True
    for action, path in requests:
        ok, response_text = camera_cgi_request(state, camera_ip, path)
        steps.append({"action": action, "ok": ok, "response": response_text})
        if not ok:
            success = False
            break
    return {
        "camera_ip": camera_ip,
        "ok": success,
        "ntp_server": ntp_server,
        "set_time": set_time,
        "steps": steps,
    }


def sync_all_camera_times_worker(state: AppState, ntp_server: str) -> None:
    started_at = utc_now_iso()
    with state.state_lock:
        state.last_system_action = {
            "action": "sync_camera_time",
            "status": "running",
            "started_at": started_at,
            "ntp_server": ntp_server,
            "camera_count": len(state.cameras),
        }
    results: list[dict[str, Any]] = []
    for camera_ip in state.cameras:
        try:
            results.append(sync_single_camera_time(state, camera_ip, ntp_server))
        except Exception as exc:
            results.append(
                {
                    "camera_ip": camera_ip,
                    "ok": False,
                    "ntp_server": ntp_server,
                    "error": str(exc)[:500],
                }
            )
    success_count = sum(1 for item in results if item.get("ok"))
    failed = [item for item in results if not item.get("ok")]
    with state.state_lock:
        state.last_system_action = {
            "action": "sync_camera_time",
            "status": "completed" if not failed else "partial_failure",
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "ntp_server": ntp_server,
            "camera_count": len(state.cameras),
            "success_count": success_count,
            "failure_count": len(failed),
            "results": results[:20],
        }


def schedule_sync_all_camera_times(state: AppState, ntp_server: str) -> None:
    threading.Thread(
        target=sync_all_camera_times_worker,
        args=(state, ntp_server),
        daemon=True,
    ).start()


def latest_person_detection_for_room(state: AppState, room_name: str) -> sqlite3.Row | None:
    camera_ips = resolve_room_camera_ips(state, room_name)
    latest_row: sqlite3.Row | None = None
    latest_time: datetime | None = None
    for camera_ip in camera_ips:
        row = state.db.latest_person_detection(camera_ip)
        if row is None:
            continue
        row_time = parse_timestamp(row["captured_at"])
        if latest_time is None or row_time > latest_time:
            latest_time = row_time
            latest_row = row
    return latest_row


def send_detection_row_to_telegram(state: AppState, row: sqlite3.Row, title: str) -> dict[str, Any]:
    photo_bytes = read_image_payload(row["annotated_path"], row["annotated_image"])
    if photo_bytes is None:
        raise ValueError("Detected image file is no longer available")
    details = json.loads(row["detections_json"])
    caption = "\n".join(
        [
            title,
            f"Camera: {row['camera_ip']}",
            f"Captured: {format_display_timestamp(row['captured_at'])}",
            "Objects: " + ", ".join(
                f"{item['class_name']} #{item['track_id']} ({item['confidence']:.2f})"
                for item in details
            ),
        ]
    )
    return send_telegram_photo_bytes(state, photo_bytes, caption, filename="detected.jpg")


def send_latest_snapshots_for_cameras(state: AppState, camera_ips: list[str], title: str) -> str:
    sent = 0
    missing: list[str] = []
    for camera_ip in camera_ips:
        row = state.db.latest_snapshot(camera_ip=camera_ip)
        if row is None:
            missing.append(camera_ip)
            continue
        send_snapshot_row_to_telegram(state, row, f"{title} - {camera_ip}")
        sent += 1
    if sent == 0:
        return f"No snapshots found for {title.lower()}."
    if missing:
        return f"Sent {sent} camera feed(s). Missing: {', '.join(missing)}."
    return f"Sent {sent} camera feed(s)."


def handle_ac_control_command(state: AppState, action_name: str | None) -> str:
    if not action_name:
        return (
            "AC control options:\n"
            "/ac_control gym_on\n"
            "/ac_control gym_off\n"
            "/ac_control function_room_on\n"
            "/ac_control function_room_off"
        )
    action_key = normalize_room_key(action_name)
    if action_key not in TELEGRAM_AC_ACTIONS:
        return "Unknown AC action. Use /ac_control gym_on, gym_off, function_room_on, or function_room_off."
    room_key, turn_on = TELEGRAM_AC_ACTIONS[action_key]
    pod_ids = []
    for configured_room, config in state.get_ac_watch_config().items():
        if normalize_room_key(configured_room) == room_key:
            pod_ids = [pod_id for pod_id in config.get("sensibo_pod_ids", []) if pod_id]
            break
    if not pod_ids:
        return f"No Sensibo devices configured for {room_key}."
    changed = 0
    for pod_id in pod_ids:
        sensibo_set_ac_on(state, pod_id, turn_on)
        changed += 1
    return f"Set {changed} Sensibo device(s) in {room_key} to {'on' if turn_on else 'off'}."


def handle_ac_status_command(state: AppState) -> str:
    room_keys = ["gym", "function_room"]
    lines = ["AC status:"]
    any_found = False
    for room_key in room_keys:
        pod_ids: list[str] = []
        for configured_room, config in state.get_ac_watch_config().items():
            if normalize_room_key(configured_room) == room_key:
                pod_ids = [pod_id for pod_id in config.get("sensibo_pod_ids", []) if pod_id]
                break
        if not pod_ids:
            lines.append(f"{room_key}: no Sensibo devices configured")
            continue
        any_found = True
        ac_on, active_pods = sensibo_any_ac_on(state, pod_ids)
        lines.append(
            f"{room_key}: {'on' if ac_on else 'off'}"
            + (f" ({', '.join(active_pods)})" if active_pods else "")
        )
    if not any_found and len(lines) == 1:
        return "No Sensibo devices configured for AC status."
    return "\n".join(lines)


def handle_pending_telegram_followup(state: AppState, text: str) -> str:
    pending = peek_pending_telegram_video_request(state)
    if not pending:
        return ""
    camera_ip = str(pending.get("camera_ip", "")).strip()
    default_duration_seconds = max(1, min(MAX_VIDEO_CLIP_SECONDS, int(pending.get("duration_seconds", PERSON_CLIP_SECONDS))))
    if not camera_ip:
        pop_pending_telegram_video_request(state)
        return ""
    timestamp_text, duration_seconds = parse_optional_video_duration(text)
    if not timestamp_text:
        timestamp_text = text
        duration_seconds = default_duration_seconds
    if duration_seconds == PERSON_CLIP_SECONDS and default_duration_seconds != PERSON_CLIP_SECONDS:
        duration_seconds = default_duration_seconds
    parsed_time = parse_video_request_timestamp(timestamp_text)
    if parsed_time is None:
        return (
            "I still need a timestamp for /video.\n"
            "Reply with `now`, `HH:MM:SS`, or `YYYY-MM-DD HH:MM:SS` in GMT+8.\n"
            "You can optionally add a duration like `(30)`."
        )
    pop_pending_telegram_video_request(state)
    schedule_telegram_video_request(state, camera_ip, parsed_time, duration_seconds)
    if parsed_time <= datetime.now(DISPLAY_TIMEZONE) + timedelta(seconds=1):
        return f"Capturing {duration_seconds} second live video for {camera_ip} now."
    if parsed_time < datetime.now(DISPLAY_TIMEZONE) - timedelta(seconds=5):
        return f"Retrieving {duration_seconds} second recorded video for {camera_ip} from {parsed_time.strftime('%Y-%m-%d %H:%M:%S GMT+8')}."
    return f"Scheduled {duration_seconds} second video for {camera_ip} at {parsed_time.strftime('%Y-%m-%d %H:%M:%S GMT+8')}."


def handle_telegram_command(state: AppState, text: str) -> str:
    global ENABLE_BASEMENT_DOOR_OPEN_DETECTION
    parts = text.strip().split()
    if not parts:
        return "Empty command. Use /help."
    if not parts[0].startswith("/"):
        return ""
    command = parts[0].lower().lstrip("/").split("@", 1)[0]
    camera_ip = normalize_camera_reference(parts[1] if len(parts) > 1 else None)

    if command in {"help", "start"}:
        return (
            "Commands:\n"
            "/start - Show command help\n"
            "/status - Show service status\n"
            "/latest - Send latest retrieved photo\n"
            "/list_cameras - Send latest photo for every configured camera\n"
            "/video - Send camera video from now, past playback, or a requested HH:MM:SS start time; optional duration like (30)\n"
            "/debug - Probe NVR playback channels in a requested range\n"
            "/detected - Send latest detected photo\n"
            "/last_detected - Send latest detected photo (optionally for one camera)\n"
            "/rerun_recognition - Rerun detection on a snapshot id\n"
            "/rerun_detect - Rerun detection for a camera from a given time onward\n"
            "/poop - Send latest poop heuristic match\n"
            "/dog - Send latest dog-only detection\n"
            "/gym - Send gym camera feeds\n"
            "/last_person_in_gym - Send last person detected in gym\n"
            "/last_person_in_function_room - Send last person detected in function room\n"
            "/function_room - Send function room feeds\n"
            "/games_room - Send games room feeds\n"
            "/football_field - Send football field feeds\n"
            "/pool - Send pool camera feeds\n"
            "/b2 - Send B2 camera feeds\n"
            "/guardhouse - Send guardhouse feeds\n"
            "/ac_control - Control configured AC rooms\n"
            "/status_ac - Show configured AC room status\n"
            "/puddle_silenced - List silenced puddle cameras\n"
            "/puddle_clear - Clear puddle silence for one camera or all\n"
            "/enable_door_left_open - Enable basement door-left-open detection\n"
            "/disable_door_left_open - Disable basement door-left-open detection"
        )

    if command == "status":
        status = state.status()
        return (
            f"Cameras: {status['cameras']}\n"
            f"Period: {status['period_seconds']}s\n"
            f"Last cycle: {format_display_timestamp(status['last_cycle_finished_at'])}\n"
            f"Free disk: {status['disk_free_gb']} GB\n"
            f"Basement door-left-open detection: {'enabled' if ENABLE_BASEMENT_DOOR_OPEN_DETECTION else 'disabled'}"
        )

    if command == "latest":
        row = state.db.latest_snapshot(camera_ip=camera_ip)
        if row is None:
            return f"No snapshots found{f' for {camera_ip}' if camera_ip else ''}."
        send_snapshot_row_to_telegram(
            state,
            row,
            "Latest retrieved photo" + (f" for {camera_ip}" if camera_ip else ""),
        )
        return "Sent latest photo."

    if command == "list_cameras":
        if not state.cameras:
            return "No cameras configured."
        return send_latest_snapshots_for_cameras(state, state.cameras, "all camera feeds")

    if command == "video":
        if not camera_ip:
            return "Use /video <camera>. Camera numbers can be the last octet, for example /video 132."
        timestamp_text = " ".join(parts[2:]).strip() if len(parts) > 2 else ""
        timestamp_text, duration_seconds = parse_optional_video_duration(timestamp_text)
        if not timestamp_text:
            set_pending_telegram_video_request(state, camera_ip, duration_seconds)
            return (
                f"What timestamp should I use for camera {camera_ip}?\n"
                "Reply with `now`, `HH:MM:SS`, or `YYYY-MM-DD HH:MM:SS` in GMT+8.\n"
                "You can optionally add a duration like `(30)`.\n"
                "If you want current live video, reply `now`."
            )
        parsed_time = parse_video_request_timestamp(timestamp_text)
        if parsed_time is None:
            return "Invalid timestamp. Use `now`, `HH:MM:SS`, or `YYYY-MM-DD HH:MM:SS` in GMT+8, with optional `(seconds)`."
        schedule_telegram_video_request(state, camera_ip, parsed_time, duration_seconds)
        if parsed_time <= datetime.now(DISPLAY_TIMEZONE) + timedelta(seconds=1):
            return f"Capturing {duration_seconds} second live video for {camera_ip} now."
        if parsed_time < datetime.now(DISPLAY_TIMEZONE) - timedelta(seconds=5):
            return f"Retrieving {duration_seconds} second recorded video for {camera_ip} from {parsed_time.strftime('%Y-%m-%d %H:%M:%S GMT+8')}."
        return f"Scheduled {duration_seconds} second video for {camera_ip} at {parsed_time.strftime('%Y-%m-%d %H:%M:%S GMT+8')}."

    if command == "debug":
        nvr_ip = camera_ip
        channel_range = parse_channel_range(parts[2] if len(parts) > 2 else "")
        if not nvr_ip or channel_range is None:
            return "Use /debug <nvr> <channel_start:channel_end> HH:MM:SS. Example: /debug 245 1:6 14:30:05."
        timestamp_text = " ".join(parts[3:]).strip() if len(parts) > 3 else ""
        if not timestamp_text:
            return "Use /debug <nvr> <channel_start:channel_end> HH:MM:SS or /debug <nvr> <channel_start:channel_end> YYYY-MM-DD HH:MM:SS in GMT+8."
        parsed_time = parse_video_request_timestamp(timestamp_text)
        if parsed_time is None:
            return "Invalid timestamp. Use HH:MM:SS or YYYY-MM-DD HH:MM:SS in GMT+8."
        channel_start, channel_end = channel_range
        schedule_telegram_debug_playback_request(state, nvr_ip, channel_start, channel_end, parsed_time)
        return (
            f"Started playback debug for {nvr_ip} channels {channel_start}:{channel_end} at {parsed_time.strftime('%Y-%m-%d %H:%M:%S GMT+8')}.\n"
            "I will test that channel range, send every successful video, and then report the unsuccessful channels."
        )

    if command in {"detected", "last_detected"}:
        row = state.db.latest_detection(camera_ip=camera_ip, require_pooping=False)
        if row is None:
            return f"No detected photos found{f' for {camera_ip}' if camera_ip else ''}."
        payload = send_detection_row_to_telegram(
            state,
            row,
            "Latest detected photo" + (f" for {camera_ip}" if camera_ip else ""),
        )
        return "Sent latest detected photo." if payload else "Unable to send detected photo."

    if command == "rerun_recognition":
        snapshot_id_text = parts[1].strip() if len(parts) > 1 else ""
        if not snapshot_id_text.isdigit():
            return "Use /rerun_recognition <snapshot_id>."
        rerun_recognition_on_snapshot(state, int(snapshot_id_text))
        return f"Reran object recognition for snapshot {snapshot_id_text}."

    if command == "rerun_detect":
        if not camera_ip:
            return "Use /rerun_detect <camera> HH:MM:SS or /rerun_detect <camera> YYYY-MM-DD HH:MM:SS."
        timestamp_text = " ".join(parts[2:]).strip() if len(parts) > 2 else ""
        if not timestamp_text:
            return "Use /rerun_detect <camera> HH:MM:SS or /rerun_detect <camera> YYYY-MM-DD HH:MM:SS in GMT+8."
        parsed_time = parse_video_request_timestamp(timestamp_text)
        if parsed_time is None:
            return "Invalid timestamp. Use HH:MM:SS or YYYY-MM-DD HH:MM:SS in GMT+8."
        result = rerun_recognition_for_camera_since(state, camera_ip, parsed_time)
        labels_text = ", ".join(result["labels"]) if result["labels"] else "none"
        return (
            f"Reran detection for {camera_ip} from {parsed_time.strftime('%Y-%m-%d %H:%M:%S GMT+8')} onward.\n"
            f"Snapshots processed: {result['processed']}\n"
            f"Positive snapshots: {result['positives']}\n"
            f"Failures: {result['failures']}\n"
            f"Labels found: {labels_text}"
        )

    if command == "poop":
        row = state.db.latest_detection(camera_ip=camera_ip, require_pooping=True)
        if row is None:
            return f"No dog pooping heuristic matches found{f' for {camera_ip}' if camera_ip else ''}."
        send_detection_to_telegram(state, int(row["id"]))
        return "Sent latest dog pooping photo."

    if command == "dog":
        row = latest_dog_only_detection(state, camera_ip=camera_ip)
        if row is None:
            return f"No dog-only detections found{f' for {camera_ip}' if camera_ip else ''}."
        send_detection_row_to_telegram(state, row, "Latest dog-only detection")
        return "Sent latest dog-only detection."

    if command == "last_person_in_gym":
        row = latest_person_detection_for_room(state, "gym")
        if row is None:
            return "No person detections found in gym."
        send_detection_row_to_telegram(state, row, "Last person detected in gym")
        return "Sent last person detected in gym."

    if command == "last_person_in_function_room":
        row = latest_person_detection_for_room(state, "function_room")
        if row is None:
            return "No person detections found in function room."
        send_detection_row_to_telegram(state, row, "Last person detected in function room")
        return "Sent last person detected in function room."

    if command in {"gym", "function_room"}:
        room_cameras = resolve_room_camera_ips(state, command)
        if not room_cameras:
            return f"No cameras configured for room {command}."
        return send_latest_snapshots_for_cameras(state, room_cameras, f"{command} camera feeds")

    if command in TELEGRAM_STATIC_CAMERA_GROUPS:
        camera_ips = [normalize_camera_reference(camera) for camera in TELEGRAM_STATIC_CAMERA_GROUPS[command]]
        return send_latest_snapshots_for_cameras(state, [camera for camera in camera_ips if camera], f"{command} camera feeds")

    if command == "ac_control":
        action_name = parts[1] if len(parts) > 1 else None
        return handle_ac_control_command(state, action_name)

    if command == "status_ac":
        return handle_ac_status_command(state)

    if command == "puddle_silenced":
        return list_silenced_puddle_cameras(state)

    if command == "puddle_clear":
        target_camera = camera_ip
        if len(parts) > 1 and parts[1].strip().lower() == "all":
            state.clear_puddle_alert_silence(None)
            return "Cleared puddle silence for all cameras."
        if not target_camera:
            return "Use /puddle_clear <camera> or /puddle_clear all."
        state.clear_puddle_alert_silence(target_camera)
        return f"Cleared puddle silence for {target_camera}."

    if command == "enable_door_left_open":
        ENABLE_BASEMENT_DOOR_OPEN_DETECTION = True
        return "Enabled basement door-left-open detection."

    if command == "disable_door_left_open":
        ENABLE_BASEMENT_DOOR_OPEN_DETECTION = False
        return "Disabled basement door-left-open detection."

    return "Unknown command. Use /start."


def telegram_poll_loop(state: AppState) -> None:
    commands_registered = False
    while not state.stop_event.is_set():
        telegram_chat_id = state.get_telegram_chat_id()
        if not (state.get_telegram_bot_token() and telegram_chat_id):
            commands_registered = False
            state.stop_event.wait(timeout=5)
            continue
        try:
            if not commands_registered:
                telegram_set_my_commands(state)
                commands_registered = True
            updates = telegram_get_updates(state)
            for update in updates:
                update_id = int(update.get("update_id", 0))
                if update_id:
                    state.set_telegram_update_offset(update_id + 1)
                message = update.get("message") or {}
                chat = message.get("chat") or {}
                if str(chat.get("id", "")) != telegram_chat_id:
                    continue
                text = (message.get("text") or "").strip()
                if not text:
                    continue
                try:
                    if text.startswith("/"):
                        response = handle_telegram_command(state, text)
                    else:
                        response = handle_pending_telegram_followup(state, text)
                except Exception as exc:
                    response = f"Command failed: {exc}"
                if response:
                    send_telegram_text(state, response)
        except Exception:
            commands_registered = False
            state.stop_event.wait(timeout=5)


def collect_ac_watch_observation(
    state: AppState,
    room_observations: dict[str, dict[str, Any]],
    camera_ip: str,
    captured_at: str,
    detections: list[dict[str, Any]],
    detection_id: int | None,
) -> None:
    has_person = has_person_detection(detections)
    saw_exit_person = (
        camera_ip == GYM_EXIT_CAMERA_IP
        and person_detected_in_bottom_right_quadrant(detections)
    )
    for room_name, room_config in state.find_ac_watch_rooms_for_camera(camera_ip):
        observation = room_observations.setdefault(
            room_name,
            {
                "captured_at": captured_at,
                "has_person": False,
                "latest_person_detection_id": None,
                "camera_ips": room_config.get("camera_ips", []),
                "observed_cameras": set(),
                "sensibo_pod_ids": room_config.get("sensibo_pod_ids", []),
                "vacancy_seconds": room_config.get("vacancy_seconds", DEFAULT_AC_VACANCY_SECONDS),
                "enabled": room_config.get("enabled", False),
                "exit_seen_at": None,
            },
        )
        observation["captured_at"] = captured_at
        observation["observed_cameras"].add(camera_ip)
        if has_person:
            observation["has_person"] = True
            observation["latest_person_detection_id"] = detection_id
        if normalize_room_key(room_name) == "gym" and saw_exit_person:
            observation["exit_seen_at"] = captured_at


def confirm_room_empty_followups(
    state: AppState,
    room_name: str,
    camera_ips: list[str],
) -> tuple[bool, dict[str, Any]]:
    followups: list[dict[str, Any]] = []
    latest_snapshots: dict[str, dict[str, Any]] = {}
    for attempt in range(1, RUNAWAY_DOG_FOLLOWUP_COUNT + 1):
        time.sleep(RUNAWAY_DOG_FOLLOWUP_SECONDS)
        for camera_ip in camera_ips:
            image_bytes = fetch_snapshot(camera_ip, state)
            if not image_bytes:
                followups.append({"attempt": attempt, "camera_ip": camera_ip, "status": "fetch_failed"})
                return False, {"reason": "fetch_failed", "followups": followups, "latest_snapshots": latest_snapshots}
            captured_at = utc_now_iso()
            detections, _ = annotate_and_extract(state, camera_ip, captured_at, image_bytes)
            if detections is None:
                followups.append({"attempt": attempt, "camera_ip": camera_ip, "status": "detect_failed"})
                return False, {"reason": "detect_failed", "followups": followups, "latest_snapshots": latest_snapshots}
            has_person = has_person_detection(detections)
            latest_snapshots[camera_ip] = {
                "captured_at": captured_at,
                "image_bytes": image_bytes,
            }
            followups.append(
                {
                    "attempt": attempt,
                    "camera_ip": camera_ip,
                    "status": "ok",
                    "has_person": has_person,
                    "captured_at": captured_at,
                }
            )
            if has_person:
                return False, {
                    "reason": "person_seen",
                    "followups": followups,
                    "latest_snapshots": latest_snapshots,
                    "person_seen_at": captured_at,
                }
    return True, {"reason": "confirmed_empty", "followups": followups, "latest_snapshots": latest_snapshots}


def send_ac_watch_room_alert(
    state: AppState,
    room_name: str,
    camera_ips: list[str],
    last_seen_at: str,
    checked_at: str,
    active_pods: list[str],
    latest_person_row: sqlite3.Row,
    current_snapshots: dict[str, dict[str, Any]],
) -> None:
    caption = "\n".join(
        [
            "AC left on after room became empty",
            f"Room: {room_name}",
            f"Cameras: {', '.join(camera_ips)}",
            f"Vacant since: {format_display_timestamp(last_seen_at)}",
            f"Checked at: {format_display_timestamp(checked_at)}",
            f"Sensibo devices on: {', '.join(active_pods)}",
            "First photo: last person seen. Following photos: current room snapshots.",
        ]
    )
    send_row_to_telegram_as_alert(state, latest_person_row, caption)
    for camera_ip in camera_ips:
        snapshot_info = current_snapshots.get(camera_ip)
        if not snapshot_info:
            continue
        send_telegram_photo_bytes(
            state,
            snapshot_info["image_bytes"],
            "\n".join(
                [
                    f"Current room snapshot: {room_name}",
                    f"Camera: {camera_ip}",
                    f"Captured: {format_display_timestamp(snapshot_info['captured_at'])}",
                ]
            ),
            filename=f"{camera_ip.replace('.', '-')}.jpg",
        )


def evaluate_ac_watch_rooms(
    state: AppState,
    room_observations: dict[str, dict[str, Any]],
) -> None:
    if not state.telegram_is_configured() or not state.sensibo_is_configured():
        return
    for room_name, observation in room_observations.items():
        if not observation.get("enabled"):
            continue
        pod_ids = observation.get("sensibo_pod_ids", [])
        vacancy_seconds = max(30, int(observation.get("vacancy_seconds", DEFAULT_AC_VACANCY_SECONDS)))
        if not pod_ids:
            continue
        runtime = state.ac_watch_runtime.setdefault(
            room_name,
            {
                "last_person_seen_at": None,
                "last_person_detection_id": None,
                "last_exit_seen_at": None,
                "alert_sent": False,
            },
        )
        captured_at = str(observation["captured_at"])
        observed_cameras = set(observation.get("observed_cameras", set()))
        expected_cameras = [camera for camera in observation.get("camera_ips", []) if camera]
        if expected_cameras and not set(expected_cameras).issubset(observed_cameras):
            with state.state_lock:
                state.last_ac_watch_summary = {
                    "room_name": room_name,
                    "status": "waiting_for_all_cameras",
                    "captured_at": captured_at,
                    "camera_ips": expected_cameras,
                    "observed_cameras": sorted(observed_cameras),
                }
            continue
        if observation.get("has_person"):
            runtime["last_person_seen_at"] = captured_at
            runtime["last_person_detection_id"] = observation.get("latest_person_detection_id")
            if observation.get("exit_seen_at"):
                runtime["last_exit_seen_at"] = observation.get("exit_seen_at")
            runtime["alert_sent"] = False
            with state.state_lock:
                state.last_ac_watch_summary = {
                    "room_name": room_name,
                    "status": "occupied",
                    "captured_at": captured_at,
                    "camera_ips": observation.get("camera_ips", []),
                    "exit_seen_at": observation.get("exit_seen_at"),
                }
            continue

        last_seen_at = runtime.get("last_person_seen_at")
        if not last_seen_at or runtime.get("alert_sent"):
            continue
        last_seen_age = (parse_timestamp(captured_at) - parse_timestamp(str(last_seen_at))).total_seconds()
        if last_seen_age > MAX_AC_LAST_SEEN_AGE_SECONDS:
            runtime["last_person_seen_at"] = None
            runtime["last_person_detection_id"] = None
            runtime["last_exit_seen_at"] = None
            runtime["alert_sent"] = False
            with state.state_lock:
                state.last_ac_watch_summary = {
                    "room_name": room_name,
                    "status": "stale_last_seen_ignored",
                    "captured_at": captured_at,
                    "last_seen_at": last_seen_at,
                    "max_age_hours": 24,
                    "camera_ips": expected_cameras,
                }
            continue
        room_key = normalize_room_key(room_name)
        if room_key == "gym":
            exit_seen_at = runtime.get("last_exit_seen_at")
            if not exit_seen_at or parse_timestamp(str(exit_seen_at)) < parse_timestamp(str(last_seen_at)):
                with state.state_lock:
                    state.last_ac_watch_summary = {
                        "room_name": room_name,
                        "status": "waiting_for_exit_confirmation",
                        "captured_at": captured_at,
                        "vacant_since": last_seen_at,
                        "camera_ips": expected_cameras,
                        "exit_camera_ip": GYM_EXIT_CAMERA_IP,
                        "exit_seen_at": exit_seen_at,
                    }
                continue
        elapsed = last_seen_age
        if elapsed < vacancy_seconds:
            continue
        confirmed_empty, followup_info = confirm_room_empty_followups(state, room_name, expected_cameras)
        if not confirmed_empty:
            if followup_info.get("reason") == "person_seen":
                runtime["last_person_seen_at"] = str(followup_info.get("person_seen_at") or captured_at)
                runtime["alert_sent"] = False
            with state.state_lock:
                state.last_ac_watch_summary = {
                    "room_name": room_name,
                    "status": "followup_blocked",
                    "captured_at": captured_at,
                    "vacant_since": last_seen_at,
                    "reason": followup_info.get("reason"),
                    "camera_ips": expected_cameras,
                    "followups": followup_info.get("followups", []),
                }
            continue
        ac_on, active_pods = sensibo_any_ac_on(state, pod_ids)
        latest_person_detection_id = runtime.get("last_person_detection_id")
        if ac_on and latest_person_detection_id:
            row = state.db.get_detection(int(latest_person_detection_id))
            if row is not None:
                latest_snapshots = followup_info.get("latest_snapshots", {})
                latest_checked_at = captured_at
                if latest_snapshots:
                    latest_checked_at = max(
                        str(item.get("captured_at", captured_at))
                        for item in latest_snapshots.values()
                    )
                if room_key == "gym":
                    lights_off, brightness = room_lights_are_off(latest_snapshots)
                    if lights_off:
                        caption = "\n".join(
                            [
                                "Gym lights are now off, last person seen",
                                f"Room: {room_name}",
                                f"Vacant since: {format_display_timestamp(str(last_seen_at))}",
                                f"Checked at: {format_display_timestamp(latest_checked_at)}",
                                f"Sensibo devices on: {', '.join(active_pods)}",
                                "Camera brightness: " + ", ".join(f"{camera}={value}" for camera, value in brightness.items()),
                            ]
                        )
                        send_row_to_telegram_as_alert(state, row, caption)
                        runtime["alert_sent"] = True
                        with state.state_lock:
                            state.last_ac_watch_summary = {
                                "room_name": room_name,
                                "status": "lights_off_alert_sent",
                                "captured_at": latest_checked_at,
                                "vacant_since": last_seen_at,
                                "sensibo_pod_ids": active_pods,
                                "camera_ips": expected_cameras,
                                "brightness": brightness,
                                "followups": followup_info.get("followups", []),
                            }
                        continue
                send_ac_watch_room_alert(
                    state,
                    room_name,
                    expected_cameras,
                    str(last_seen_at),
                    latest_checked_at,
                    active_pods,
                    row,
                    latest_snapshots,
                )
                runtime["alert_sent"] = True
                with state.state_lock:
                    state.last_ac_watch_summary = {
                        "room_name": room_name,
                        "status": "alert_sent",
                        "captured_at": latest_checked_at,
                        "vacant_since": last_seen_at,
                        "sensibo_pod_ids": active_pods,
                        "camera_ips": expected_cameras,
                        "followups": followup_info.get("followups", []),
                    }
            continue

        if not ac_on:
            runtime["alert_sent"] = False
            with state.state_lock:
                state.last_ac_watch_summary = {
                    "room_name": room_name,
                    "status": "vacant_ac_off",
                    "captured_at": captured_at,
                    "vacant_since": last_seen_at,
                    "sensibo_pod_ids": observation.get("sensibo_pod_ids", []),
                    "camera_ips": observation.get("camera_ips", []),
                }


def confirm_runaway_dog(
    state: AppState,
    camera_ip: str,
) -> tuple[bool, dict[str, Any]]:
    followups: list[dict[str, Any]] = []
    successful_followups = 0
    for attempt in range(1, RUNAWAY_DOG_FOLLOWUP_COUNT + 1):
        time.sleep(RUNAWAY_DOG_FOLLOWUP_SECONDS)
        image_bytes = fetch_snapshot(camera_ip, state)
        if not image_bytes:
            followups.append({"attempt": attempt, "status": "fetch_failed"})
            continue
        captured_at = utc_now_iso()
        detections, _ = annotate_and_extract(state, camera_ip, captured_at, image_bytes)
        if detections is None:
            followups.append({"attempt": attempt, "status": "detect_failed"})
            continue
        summary = {
            "attempt": attempt,
            "status": "ok",
            "has_person": has_person_detection(detections),
            "has_dog": has_dog_detection(detections),
            "captured_at": captured_at,
        }
        successful_followups += 1
        followups.append(summary)
        if summary["has_person"]:
            return False, {"reason": "human_appeared", "followups": followups}
    if successful_followups < RUNAWAY_DOG_FOLLOWUP_COUNT:
        return False, {"reason": "inconclusive_followups", "followups": followups}
    return True, {"reason": "no_human_seen", "followups": followups}


def git_current_branch(repo_dir: Path) -> str:
    result = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
    )
    branch = result.stdout.strip()
    return branch or "main"


def discover_origin_head_branch(repo_dir: Path) -> str:
    result = subprocess.run(
        ["git", "ls-remote", "--symref", "origin", "HEAD"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return "main"
    for line in result.stdout.splitlines():
        if not line.startswith("ref:"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        ref_name = parts[1].strip()
        if ref_name.startswith("refs/heads/"):
            branch = ref_name.removeprefix("refs/heads/").strip()
            if branch:
                return branch
    return "main"


def bootstrap_repo_from_origin(repo_dir: Path, repo_url: str) -> tuple[bool, str]:
    commands = [
        ["git", "init"],
        ["git", "remote", "remove", "origin"],
        ["git", "remote", "add", "origin", repo_url],
        ["git", "fetch", "origin", "--prune"],
    ]
    for command in commands:
        result = subprocess.run(command, cwd=repo_dir, capture_output=True, text=True)
        # Removing missing origin is expected on first bootstrap.
        if command[:3] == ["git", "remote", "remove"] and result.returncode != 0:
            continue
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "git bootstrap failed").strip()[:1000]
            return False, detail

    branch = discover_origin_head_branch(repo_dir)
    checkout = subprocess.run(
        ["git", "checkout", "-B", branch, f"origin/{branch}", "--force"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
    )
    if checkout.returncode != 0:
        detail = (checkout.stderr or checkout.stdout or "git checkout failed").strip()[:1000]
        return False, detail

    reset = subprocess.run(
        ["git", "reset", "--hard", f"origin/{branch}"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
    )
    if reset.returncode != 0:
        detail = (reset.stderr or reset.stdout or "git reset failed").strip()[:1000]
        return False, detail

    clean = subprocess.run(
        ["git", "clean", "-fd"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
    )
    if clean.returncode != 0:
        detail = (clean.stderr or clean.stdout or "git clean failed").strip()[:1000]
        return False, detail

    return True, branch


def update_script_from_public_url(script_path: Path, source_url: str) -> tuple[bool, str]:
    request = urllib.request.Request(source_url, headers={"User-Agent": "single-script-nvr-updater/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read()
    except urllib.error.URLError as exc:
        return False, f"download failed: {exc}"
    except TimeoutError as exc:
        return False, f"download timed out: {exc}"

    if not payload:
        return False, "downloaded file was empty"

    try:
        decoded = payload.decode("utf-8")
    except UnicodeDecodeError:
        return False, "downloaded file is not valid UTF-8 text"

    if "def github_update_and_restart_worker(" not in decoded:
        return False, "downloaded file does not look like nvr_service.py"

    temp_path = script_path.with_suffix(script_path.suffix + ".tmp")
    try:
        temp_path.write_text(decoded, encoding="utf-8")
        temp_path.replace(script_path)
    except OSError as exc:
        return False, f"failed to replace script: {exc}"
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
    return True, "script updated from public URL"


def schedule_github_update_and_restart(state: AppState) -> str:
    attempt_id = f"update-restart-{int(time.time() * 1000)}"
    requested_status = {
        "action": "update_restart",
        "attempt_id": attempt_id,
        "status": "requested",
        "requested_at": utc_now_iso(),
        "message": "GitHub update and restart requested.",
    }
    with state.state_lock:
        state.last_system_action = requested_status
        state.write_update_restart_status(requested_status)
    worker = threading.Thread(target=github_update_and_restart_worker, args=(state, attempt_id), daemon=True)
    worker.start()
    return attempt_id


def github_update_and_restart_worker(state: AppState, attempt_id: str) -> None:
    time.sleep(1.0)
    started_at = utc_now_iso()
    repo_dir = state.base_dir
    used_public_script_update = False
    if not (repo_dir / ".git").exists():
        script_url = os.environ.get("NVR_SERVICE_PY_URL", "").strip()
        if script_url:
            script_ok, script_detail = update_script_from_public_url(Path(__file__).resolve(), script_url)
            if not script_ok:
                with state.state_lock:
                    failure = {
                        "action": "update_restart",
                        "attempt_id": attempt_id,
                        "status": "failed",
                        "started_at": started_at,
                        "finished_at": utc_now_iso(),
                        "message": f"Public script update failed: {script_detail}",
                    }
                    state.last_system_action = failure
                    state.write_update_restart_status(failure)
                return
            used_public_script_update = True

        repo_url = os.environ.get("NVR_GIT_REPO_URL", "").strip() or os.environ.get("GIT_REPO_URL", "").strip()
        if not repo_url and not used_public_script_update:
            with state.state_lock:
                failure = {
                    "action": "update_restart",
                    "attempt_id": attempt_id,
                    "status": "failed",
                    "started_at": started_at,
                    "finished_at": utc_now_iso(),
                    "message": "No git repo found. Set NVR_SERVICE_PY_URL for direct script update or NVR_GIT_REPO_URL for force clone bootstrap.",
                }
                state.last_system_action = failure
                state.write_update_restart_status(failure)
            return

        if repo_url:
            boot_ok, boot_detail = bootstrap_repo_from_origin(repo_dir, repo_url)
            if not boot_ok:
                with state.state_lock:
                    failure = {
                        "action": "update_restart",
                        "attempt_id": attempt_id,
                        "status": "failed",
                        "started_at": started_at,
                        "finished_at": utc_now_iso(),
                        "message": f"Force clone bootstrap failed: {boot_detail}",
                    }
                    state.last_system_action = failure
                    state.write_update_restart_status(failure)
                return
    if not state.restart_command:
        with state.state_lock:
            failure = {
                "action": "update_restart",
                "attempt_id": attempt_id,
                "status": "failed",
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "message": "Restart command is not configured.",
            }
            state.last_system_action = failure
            state.write_update_restart_status(failure)
        return

    branch = "public-script"
    if (repo_dir / ".git").exists():
        branch = git_current_branch(repo_dir)
        pull_result = subprocess.run(
            ["git", "pull", "--ff-only", "origin", branch],
            cwd=repo_dir,
            capture_output=True,
            text=True,
        )
        if pull_result.returncode != 0:
            with state.state_lock:
                failure = {
                    "action": "update_restart",
                    "attempt_id": attempt_id,
                    "status": "failed",
                    "started_at": started_at,
                    "finished_at": utc_now_iso(),
                    "message": (pull_result.stderr or pull_result.stdout or "git pull failed").strip()[:1000],
                }
                state.last_system_action = failure
                state.write_update_restart_status(failure)
            return

    command_parts = [f"& {powershell_single_quote(part)}" if index == 0 else powershell_single_quote(part)
                     for index, part in enumerate(state.restart_command)]
    relaunch_script = (
        f"Start-Sleep -Seconds 3; "
        f"Set-Location -LiteralPath {powershell_single_quote(str(repo_dir))}; "
        + " ".join(command_parts)
    )
    creationflags = 0
    if hasattr(subprocess, "DETACHED_PROCESS"):
        creationflags |= subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
    if hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        creationflags |= subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]

    subprocess.Popen(
        ["powershell", "-NoProfile", "-Command", relaunch_script],
        cwd=str(repo_dir),
        creationflags=creationflags,
    )

    with state.state_lock:
        restarting = {
            "action": "update_restart",
            "attempt_id": attempt_id,
            "status": "restarting",
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "message": (
                "Updated nvr_service.py from public URL and scheduled restart."
                if used_public_script_update and not (repo_dir / ".git").exists()
                else f"Pulled latest changes from branch '{branch}' and scheduled restart."
            ),
        }
        state.last_system_action = restarting
        state.write_update_restart_status(restarting)

    state.stop_event.set()
    state.capture_event.set()
    if state.server is not None:
        threading.Thread(target=state.server.shutdown, daemon=True).start()


def run_capture_cycle(state: AppState) -> None:
    captured_at = utc_now_iso()
    with state.state_lock:
        state.last_cycle_started_at = captured_at

    summary = {
        "captured": 0,
        "failed_fetch": 0,
        "snapshots_saved": 0,
        "detections_saved": 0,
        "telegram_sent": 0,
        "telegram_failed": 0,
        "door_open_alerts": 0,
        "runaway_dog_candidates": 0,
        "runaway_dog_alerts": 0,
        "runaway_dog_ignored": 0,
        "puddle_alerts_sent": 0,
        "puddle_alerts_silenced": 0,
        "no_target_match": 0,
    }
    room_observations: dict[str, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=state.max_workers) as executor:
        futures = {executor.submit(fetch_snapshot, camera_ip, state): camera_ip for camera_ip in state.cameras}
        for future in as_completed(futures):
            camera_ip = futures[future]
            try:
                image_bytes = future.result()
            except Exception:
                image_bytes = None
            if not image_bytes:
                summary["failed_fetch"] += 1
                continue
            summary["captured"] += 1
            original_path = snapshot_storage_path(state.all_snapshots_dir, camera_ip, captured_at)
            original_saved_bytes = save_gallery_image(original_path, image_bytes)
            snapshot_id = state.db.insert_snapshot(
                camera_ip=camera_ip,
                captured_at=captured_at,
                image_path=str(original_path),
                file_size=len(original_saved_bytes),
            )
            summary["snapshots_saved"] += 1
            try:
                door_alert_result = process_door_open_monitoring(state, camera_ip, captured_at, original_saved_bytes)
                if door_alert_result is not None:
                    summary["door_open_alerts"] += 1
                    summary["telegram_sent"] += 1
            except Exception:
                summary["telegram_failed"] += 1
            detections, annotated_bytes = annotate_and_extract(state, camera_ip, captured_at, image_bytes)
            if detections is None:
                summary["failed_fetch"] += 1
                continue
            try:
                collect_ac_watch_observation(
                    state,
                    room_observations,
                    camera_ip,
                    captured_at,
                    detections,
                    None,
                )
            except Exception as exc:
                with state.state_lock:
                    state.last_ac_watch_summary = {
                        "camera_ip": camera_ip,
                        "status": "error",
                        "captured_at": captured_at,
                        "message": str(exc)[:500],
                    }
            if not detections:
                summary["no_target_match"] += 1
                continue
            labels = sorted({det["class_name"] for det in detections})
            pooping_alert = any(
                det["class_name"] == "dog" and det.get("pooping_likely")
                for det in detections
            )
            puddle_alert = any(det["class_name"] == PUDDLE_CLASS_NAME for det in detections)
            runaway_dog_candidate = is_runaway_dog_candidate(detections)
            annotated_path = snapshot_storage_path(
                state.detected_snapshots_dir,
                camera_ip,
                captured_at,
                suffix="_detected.jpg",
            )
            save_gallery_image(annotated_path, annotated_bytes or image_bytes)
            state.db.update_snapshot_detection_status(snapshot_id, len(detections), json.dumps(labels))
            detection_id = state.db.insert_detection(
                snapshot_id=snapshot_id,
                camera_ip=camera_ip,
                captured_at=captured_at,
                labels_json=json.dumps(labels),
                detections_json=json.dumps(detections),
                original_path=str(original_path),
                annotated_path=str(annotated_path),
                original_image=b"",
                annotated_image=b"",
            )
            summary["detections_saved"] += 1
            telegram_auto_sent = False
            if has_person_detection(detections):
                try:
                    collect_ac_watch_observation(
                        state,
                        room_observations,
                        camera_ip,
                        captured_at,
                        detections,
                        detection_id,
                    )
                except Exception as exc:
                    with state.state_lock:
                        state.last_ac_watch_summary = {
                            "camera_ip": camera_ip,
                            "status": "error",
                            "captured_at": captured_at,
                            "message": str(exc)[:500],
                        }
            if ENABLE_RUNAWAY_DOG_ALERTS and state.telegram_is_configured() and runaway_dog_candidate:
                summary["runaway_dog_candidates"] += 1
                try:
                    should_alert, followup_info = confirm_runaway_dog(state, camera_ip)
                    if should_alert:
                        detection_row = state.db.get_detection(detection_id)
                        if detection_row is not None:
                            send_runaway_dog_alert(state, detection_row)
                            telegram_auto_sent = True
                        summary["runaway_dog_alerts"] += 1
                        summary["telegram_sent"] += 1
                    else:
                        summary["runaway_dog_ignored"] += 1
                    with state.state_lock:
                        state.last_system_action = {
                            "action": "runaway_dog_check",
                            "status": "completed",
                            "camera_ip": camera_ip,
                            "captured_at": captured_at,
                            "result": followup_info["reason"],
                            "followups": followup_info["followups"],
                        }
                except Exception as exc:
                    summary["telegram_failed"] += 1
                    with state.state_lock:
                        state.last_system_action = {
                            "action": "runaway_dog_check",
                            "status": "error",
                            "camera_ip": camera_ip,
                            "captured_at": captured_at,
                            "message": str(exc)[:500],
                        }
            if state.telegram_is_configured() and pooping_alert and not telegram_auto_sent:
                try:
                    send_dog_pooping_gif_alert(
                        state,
                        detection_id=detection_id,
                        camera_ip=camera_ip,
                        captured_at=captured_at,
                        details=detections,
                        initial_frame_bytes=annotated_bytes or image_bytes,
                    )
                    summary["telegram_sent"] += 1
                except Exception:
                    summary["telegram_failed"] += 1
            if state.telegram_is_configured() and puddle_alert:
                puddle_state = state.get_puddle_alert_state().get(camera_ip, {})
                if puddle_state.get("silenced"):
                    summary["puddle_alerts_silenced"] += 1
                else:
                    try:
                        puddle_row = state.db.get_detection(detection_id)
                        if puddle_row is not None:
                            send_puddle_alert(state, puddle_row)
                            summary["telegram_sent"] += 1
                            summary["puddle_alerts_sent"] += 1
                    except Exception:
                        summary["telegram_failed"] += 1

    try:
        evaluate_ac_watch_rooms(state, room_observations)
    except Exception as exc:
        with state.state_lock:
            state.last_ac_watch_summary = {
                "status": "error",
                "captured_at": captured_at,
                "message": str(exc)[:500],
            }

    cleanup_old_snapshots_if_needed(state)
    with state.state_lock:
        state.last_cycle_finished_at = utc_now_iso()
        state.last_cycle_summary = summary


def capture_loop(state: AppState) -> None:
    next_run_at = time.monotonic()
    while not state.stop_event.is_set():
        cycle_started = time.monotonic()
        run_capture_cycle(state)
        period_seconds = max(1, state.get_period_seconds())
        next_run_at = max(next_run_at + period_seconds, cycle_started + period_seconds)
        wait_seconds = max(0.0, next_run_at - time.monotonic())
        fired = state.capture_event.wait(timeout=wait_seconds)
        if fired:
            state.capture_event.clear()
            next_run_at = time.monotonic()


class NvrRequestHandler(BaseHTTPRequestHandler):
    server_version = "SingleScriptNVR/1.0"

    @property
    def state(self) -> AppState:
        return self.server.state  # type: ignore[attr-defined]

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        payload = self.rfile.read(length)
        return json.loads(payload.decode("utf-8")) if payload else {}

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        payload: bytes,
        content_type: str,
        status: int = 200,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)

    def _send_html(self, html: str) -> None:
        self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            self._send_html(render_index(self.state, query))
            return
        if parsed.path == "/api/status":
            self._send_json(self.state.status())
            return
        if parsed.path == "/api/system/update-restart-status":
            requested_attempt_id = query.get("attempt_id", [""])[0].strip()
            payload = self.state.read_update_restart_status()
            if requested_attempt_id and payload.get("attempt_id") != requested_attempt_id:
                self._send_json({"status": "unknown", "attempt_id": requested_attempt_id})
                return
            self._send_json(payload or {"status": "idle"})
            return
        if parsed.path == "/api/slider-history":
            view_mode = query.get("view", ["detected"])[0]
            if view_mode not in {"detected", "all"}:
                view_mode = "detected"
            date_value = query.get("date", [""])[0] or None
            slider_slot = query.get("slot", [""])[0] or None
            camera_ip = query.get("camera_ip", [""])[0] or None
            cameras = sorted(set(self.state.cameras) | set(self.state.db.camera_list("snapshots")))
            display_cameras = [camera_ip] if camera_ip else cameras
            puddle_alert_state = self.state.get_puddle_alert_state()
            histories = build_slider_histories(
                self.state,
                view_mode=view_mode,
                slider_date_value=date_value,
                slider_slot=slider_slot,
                camera_ip=camera_ip,
                display_cameras=display_cameras,
                puddle_alert_state=puddle_alert_state,
            )
            self._send_json({"histories": histories})
            return
        if parsed.path == "/api/detections":
            offset = int(query.get("offset", ["0"])[0])
            limit = min(200, max(1, int(query.get("limit", ["40"])[0])))
            rows = self.state.db.list_detections(
                date_value=query.get("date", [""])[0] or None,
                camera_ip=query.get("camera_ip", [""])[0] or None,
                offset=offset,
                limit=limit,
            )
            payload = {
                "detections": [
                    {
                        "id": row["id"],
                        "camera_ip": row["camera_ip"],
                        "captured_at": row["captured_at"],
                        "labels": json.loads(row["labels_json"]),
                        "detections": json.loads(row["detections_json"]),
                        "sent_at": row["sent_at"],
                        "telegram_sent_at": row["telegram_sent_at"],
                    }
                    for row in rows
                ]
            }
            self._send_json(payload)
            return
        if parsed.path == "/api/snapshots":
            offset = int(query.get("offset", ["0"])[0])
            limit = min(200, max(1, int(query.get("limit", ["40"])[0])))
            rows = self.state.db.list_snapshots(
                date_value=query.get("date", [""])[0] or None,
                camera_ip=query.get("camera_ip", [""])[0] or None,
                offset=offset,
                limit=limit,
            )
            self._send_json(
                {
                    "snapshots": [
                        {
                            "id": row["id"],
                            "camera_ip": row["camera_ip"],
                            "captured_at": row["captured_at"],
                            "image_path": row["image_path"],
                            "file_size": row["file_size"],
                            "detection_count": row["detection_count"],
                            "labels": json.loads(row["labels_json"]),
                        }
                        for row in rows
                    ]
                }
            )
            return
        if parsed.path == "/api/sensibo/pods":
            pods = sensibo_list_pods(self.state) if self.state.sensibo_is_configured() else []
            self._send_json({"pods": pods})
            return
        if parsed.path.startswith("/image/detection/"):
            detection_id = int(parsed.path.split("/")[-1])
            row = self.state.db.get_detection(detection_id)
            if row is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Detection not found")
                return
            kind = query.get("kind", ["annotated"])[0]
            payload = read_image_variant(
                row["annotated_path"] if kind != "original" else row["original_path"],
                row["annotated_image"] if kind != "original" else row["original_image"],
                thumbnail=query.get("thumb", ["0"])[0] == "1",
            )
            if payload is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Image file not found")
                return
            self._send_bytes(payload, "image/jpeg")
            return
        if parsed.path.startswith("/image/snapshot/"):
            snapshot_id = int(parsed.path.split("/")[-1])
            row = self.state.db.get_snapshot(snapshot_id)
            if row is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Snapshot not found")
                return
            if query.get("thumb", ["0"])[0] != "1" and query.get("raw", ["0"])[0] != "1":
                self._send_html(render_snapshot_annotation_page(self.state, row))
                return
            payload = read_image_variant(
                row["image_path"],
                None,
                thumbnail=query.get("thumb", ["0"])[0] == "1",
            )
            if payload is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Image file not found")
                return
            self._send_bytes(payload, "image/jpeg")
            return
        if parsed.path.startswith("/video/detection/"):
            detection_id = int(parsed.path.split("/")[-1])
            row = self.state.db.get_detection(detection_id)
            if row is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Detection not found")
                return
            details = json.loads(row["detections_json"])
            if not any(item.get("class_name") == "person" for item in details):
                self.send_error(HTTPStatus.BAD_REQUEST, "This detection does not include a person")
                return
            try:
                explicit_channel: int | None = None
                if query.get("channel"):
                    explicit_channel = int(query.get("channel", [""])[0])
                    if explicit_channel < 0:
                        raise ValueError("channel must be >= 0")
                start_at = parse_timestamp(row["captured_at"]).astimezone(DISPLAY_TIMEZONE)
                payload, content_type, _, _ = capture_camera_video_for_time(
                    self.state,
                    row["camera_ip"],
                    start_at,
                    duration_seconds=PERSON_CLIP_SECONDS,
                    explicit_channel=explicit_channel,
                )
            except Exception as exc:
                self.send_error(HTTPStatus.BAD_GATEWAY, str(exc))
                return
            filename = f"{row['camera_ip'].replace('.', '-')}_{row['captured_at'].replace(':', '').replace('-', '').replace('T', '_').replace('Z', '')}.mp4"
            self._send_bytes(
                payload,
                content_type,
                extra_headers={"Content-Disposition": f'inline; filename="{filename}"'},
            )
            return
        if parsed.path == "/video/playback":
            camera_ip = normalize_camera_reference(query.get("camera_ip", [""])[0])
            if not camera_ip:
                self.send_error(HTTPStatus.BAD_REQUEST, "camera_ip is required")
                return
            start_at = parse_dashboard_datetime_local(query.get("start_at", [""])[0])
            if start_at is None:
                self.send_error(HTTPStatus.BAD_REQUEST, "start_at must be in datetime-local format")
                return
            try:
                duration_seconds = max(
                    1,
                    min(MAX_VIDEO_CLIP_SECONDS, int(query.get("duration", [str(PERSON_CLIP_SECONDS)])[0])),
                )
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST, "duration must be an integer")
                return
            try:
                payload, content_type, _, _ = capture_camera_video_for_time(
                    self.state,
                    camera_ip,
                    start_at,
                    duration_seconds=duration_seconds,
                )
            except Exception as exc:
                self.send_error(HTTPStatus.BAD_GATEWAY, str(exc))
                return
            filename = f"{camera_ip.replace('.', '-')}_{start_at.strftime('%Y%m%d_%H%M%S')}_{duration_seconds}s.mp4"
            self._send_bytes(
                payload,
                content_type,
                extra_headers={"Content-Disposition": f'inline; filename="{filename}"'},
            )
            return
        if parsed.path.startswith("/image/"):
            detection_id = int(parsed.path.split("/")[-1])
            row = self.state.db.get_detection(detection_id)
            if row is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Detection not found")
                return
            payload = read_image_payload(row["annotated_path"], row["annotated_image"])
            if payload is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Image file not found")
                return
            self._send_bytes(payload, "image/jpeg")
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Route not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/api/snapshot/label":
                payload = self._read_json()
                raw_labels = payload.get("labels", [])
                if not isinstance(raw_labels, list):
                    raise ValueError("labels must be a list")
                result = self.state.save_manual_labels_for_snapshot(
                    int(payload.get("snapshot_id", 0)),
                    raw_labels,
                )
                self._send_json({"saved": result, "status": self.state.status()})
                return
            if parsed.path == "/api/detection/false-positive":
                payload = self._read_json()
                result = self.state.mark_snapshot_as_false_detection(int(payload.get("detection_id", 0)))
                self._send_json({"updated": result, "status": self.state.status()})
                return
            if parsed.path == "/api/config":
                payload = self._read_json()
                updated: dict[str, Any] = {}
                if "period_seconds" in payload:
                    updated["period_seconds"] = self.state.set_period_seconds(int(payload["period_seconds"]))
                if "webhook_url" in payload:
                    updated["webhook_url"] = self.state.set_webhook_url(str(payload["webhook_url"]))
                if "telegram_bot_token" in payload:
                    updated["telegram_bot_token_configured"] = bool(
                        self.state.set_telegram_bot_token(str(payload["telegram_bot_token"]))
                    )
                if "telegram_chat_id" in payload:
                    updated["telegram_chat_id"] = self.state.set_telegram_chat_id(str(payload["telegram_chat_id"]))
                if "camera_ntp_server" in payload:
                    updated["camera_ntp_server"] = self.state.set_camera_ntp_server(str(payload["camera_ntp_server"]))
                if "ac_watch_room_name" in payload:
                    camera_ips = [
                        str(item).strip()
                        for item in payload.get("ac_watch_camera_ips", [])
                        if str(item).strip()
                    ]
                    sensibo_pod_ids = [
                        str(item).strip()
                        for item in payload.get("ac_watch_sensibo_pod_ids", [])
                        if str(item).strip()
                    ]
                    self.state.update_ac_watch_room(
                        str(payload["ac_watch_room_name"]),
                        enabled=bool(payload.get("ac_watch_enabled")),
                        camera_ips=camera_ips,
                        sensibo_pod_ids=sensibo_pod_ids,
                        vacancy_seconds=int(payload.get("ac_watch_vacancy_seconds", DEFAULT_AC_VACANCY_SECONDS)),
                    )
                    updated["ac_watch_config"] = self.state.get_ac_watch_config()
                if "manual_sort_view" in payload:
                    ids = [int(item) for item in payload.get("manual_sort_ids", [])]
                    updated["manual_sort_order"] = self.state.set_manual_sort_order_for_view(
                        str(payload["manual_sort_view"]),
                        ids,
                    )
                if "exclusion_camera_ip" in payload:
                    raw_zones = payload.get("exclusion_zones", [])
                    if isinstance(raw_zones, str):
                        raw_zones = json.loads(raw_zones or "[]")
                    if not isinstance(raw_zones, list):
                        raise ValueError("exclusion_zones must be a list")
                    updated["exclusion_zones"] = self.state.update_camera_exclusion_zones(
                        str(payload["exclusion_camera_ip"]),
                        raw_zones,
                    )
                self._send_json({"updated": updated, "status": self.state.status()})
                return
            if parsed.path == "/api/capture-now":
                self.state.request_capture_now()
                self._send_json({"status": "scheduled"})
                return
            if parsed.path == "/api/webhook/send":
                payload = self._read_json()
                result = send_detection_to_webhook(self.state, int(payload["detection_id"]))
                self._send_json(result)
                return
            if parsed.path == "/api/telegram/send":
                payload = self._read_json()
                result = send_detection_to_telegram(self.state, int(payload["detection_id"]))
                self._send_json(result)
                return
            if parsed.path == "/api/telegram/test":
                result = send_telegram_text(self.state, "NVR Telegram connection test successful.")
                self._send_json(result)
                return
            if parsed.path == "/api/storage/clear-oldest-days":
                result = self.state.clear_oldest_stored_days(days_to_clear=3)
                self._send_json({"result": result, "status": self.state.status()})
                return
            if parsed.path == "/api/system/update-restart":
                attempt_id = schedule_github_update_and_restart(self.state)
                self._send_json(
                    {
                        "status": "scheduled",
                        "attempt_id": attempt_id,
                        "message": "GitHub update and restart requested. The server will stop if the pull succeeds.",
                    }
                )
                return
            if parsed.path == "/api/system/rescan-nvr":
                schedule_rescan_nvrs(self.state)
                self._send_json(
                    {
                        "status": "scheduled",
                        "message": "NVR rescan started in the background.",
                    }
                )
                return
            if parsed.path == "/api/system/sync-camera-time":
                payload = self._read_json()
                ntp_server = self.state.set_camera_ntp_server(str(payload.get("camera_ntp_server", "")))
                schedule_sync_all_camera_times(self.state, ntp_server)
                self._send_json(
                    {
                        "status": "scheduled",
                        "message": f"Camera time sync started in the background using NTP server {ntp_server}.",
                        "camera_ntp_server": ntp_server,
                    }
                )
                return
        except urllib.error.HTTPError as exc:
            self._send_json({"error": f"HTTP error {exc.code}"}, status=502)
            return
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Route not found")

    def log_message(self, format: str, *args: Any) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {self.address_string()} {format % args}")


def render_snapshot_annotation_page(state: AppState, row: sqlite3.Row) -> str:
    snapshot_id = int(row["id"])
    image_bytes = read_image_payload(row["image_path"], None)
    if image_bytes is None:
        raise ValueError("Snapshot image file is no longer available")
    with Image.open(io.BytesIO(image_bytes)) as image:
        image_width, image_height = image.size
    saved_labels = state.load_manual_snapshot_labels(snapshot_id)
    snapshot_status = state.status()
    retrain_status = {
        "queue": snapshot_status.get("retrain_queue", {}),
        "last_system_action": snapshot_status.get("last_system_action", {}),
    }
    raw_image_href = f"/image/snapshot/{snapshot_id}?raw=1"
    class_options = "".join(
        f'<option value="{html_escape(name)}">{html_escape(name)}</option>'
        for name in MANUAL_TRAINING_CLASS_NAMES
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Annotate Snapshot {snapshot_id}</title>
  <style>
    :root {{ color-scheme: light; --bg: #f5f1ea; --panel: #fffaf1; --ink: #1f1d1a; --accent: #0e8f6f; --line: #d9cfbf; --warm: #c26a1b; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: Georgia, "Times New Roman", serif; color: var(--ink); background: linear-gradient(180deg, #faf7f1, var(--bg)); }}
    main {{ max-width: 1880px; margin: 0 auto; padding: 24px; display: grid; gap: 20px; }}
    .panel {{ background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 18px; box-shadow: 0 16px 40px rgba(40,31,18,.08); }}
    .meta {{ display: grid; gap: 8px; }}
    .layout {{ display: grid; grid-template-columns: minmax(0, 2.35fr) minmax(320px, .65fr); gap: 20px; align-items: start; }}
    .toolbar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: end; }}
    label {{ display: grid; gap: 6px; font-size: .95rem; }}
    input, select, button {{ width: 100%; padding: 10px 12px; border-radius: 10px; border: 1px solid var(--line); font: inherit; }}
    button {{ background: linear-gradient(135deg, var(--accent), #086854); color: white; border: none; cursor: pointer; width: auto; }}
    button.secondary {{ background: linear-gradient(135deg, var(--warm), #8e4b11); }}
    .viewer {{ position: relative; display: block; width: 100%; max-width: 100%; line-height: 0; user-select: none; }}
    .viewer img {{ display: block; width: 100%; max-width: 100%; max-height: min(76vh, 1180px); height: auto; margin: 0 auto; border-radius: 16px; border: 1px solid var(--line); object-fit: contain; }}
    @media (max-width: 1080px) {{ .viewer img {{ max-height: min(64vh, 900px); }} }}
    .overlay {{ position: absolute; inset: 0; width: 100%; height: 100%; cursor: crosshair; }}
    .overlay .saved-box {{ fill: rgba(14,143,111,.15); stroke: #0e8f6f; stroke-width: 2; }}
    .overlay .draft-box {{ fill: rgba(194,106,27,.15); stroke: #c26a1b; stroke-width: 2; stroke-dasharray: 8 6; }}
    .overlay text {{ font: 14px Georgia, serif; fill: #1f1d1a; paint-order: stroke; stroke: #fffaf1; stroke-width: 3; }}
    .list {{ display: grid; gap: 10px; max-height: 360px; overflow: auto; }}
    .list-item {{ border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; background: rgba(255,255,255,.7); }}
    .status-box {{ font-size: .92rem; white-space: pre-wrap; }}
    .hint {{ opacity: .78; font-size: .92rem; }}
    @media (max-width: 1080px) {{ .layout {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <main>
    <section class="panel meta">
      <div><strong>Snapshot {snapshot_id}</strong></div>
      <div>Camera: {html_escape(row["camera_ip"])}</div>
      <div>Captured: {html_escape(format_display_timestamp(row["captured_at"]))}</div>
      <div>Image size: {image_width} x {image_height}</div>
      <div><a href="{html_escape(raw_image_href)}" target="_blank">Open raw image</a></div>
    </section>
    <section class="layout">
      <section class="panel">
        <div class="toolbar">
          <label>Object type
            <select id="class-name">{class_options}</select>
          </label>
          <button type="button" class="secondary" onclick="undoLastLabel()">Undo last box</button>
          <button type="button" class="secondary" onclick="clearAllLabels()">Clear all</button>
          <button type="button" onclick="saveLabels()">Save labels and retrain</button>
        </div>
        <p class="hint">Drag on the image to draw a rectangle. Each new box uses the currently selected object type.</p>
        <div class="viewer" id="viewer">
          <img id="snapshot-image" src="{html_escape(raw_image_href)}" alt="Snapshot {snapshot_id}" />
          <svg id="overlay" class="overlay" viewBox="0 0 {image_width} {image_height}" preserveAspectRatio="none"></svg>
        </div>
      </section>
      <aside class="panel">
        <h2 style="margin-top:0;">Labels</h2>
        <div id="label-list" class="list"></div>
        <h2>Retrain status</h2>
        <div class="status-box" id="retrain-status">{html_escape(json.dumps(retrain_status, indent=2))}</div>
      </aside>
    </section>
  </main>
  <script>
    const SNAPSHOT_ID = {snapshot_id};
    const NATURAL_WIDTH = {image_width};
    const NATURAL_HEIGHT = {image_height};
    const initialLabels = {json.dumps(saved_labels)};
    const overlay = document.getElementById('overlay');
    const image = document.getElementById('snapshot-image');
    const labelList = document.getElementById('label-list');
    const retrainStatus = document.getElementById('retrain-status');
    const classSelect = document.getElementById('class-name');
    let labels = initialLabels.map((item) => ({{ ...item }}));
    let draft = null;
    let dragStart = null;

    function clamp(value, min, max) {{
      return Math.max(min, Math.min(max, value));
    }}

    function pointerToImageCoords(event) {{
      const rect = overlay.getBoundingClientRect();
      const x = clamp(((event.clientX - rect.left) / rect.width) * NATURAL_WIDTH, 0, NATURAL_WIDTH);
      const y = clamp(((event.clientY - rect.top) / rect.height) * NATURAL_HEIGHT, 0, NATURAL_HEIGHT);
      return {{ x, y }};
    }}

    function resizeOverlayToImage() {{
      const rect = image.getBoundingClientRect();
      overlay.setAttribute('viewBox', `0 0 ${{NATURAL_WIDTH}} ${{NATURAL_HEIGHT}}`);
      overlay.setAttribute('width', String(rect.width));
      overlay.setAttribute('height', String(rect.height));
    }}

    function labelToBox(label) {{
      const width = label.width * NATURAL_WIDTH;
      const height = label.height * NATURAL_HEIGHT;
      return {{
        x: (label.x_center * NATURAL_WIDTH) - (width / 2),
        y: (label.y_center * NATURAL_HEIGHT) - (height / 2),
        width,
        height
      }};
    }}

    function renderLabels() {{
      overlay.innerHTML = '';
      labels.forEach((label, index) => {{
        const box = labelToBox(label);
        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', String(box.x));
        rect.setAttribute('y', String(box.y));
        rect.setAttribute('width', String(box.width));
        rect.setAttribute('height', String(box.height));
        rect.setAttribute('class', 'saved-box');
        overlay.appendChild(rect);
        const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        text.setAttribute('x', String(box.x + 6));
        text.setAttribute('y', String(Math.max(16, box.y + 18)));
        text.textContent = `${{index + 1}}. ${{label.class_name}}`;
        overlay.appendChild(text);
      }});
      if (draft) {{
        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', String(draft.x));
        rect.setAttribute('y', String(draft.y));
        rect.setAttribute('width', String(draft.width));
        rect.setAttribute('height', String(draft.height));
        rect.setAttribute('class', 'draft-box');
        overlay.appendChild(rect);
      }}
      labelList.innerHTML = '';
      if (labels.length === 0) {{
        labelList.innerHTML = '<div class="list-item">No labels saved yet.</div>';
        return;
      }}
      labels.forEach((label, index) => {{
        const box = labelToBox(label);
        const item = document.createElement('div');
        item.className = 'list-item';
        item.textContent = `${{index + 1}}. ${{label.class_name}} | x=${{box.x.toFixed(0)}}, y=${{box.y.toFixed(0)}}, w=${{box.width.toFixed(0)}}, h=${{box.height.toFixed(0)}}`;
        labelList.appendChild(item);
      }});
    }}

    function undoLastLabel() {{
      labels.pop();
      renderLabels();
    }}

    function clearAllLabels() {{
      labels = [];
      renderLabels();
    }}

    overlay.addEventListener('pointerdown', (event) => {{
      dragStart = pointerToImageCoords(event);
      draft = {{ x: dragStart.x, y: dragStart.y, width: 0, height: 0 }};
      overlay.setPointerCapture(event.pointerId);
      renderLabels();
    }});

    overlay.addEventListener('pointermove', (event) => {{
      if (!dragStart) return;
      const point = pointerToImageCoords(event);
      const x = Math.min(dragStart.x, point.x);
      const y = Math.min(dragStart.y, point.y);
      draft = {{
        x,
        y,
        width: Math.abs(point.x - dragStart.x),
        height: Math.abs(point.y - dragStart.y),
      }};
      renderLabels();
    }});

    overlay.addEventListener('pointerup', (event) => {{
      if (!dragStart || !draft) return;
      overlay.releasePointerCapture(event.pointerId);
      if (draft.width >= 4 && draft.height >= 4) {{
        labels.push({{
          class_name: classSelect.value,
          x_center: (draft.x + draft.width / 2) / NATURAL_WIDTH,
          y_center: (draft.y + draft.height / 2) / NATURAL_HEIGHT,
          width: draft.width / NATURAL_WIDTH,
          height: draft.height / NATURAL_HEIGHT,
        }});
      }}
      dragStart = null;
      draft = null;
      renderLabels();
    }});

    overlay.addEventListener('pointercancel', () => {{
      dragStart = null;
      draft = null;
      renderLabels();
    }});

    image.addEventListener('load', () => {{
      resizeOverlayToImage();
      renderLabels();
    }});
    window.addEventListener('resize', () => {{
      resizeOverlayToImage();
      renderLabels();
    }});
    resizeOverlayToImage();

    async function saveLabels() {{
      const response = await fetch('/api/snapshot/label', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          snapshot_id: SNAPSHOT_ID,
          labels
        }})
      }});
      const data = await response.json();
      if (!response.ok) {{
        alert('Error: ' + (data.error || 'unable to save labels'));
        return;
      }}
      retrainStatus.textContent = JSON.stringify(data.status.last_system_action || data.saved || data, null, 2);
      alert(`Saved ${{data.saved.labels_saved}} labels. Retraining has been queued automatically.`);
    }}

    renderLabels();
  </script>
</body>
</html>"""


def render_index(state: AppState, query: dict[str, list[str]]) -> str:
    view_mode = query.get("view", ["detected"])[0]
    if view_mode not in {"detected", "all"}:
        view_mode = "detected"
    date_value = query.get("date", [""])[0] or None
    camera_ip = query.get("camera_ip", [""])[0] or None
    dates = state.db.available_dates("snapshots" if view_mode == "all" else "detections")
    cameras = sorted(set(state.cameras) | set(state.db.camera_list("snapshots")))
    status = state.status()
    manual_sort_order = status.get("manual_sort_order", {})
    puddle_alert_state = status.get("puddle_alert_state", {})
    show_all_cameras = query.get("all_cameras", ["0"])[0].strip().lower() in {"1", "true", "yes", "on"}
    initial_camera_limit = 24
    if camera_ip:
        display_cameras = [camera_ip]
    else:
        preferred_seed = [
            camera for camera in manual_sort_order.get("preferred_camera_order", [])
            if camera in cameras
        ]
        remaining_seed = [camera for camera in cameras if camera not in set(preferred_seed)]
        seeded_cameras = preferred_seed + remaining_seed
        if show_all_cameras or len(seeded_cameras) <= initial_camera_limit:
            display_cameras = seeded_cameras
        else:
            display_cameras = seeded_cameras[:initial_camera_limit]
    slider_date_value = date_value or (dates[0] if dates else None)
    query_start_utc: str | None = None
    query_end_utc: str | None = None
    if slider_date_value:
        query_start_utc, query_end_utc = day_bounds_utc(slider_date_value)
    detections = state.db.latest_detections_by_camera(
        camera_ips=display_cameras,
        captured_at_start=query_start_utc,
        captured_at_end=query_end_utc,
    )
    snapshots = state.db.latest_snapshots_by_camera(
        camera_ips=display_cameras,
        captured_at_start=query_start_utc,
        captured_at_end=query_end_utc,
    )
    detections = apply_manual_order(detections, manual_sort_order.get("detected", []))
    snapshots = apply_manual_order(snapshots, manual_sort_order.get("all", []))
    # Avoid blocking the dashboard render on external Sensibo API latency.
    sensibo_pods = []
    ac_watch_config = status.get("ac_watch_config", {})
    snapshot_latest_ids: dict[str, int] = {}
    for row in snapshots:
        snapshot_latest_ids.setdefault(row["camera_ip"], int(row["id"]))
    rows_for_view = detections if view_mode == "detected" else snapshots
    camera_histories: dict[str, list[dict[str, Any]]] = {camera: [] for camera in display_cameras}
    for row in rows_for_view:
        if row["camera_ip"] not in camera_histories:
            continue
        if view_mode == "detected":
            details = json.loads(row["detections_json"])
            labels = ", ".join(json.loads(row["labels_json"])) or "none"
            summary = ", ".join(
                f"{item['class_name']} #{item['track_id']} ({item['confidence']:.2f})"
                for item in details
            ) or "none"
            pooping_alert = any(item.get("class_name") == "dog" and item.get("pooping_likely") for item in details)
            has_person = any(item.get("class_name") == "person" for item in details)
            puddle_alert = any(item.get("class_name") == PUDDLE_CLASS_NAME for item in details)
            puddle_state = puddle_alert_state.get(row["camera_ip"], {}) if puddle_alert else {}
            if puddle_alert:
                telegram_status = "silenced" if puddle_state.get("silenced") else (row["telegram_sent_at"] or "eligible")
            else:
                telegram_status = row["telegram_sent_at"] or ("requires 4-frame confirm" if pooping_alert else "blocked: no trigger")
            camera_histories[row["camera_ip"]].append(
                {
                    "id": int(row["id"]),
                    "captured_at": row["captured_at"],
                    "display_captured_at": format_display_timestamp(row["captured_at"]),
                    "img_src": f"/image/detection/{row['id']}?kind=annotated&thumb=1",
                    "open_href": f"/image/detection/{row['id']}?kind=annotated",
                    "original_href": f"/image/detection/{row['id']}?kind=original",
                    "labels": labels,
                    "summary": summary,
                    "webhook": row["sent_at"] or "not sent",
                    "pooping": "yes" if pooping_alert else "no",
                    "telegram": telegram_status,
                    "has_person": has_person,
                    "clip_href": f"/video/detection/{row['id']}" if has_person else "",
                    "annotate_href": f"/image/snapshot/{int(row['snapshot_id'])}" if int(row["snapshot_id"] or 0) > 0 else "",
                }
            )
        else:
            labels = ", ".join(json.loads(row["labels_json"])) or "none"
            camera_histories[row["camera_ip"]].append(
                {
                    "id": int(row["id"]),
                    "captured_at": row["captured_at"],
                    "display_captured_at": format_display_timestamp(row["captured_at"]),
                    "img_src": f"/image/snapshot/{row['id']}?thumb=1",
                    "open_href": f"/image/snapshot/{row['id']}",
                    "labels": labels,
                    "detection_count": int(row["detection_count"]),
                    "file_size_kb": round(row["file_size"] / 1024, 1),
                }
            )

    for entries in camera_histories.values():
        entries.sort(key=lambda item: item["captured_at"])

    sort_ids = manual_sort_order.get("all", [])
    preferred_camera_order = [
        camera for camera in manual_sort_order.get("preferred_camera_order", [])
        if camera in display_cameras
    ]
    preferred_camera_index = {camera: index for index, camera in enumerate(preferred_camera_order)}
    camera_sort_index: dict[str, int] = {}
    for camera in display_cameras:
        snapshot_id = snapshot_latest_ids.get(camera)
        if snapshot_id is not None and snapshot_id in sort_ids:
            camera_sort_index[camera] = sort_ids.index(snapshot_id)
    ordered_cameras = sorted(
        display_cameras,
        key=lambda item: (
            preferred_camera_index.get(item, 10 ** 5),
            camera_sort_index.get(item, 10 ** 6),
            item,
        ),
    )

    cards = []
    for camera in ordered_cameras:
        latest_entry = camera_histories.get(camera, [])[-1] if camera_histories.get(camera) else None
        if view_mode == "detected":
            if latest_entry is None:
                continue
            cards.append(
                f"""
                <article class="card" data-card-id="{latest_entry['id']}" data-camera-ip="{html_escape(camera)}">
                  <div class="thumb-wrap">
                    <a class="js-open-link" href="{html_escape(latest_entry['open_href'])}" target="_blank">
                      <img class="js-card-image" src="{html_escape(latest_entry['img_src'])}" alt="Detection {latest_entry['id']}" />
                    </a>
                    <div class="camera-badge">{html_escape(camera)}</div>
                  </div>
                  <div class="meta">
                    <div><strong class="js-captured-at">{html_escape(latest_entry['display_captured_at'])}</strong></div>
                    <div>Camera: <span class="js-camera-ip">{html_escape(camera)}</span></div>
                    <div>Labels: <span class="js-labels">{html_escape(latest_entry['labels'])}</span></div>
                    <div class="js-summary">{html_escape(latest_entry['summary'])}</div>
                    <div>Webhook: <span class="js-webhook">{html_escape(latest_entry['webhook'])}</span></div>
                    <div>Dog pooping heuristic: <span class="js-pooping">{html_escape(latest_entry['pooping'])}</span></div>
                    <div>Telegram: <span class="js-telegram">{html_escape(latest_entry['telegram'])}</span></div>
                    <div><a class="js-original-link" href="{html_escape(latest_entry['original_href'])}" target="_blank">Open original</a></div>
                    <div><a class="js-clip-link" href="{html_escape(latest_entry['clip_href']) if latest_entry.get('clip_href') else '#'}" target="_blank" style="display:{'' if latest_entry.get('has_person') else 'none'};">Retrieve live 10s video</a></div>
                    <div class="clip-debug js-clip-debug" style="display:{'' if latest_entry.get('has_person') else 'none'};">
                      <div>Debug playback channel</div>
                      <div class="clip-debug-row">
                        <input class="js-clip-channel" type="number" min="0" step="1" placeholder="channel" />
                        <button type="button" class="secondary" onclick="return openDebugClip(this)">Open debug playback</button>
                      </div>
                    </div>
                    <form data-detection-id="{latest_entry['id']}" onsubmit="return sendWebhook(event, Number(this.dataset.detectionId || 0));">
                      <button class="js-webhook-button" type="submit">Send snapshot</button>
                    </form>
                    <form data-detection-id="{latest_entry['id']}" onsubmit="return sendTelegram(event, Number(this.dataset.detectionId || 0));">
                      <button class="js-telegram-button" type="submit">Send to Telegram</button>
                    </form>
                    <a class="js-annotate-link tab" href="{html_escape(latest_entry['annotate_href']) if latest_entry.get('annotate_href') else '#'}" target="_blank" style="display:{'' if latest_entry.get('annotate_href') else 'none'};">Annotate labels</a>
                  </div>
                </article>
                """
            )
        else:
            if latest_entry is None:
                cards.append(
                    f"""
                    <article class="card" data-card-id="0" data-camera-ip="{html_escape(camera)}">
                      <div class="thumb-wrap">
                        <a class="js-open-link" href="#" target="_blank">
                          <img class="js-card-image" src="" alt="No snapshot available for {html_escape(camera)}" />
                        </a>
                        <div class="camera-badge">{html_escape(camera)}</div>
                      </div>
                      <div class="meta">
                        <div><strong class="js-captured-at">No snapshot available</strong></div>
                        <div>Camera: <span class="js-camera-ip">{html_escape(camera)}</span></div>
                        <div>Detections: <span class="js-detection-count">0</span></div>
                        <div>Labels: <span class="js-labels">none</span></div>
                        <div>Size: <span class="js-file-size">0 KB</span></div>
                      </div>
                    </article>
                    """
                )
                continue
            cards.append(
                f"""
                <article class="card" data-card-id="{latest_entry['id']}" data-camera-ip="{html_escape(camera)}">
                  <div class="thumb-wrap">
                    <a class="js-open-link" href="{html_escape(latest_entry['open_href'])}" target="_blank">
                      <img class="js-card-image" src="{html_escape(latest_entry['img_src'])}" alt="Snapshot {latest_entry['id']}" />
                    </a>
                    <div class="camera-badge">{html_escape(camera)}</div>
                  </div>
                  <div class="meta">
                    <div><strong class="js-captured-at">{html_escape(latest_entry['display_captured_at'])}</strong></div>
                    <div>Camera: <span class="js-camera-ip">{html_escape(camera)}</span></div>
                    <div>Detections: <span class="js-detection-count">{latest_entry['detection_count']}</span></div>
                    <div>Labels: <span class="js-labels">{html_escape(latest_entry['labels'])}</span></div>
                    <div>Size: <span class="js-file-size">{latest_entry['file_size_kb']} KB</span></div>
                  </div>
                </article>
                """
            )

    selected_date = date_value or ""
    selected_camera = camera_ip or ""
    camera_scope_note = ""
    show_all_link = ""
    if not selected_camera and not show_all_cameras and len(cameras) > len(display_cameras):
        camera_scope_note = f"Showing {len(display_cameras)} of {len(cameras)} cameras for faster loading."
        show_all_query = urllib.parse.urlencode(
            {
                "view": view_mode,
                "date": selected_date,
                "camera_ip": selected_camera,
                "all_cameras": "1",
            }
        )
        show_all_link = f'<a class="tab" href="/?{show_all_query}">Show all cameras</a>'
    playback_camera = selected_camera or (cameras[0] if cameras else "")
    playback_start_value = datetime.now(DISPLAY_TIMEZONE).strftime("%Y-%m-%dT%H:%M:%S")
    playback_duration_seconds = PERSON_CLIP_SECONDS
    date_options = ['<option value="">All dates</option>']
    for date_item in dates:
        selected = " selected" if date_item == selected_date else ""
        date_options.append(f'<option value="{html_escape(date_item)}"{selected}>{html_escape(date_item)}</option>')
    camera_options = ['<option value="">All cameras</option>']
    for camera in cameras:
        selected = " selected" if camera == selected_camera else ""
        camera_options.append(f'<option value="{html_escape(camera)}"{selected}>{html_escape(camera)}</option>')
    playback_camera_options = []
    for camera in cameras:
        selected = " selected" if camera == playback_camera else ""
        playback_camera_options.append(f'<option value="{html_escape(camera)}"{selected}>{html_escape(camera)}</option>')

    ac_watch_room_names = sorted(ac_watch_config.keys())
    ac_watch_room_options = ['<option value="">New room</option>']
    for room_name in ac_watch_room_names:
        ac_watch_room_options.append(f'<option value="{html_escape(room_name)}">{html_escape(room_name)}</option>')
    ac_watch_camera_options = []
    for camera in cameras:
        ac_watch_camera_options.append(f'<option value="{html_escape(camera)}">{html_escape(camera)}</option>')
    sensibo_pod_options = []
    for pod in sensibo_pods:
        sensibo_pod_options.append(
            f'<option value="{html_escape(pod["id"])}">{html_escape(pod["name"])} ({html_escape(pod["id"])})</option>'
        )

    detected_query = urllib.parse.urlencode({"view": "detected", "date": selected_date, "camera_ip": selected_camera, "all_cameras": "1" if show_all_cameras else "0"})
    all_query = urllib.parse.urlencode({"view": "all", "date": selected_date, "camera_ip": selected_camera, "all_cameras": "1" if show_all_cameras else "0"})
    active_detected = "tab active" if view_mode == "detected" else "tab"
    active_all = "tab active" if view_mode == "all" else "tab"
    heading = "Detected Pictures" if view_mode == "detected" else "All Retrieved Pictures"
    sort_button_html = (
        '<button id="custom-sort-toggle" type="button" class="secondary" onclick="toggleCustomSort()">'
        'Enable custom sorting</button>'
        if view_mode == "all"
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>NVR Viewer</title>
  <style>
    :root {{ color-scheme: light; --bg: #f3efe8; --panel: #fffaf1; --ink: #1f1d1a; --accent: #0e8f6f; --accent-2: #c26a1b; --line: #d9cfbf; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: Georgia, "Times New Roman", serif; color: var(--ink); background: radial-gradient(circle at top left, rgba(14,143,111,.18), transparent 28%), radial-gradient(circle at top right, rgba(194,106,27,.18), transparent 24%), linear-gradient(180deg, #faf7f1, var(--bg)); }}
    body.sidebar-open {{ overflow: hidden; }}
    header {{ padding: 24px; border-bottom: 1px solid var(--line); background: rgba(255,250,241,.92); backdrop-filter: blur(10px); position: sticky; top: 0; z-index: 2; display: grid; gap: 14px; }}
    h1 {{ margin: 0 0 8px; font-size: 2rem; }}
    .sub {{ opacity: .8; }}
    .header-top {{ display: grid; grid-template-columns: minmax(280px, 1.1fr) minmax(320px, 1.3fr); align-items: start; gap: 16px 20px; }}
    .header-actions {{ display: flex; align-items: flex-start; gap: 12px; flex-wrap: wrap; justify-content: flex-end; }}
    .header-nav {{ display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap; }}
    .header-tabs {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    .topbar-filter {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .topbar-filter label {{ display: flex; align-items: center; gap: 8px; }}
    .topbar-filter input[type=date] {{ width: auto; min-width: 170px; }}
    .topbar-filter input[type=datetime-local] {{ width: auto; min-width: 220px; }}
    .topbar-filter button {{ width: auto; }}
    .sidebar-toggle {{ width: auto; min-width: 180px; }}
    .layout {{ display: grid; grid-template-columns: 1fr; gap: 24px; padding: 24px; }}
    .panel {{ background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 18px; box-shadow: 0 16px 40px rgba(40,31,18,.08); }}
    .controls form, .panel form {{ display: grid; gap: 12px; }}
    .sidebar {{ position: fixed; top: 0; left: 0; width: min(360px, calc(100vw - 28px)); height: 100vh; overflow-y: auto; z-index: 20; transform: translateX(-105%); transition: transform .22s ease; border-radius: 0 18px 18px 0; }}
    .sidebar.open {{ transform: translateX(0); }}
    .sidebar-backdrop {{ position: fixed; inset: 0; background: rgba(31,29,26,.28); backdrop-filter: blur(4px); z-index: 19; display: none; }}
    .sidebar-backdrop.open {{ display: block; }}
    .sidebar-header {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 18px; }}
    .sidebar-header h2 {{ margin: 0; }}
    .sidebar-close {{ width: auto; }}
    label {{ display: grid; gap: 6px; font-size: .95rem; }}
    input, select, button {{ width: 100%; padding: 10px 12px; border-radius: 10px; border: 1px solid var(--line); font: inherit; }}
    button {{ background: linear-gradient(135deg, var(--accent), #086854); color: white; border: none; cursor: pointer; }}
    button.secondary {{ background: linear-gradient(135deg, var(--accent-2), #8e4b11); }}
    .tabs {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    .tab {{ text-decoration: none; padding: 10px 14px; border-radius: 999px; border: 1px solid var(--line); color: var(--ink); background: white; }}
    .tab.active {{ background: linear-gradient(135deg, var(--accent), #086854); color: white; border: none; }}
    .toolbar {{ display: grid; gap: 12px; margin-bottom: 18px; }}
    .toolbar-row {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }}
    .header-slider {{ max-width: 760px; }}
    .slider-box {{ background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 12px; box-shadow: 0 10px 24px rgba(40,31,18,.10); }}
    .slider-box input[type=range] {{ padding: 0; }}
    .slider-controls {{ display: flex; gap: 10px; align-items: center; margin-bottom: 8px; flex-wrap: wrap; }}
    .slider-controls button {{ width: auto; min-width: 92px; }}
    .slider-range-buttons {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }}
    .slider-range-btn {{ width: auto; min-width: 96px; padding: 8px 10px; border-radius: 999px; border: 1px solid var(--line); background: white; color: var(--ink); cursor: pointer; }}
    .slider-range-btn.active {{ background: linear-gradient(135deg, var(--accent), #086854); color: white; border: none; }}
    .dragging {{ opacity: .55; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; }}
    .card {{ overflow: hidden; background: var(--panel); border: 1px solid var(--line); border-radius: 18px; box-shadow: 0 16px 40px rgba(40,31,18,.08); }}
    .thumb-wrap {{ position: relative; }}
    .card img {{ width: 100%; display: block; aspect-ratio: 4 / 3; object-fit: cover; background: #ddd; }}
    .camera-badge {{ position: absolute; top: 10px; left: 10px; padding: 6px 10px; border-radius: 999px; background: rgba(31,29,26,.78); color: white; font-size: .82rem; letter-spacing: .02em; }}
    .meta {{ display: grid; gap: 6px; padding: 14px; font-size: .92rem; }}
    .clip-debug {{ display: grid; gap: 8px; }}
    .clip-debug-row {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
    .clip-debug-row input {{ width: 92px; }}
    .clip-debug-row button {{ width: auto; }}
    .nav {{ display: flex; gap: 12px; margin-top: 18px; }}
    .nav a {{ text-decoration: none; padding: 10px 12px; border-radius: 10px; background: white; border: 1px solid var(--line); color: var(--ink); }}
    @media (max-width: 1100px) {{ .header-top {{ grid-template-columns: 1fr; }} .header-actions {{ justify-content: flex-start; }} }}
    @media (max-width: 900px) {{ .layout {{ grid-template-columns: 1fr; }} header {{ position: static; }} .header-slider {{ max-width: none; }} .sidebar {{ width: calc(100vw - 16px); }} .header-nav {{ align-items: flex-start; }} }}
  </style>
  <script>
    const VIEW_MODE = {json.dumps(view_mode)};
    const SLIDER_DATE_VALUE = {json.dumps(slider_date_value or "")};
    const SLIDER_CAMERA_IP = {json.dumps(camera_ip or "")};
    const UPDATE_RESTART_STORAGE_KEY = 'nvrUpdateRestartAttempt';
    let sliderPlaybackTimer = null;
    let restartStatusTimer = null;
    function savePendingRestartAttempt(attemptId) {{
      try {{
        window.localStorage.setItem(UPDATE_RESTART_STORAGE_KEY, JSON.stringify({{
          attemptId,
          requestedAt: Date.now()
        }}));
      }} catch (_error) {{}}
    }}
    function loadPendingRestartAttempt() {{
      try {{
        const raw = window.localStorage.getItem(UPDATE_RESTART_STORAGE_KEY);
        return raw ? JSON.parse(raw) : null;
      }} catch (_error) {{
        return null;
      }}
    }}
    function clearPendingRestartAttempt() {{
      try {{
        window.localStorage.removeItem(UPDATE_RESTART_STORAGE_KEY);
      }} catch (_error) {{}}
      if (restartStatusTimer) {{
        window.clearTimeout(restartStatusTimer);
        restartStatusTimer = null;
      }}
    }}
    function scheduleRestartStatusPoll(attemptId, delayMs) {{
      if (!attemptId) return;
      if (restartStatusTimer) {{
        window.clearTimeout(restartStatusTimer);
      }}
      restartStatusTimer = window.setTimeout(() => pollRestartStatus(attemptId), delayMs);
    }}
    async function pollRestartStatus(attemptId) {{
      if (!attemptId) return;
      let response;
      try {{
        response = await fetch(`/api/system/update-restart-status?attempt_id=${{encodeURIComponent(attemptId)}}`, {{
          cache: 'no-store'
        }});
      }} catch (_error) {{
        scheduleRestartStatusPoll(attemptId, 1800);
        return;
      }}
      if (!response.ok) {{
        scheduleRestartStatusPoll(attemptId, 1800);
        return;
      }}
      const data = await response.json();
      const status = String(data.status || '');
      if (status === 'success') {{
        clearPendingRestartAttempt();
        alert(data.message || 'GitHub update and restart succeeded.');
        return;
      }}
      if (status === 'failed') {{
        clearPendingRestartAttempt();
        alert(data.message ? `GitHub update/restart failed: ${{data.message}}` : 'GitHub update/restart failed.');
        return;
      }}
      scheduleRestartStatusPoll(attemptId, 1800);
    }}
    function resumeRestartStatusPolling() {{
      const pending = loadPendingRestartAttempt();
      if (!pending || !pending.attemptId) return;
      scheduleRestartStatusPoll(String(pending.attemptId), 250);
    }}
    async function updateConfig(event) {{
      event.preventDefault();
      const form = event.target;
      const payload = {{
        period_seconds: Number(form.period_seconds.value),
        webhook_url: form.webhook_url.value,
        telegram_chat_id: form.telegram_chat_id.value,
        camera_ntp_server: form.camera_ntp_server.value
      }};
      if (form.telegram_bot_token.value.trim()) {{
        payload.telegram_bot_token = form.telegram_bot_token.value;
      }}
      const response = await fetch('/api/config', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(payload) }});
      const data = await response.json();
      alert(response.ok ? 'Saved config.' : ('Error: ' + (data.error || 'unknown error')));
      if (response.ok) window.location.reload();
    }}
    async function triggerCapture() {{
      const response = await fetch('/api/capture-now', {{ method: 'POST' }});
      const data = await response.json();
      alert(response.ok ? 'Capture requested.' : ('Error: ' + (data.error || 'unknown error')));
    }}
    async function sendWebhook(event, detectionId) {{
      event.preventDefault();
      const response = await fetch('/api/webhook/send', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify({{ detection_id: detectionId }}) }});
      const data = await response.json();
      alert(response.ok ? 'Snapshot sent to webhook.' : ('Error: ' + (data.error || 'unknown error')));
      if (response.ok) window.location.reload();
      return false;
    }}
    async function sendTelegram(event, detectionId) {{
      event.preventDefault();
      const response = await fetch('/api/telegram/send', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify({{ detection_id: detectionId }}) }});
      const data = await response.json();
      alert(response.ok ? 'Snapshot sent to Telegram.' : ('Error: ' + (data.error || 'unknown error')));
      if (response.ok) window.location.reload();
      return false;
    }}
    async function testTelegram() {{
      const response = await fetch('/api/telegram/test', {{ method: 'POST' }});
      const data = await response.json();
      alert(response.ok ? 'Telegram test message sent.' : ('Error: ' + (data.error || 'unknown error')));
    }}
    async function clearOldestStoredDays() {{
      const confirmed = window.confirm('Clear the oldest 3 stored days of snapshots and detections?');
      if (!confirmed) return;
      const response = await fetch('/api/storage/clear-oldest-days', {{ method: 'POST' }});
      const data = await response.json();
      if (!response.ok) {{
        alert('Error: ' + (data.error || 'unknown error'));
        return;
      }}
      const result = data.result || {{}};
      alert(result.message || 'Oldest stored days cleared.');
      window.location.reload();
    }}
    async function updateFromGitHub() {{
      const confirmed = window.confirm('Pull the latest version from GitHub and restart this server?');
      if (!confirmed) return;
      const response = await fetch('/api/system/update-restart', {{ method: 'POST' }});
      const data = await response.json();
      if (!response.ok) {{
        alert('Error: ' + (data.error || 'unknown error'));
        return;
      }}
      if (data.attempt_id) {{
        savePendingRestartAttempt(String(data.attempt_id));
        scheduleRestartStatusPoll(String(data.attempt_id), 900);
      }}
    }}
    async function rescanNvrs() {{
      const response = await fetch('/api/system/rescan-nvr', {{ method: 'POST' }});
      const data = await response.json();
      alert(response.ok ? (data.message || 'Rescan scheduled.') : ('Error: ' + (data.error || 'unknown error')));
      if (response.ok) window.location.reload();
    }}
    async function syncAllCameraTime() {{
      const input = document.getElementById('camera_ntp_server');
      const payload = {{
        camera_ntp_server: input ? input.value : ''
      }};
      const response = await fetch('/api/system/sync-camera-time', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify(payload)
      }});
      const data = await response.json();
      alert(response.ok ? (data.message || 'Camera time sync scheduled.') : ('Error: ' + (data.error || 'unknown error')));
      if (response.ok) window.location.reload();
    }}
    function openDebugClip(button) {{
      const card = button.closest('.card');
      const clipLink = card ? card.querySelector('.js-clip-link') : null;
      const input = card ? card.querySelector('.js-clip-channel') : null;
      const baseHref = clipLink ? clipLink.getAttribute('href') || '' : '';
      const rawChannel = input ? String(input.value || '').trim() : '';
      if (!baseHref || baseHref === '#') {{
        alert('No playback source is available for this card.');
        return false;
      }}
      if (!rawChannel) {{
        alert('Enter a channel number first.');
        return false;
      }}
      const channelNumber = Number(rawChannel);
      if (!Number.isInteger(channelNumber) || channelNumber < 0) {{
        alert('Channel must be a whole number 0 or greater.');
        return false;
      }}
      const separator = baseHref.includes('?') ? '&' : '?';
      window.open(baseHref + separator + 'channel=' + encodeURIComponent(String(channelNumber)), '_blank', 'noopener');
      return false;
    }}
    let customSortEnabled = false;
    let draggedCard = null;
    function cardsContainer() {{
      return document.getElementById('cards-grid');
    }}
    function currentCards() {{
      return Array.from(cardsContainer()?.querySelectorAll('.card') || []);
    }}
    function updateSortButton() {{
      const button = document.getElementById('custom-sort-toggle');
      if (!button) return;
      button.textContent = customSortEnabled ? 'Disable and save custom sorting' : 'Enable custom sorting';
    }}
    function setSortMode(enabled) {{
      customSortEnabled = enabled;
      currentCards().forEach((card) => {{
        card.draggable = enabled;
      }});
      updateSortButton();
    }}
    async function toggleCustomSort() {{
      if (!customSortEnabled) {{
        setSortMode(true);
        return;
      }}
      const payload = {{
        manual_sort_view: {json.dumps(view_mode)},
        manual_sort_ids: currentCards().map((card) => Number(card.dataset.cardId))
      }};
      const response = await fetch('/api/config', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify(payload)
      }});
      const data = await response.json();
      alert(response.ok ? 'Custom order saved.' : ('Error: ' + (data.error || 'unknown error')));
      if (response.ok) {{
        setSortMode(false);
      }}
    }}
    function attachDragHandlers() {{
      currentCards().forEach((card) => {{
        card.addEventListener('dragstart', () => {{
          if (!customSortEnabled) return;
          draggedCard = card;
          card.classList.add('dragging');
        }});
        card.addEventListener('dragend', () => {{
          card.classList.remove('dragging');
          draggedCard = null;
        }});
        card.addEventListener('dragover', (event) => {{
          if (!customSortEnabled) return;
          event.preventDefault();
        }});
        card.addEventListener('drop', (event) => {{
          if (!customSortEnabled || !draggedCard || draggedCard === card) return;
          event.preventDefault();
          const grid = cardsContainer();
          if (!grid) return;
          const cards = currentCards();
          const draggedIndex = cards.indexOf(draggedCard);
          const targetIndex = cards.indexOf(card);
          if (draggedIndex < targetIndex) {{
            grid.insertBefore(draggedCard, card.nextSibling);
          }} else {{
            grid.insertBefore(draggedCard, card);
          }}
        }});
      }});
    }}
    async function fetchSliderHistories(slot) {{
      const params = new URLSearchParams();
      params.set('view', VIEW_MODE);
      if (SLIDER_DATE_VALUE) params.set('date', SLIDER_DATE_VALUE);
      if (SLIDER_CAMERA_IP) params.set('camera_ip', SLIDER_CAMERA_IP);
      if (slot) params.set('slot', slot);
      const response = await fetch('/api/slider-history?' + params.toString(), {{ cache: 'no-store' }});
      if (!response.ok) {{
        throw new Error('Failed to load slider history');
      }}
      const data = await response.json();
      return data.histories || {{}};
    }}
    async function buildTimeSlider() {{
      const cards = currentCards();
      const slider = document.getElementById('time-slider');
      const label = document.getElementById('time-slider-label');
      const count = document.getElementById('time-slider-count');
      const playButton = document.getElementById('time-slider-play');
      const rangeButtons = Array.from(document.querySelectorAll('.slider-range-btn'));
      if (!slider || !label || !count || cards.length === 0) return;
      const slotHistoryCache = {{}};
      const timeFormatter = new Intl.DateTimeFormat('en-SG', {{
        dateStyle: 'medium',
        timeStyle: 'medium',
        timeZone: 'Asia/Singapore'
      }});
      const dateFormatter = new Intl.DateTimeFormat('en-CA', {{
        timeZone: 'Asia/Singapore',
        year: 'numeric',
        month: '2-digit',
        day: '2-digit'
      }});
      const formatDateKey = (timestamp) => {{
        const parts = dateFormatter.formatToParts(new Date(timestamp));
        const byType = {{}};
        parts.forEach((part) => {{
          byType[part.type] = part.value;
        }});
        return `${{byType.year}}-${{byType.month}}-${{byType.day}}`;
      }};
      const slotLabel = {{
        late_night: '12:00am-4:00am',
        early_morning: '4:00am-8:00am',
        morning: '8:00am-12:00pm',
        midday: '12:00pm-4:00pm',
        evening: '4:00pm-8:00pm',
        night: '8:00pm-12:00am'
      }};
      const latestDateKey = SLIDER_DATE_VALUE || formatDateKey(Date.now());
      let activeSlot = 'morning';
      let rangeTimestamps = [];
      let histories = {{}};
      slider.min = '0';
      slider.step = '1';
      const timestampsFromHistories = (historyByCamera) => {{
        return Array.from(new Set(
          Object.values(historyByCamera || {{}})
            .flat()
            .map((entry) => Date.parse(entry.captured_at || ''))
            .filter((value) => !Number.isNaN(value))
        )).sort((a, b) => a - b);
      }};
      const ensureSlotHistory = async (slot) => {{
        if (slotHistoryCache[slot]) {{
          return slotHistoryCache[slot];
        }}
        try {{
          const loaded = await fetchSliderHistories(slot);
          slotHistoryCache[slot] = loaded || {{}};
        }} catch (_error) {{
          slotHistoryCache[slot] = slotHistoryCache[slot] || {{}};
        }}
        return slotHistoryCache[slot];
      }};
      const setPlayback = (playing) => {{
        if (!playButton) return;
        playButton.dataset.playing = playing ? '1' : '0';
        playButton.textContent = playing ? 'Pause' : 'Play';
      }};
      const stopPlayback = () => {{
        if (sliderPlaybackTimer !== null) {{
          window.clearInterval(sliderPlaybackTimer);
          sliderPlaybackTimer = null;
        }}
        setPlayback(false);
      }};
      const renderCameraCard = (card, entry) => {{
        const image = card.querySelector('.js-card-image');
        const openLink = card.querySelector('.js-open-link');
        const capturedAt = card.querySelector('.js-captured-at');
        const labels = card.querySelector('.js-labels');
        if (!entry) {{
          if (VIEW_MODE === 'detected') {{
            card.style.display = 'none';
            return;
          }}
          card.style.display = '';
          if (image) image.removeAttribute('src');
          if (openLink) openLink.setAttribute('href', '#');
          if (capturedAt) capturedAt.textContent = {json.dumps("No picture available for this time")};
          if (labels) labels.textContent = 'none';
          const summary = card.querySelector('.js-summary');
          const webhook = card.querySelector('.js-webhook');
          const pooping = card.querySelector('.js-pooping');
          const telegram = card.querySelector('.js-telegram');
          const detectionCount = card.querySelector('.js-detection-count');
          const fileSize = card.querySelector('.js-file-size');
          const originalLink = card.querySelector('.js-original-link');
          const clipLink = card.querySelector('.js-clip-link');
          const clipDebug = card.querySelector('.js-clip-debug');
          const clipChannel = card.querySelector('.js-clip-channel');
          const forms = card.querySelectorAll('form[data-detection-id]');
          const webhookForm = forms[0];
          const telegramForm = forms[1];
          const falseDetectionForm = forms[2];
          const webhookButton = card.querySelector('.js-webhook-button');
          const telegramButton = card.querySelector('.js-telegram-button');
          const annotateLink = card.querySelector('.js-annotate-link');
          if (summary) summary.textContent = 'No matching picture for this time range.';
          if (webhook) webhook.textContent = 'not sent';
          if (pooping) pooping.textContent = 'no';
          if (telegram) telegram.textContent = 'not available';
          if (detectionCount) detectionCount.textContent = '0';
          if (fileSize) fileSize.textContent = '0 KB';
          if (originalLink) originalLink.setAttribute('href', '#');
          if (clipLink) {{
            clipLink.setAttribute('href', '#');
            clipLink.style.display = 'none';
          }}
          if (clipDebug) clipDebug.style.display = 'none';
          if (clipChannel) clipChannel.value = '';
          if (webhookForm) webhookForm.dataset.detectionId = '';
          if (telegramForm) telegramForm.dataset.detectionId = '';
          if (falseDetectionForm) falseDetectionForm.dataset.detectionId = '';
          if (webhookButton) webhookButton.disabled = true;
          if (telegramButton) telegramButton.disabled = true;
          if (annotateLink) {{
            annotateLink.setAttribute('href', '#');
            annotateLink.style.display = 'none';
          }}
          return;
        }}
        card.style.display = '';
        card.dataset.cardId = String(entry.id || 0);
        if (image) image.setAttribute('src', entry.img_src || '');
        if (openLink) openLink.setAttribute('href', entry.open_href || '#');
        if (capturedAt) capturedAt.textContent = entry.display_captured_at || entry.captured_at || '';
        if (labels) labels.textContent = entry.labels || 'none';
        const summary = card.querySelector('.js-summary');
        const webhook = card.querySelector('.js-webhook');
        const pooping = card.querySelector('.js-pooping');
        const telegram = card.querySelector('.js-telegram');
        const detectionCount = card.querySelector('.js-detection-count');
        const fileSize = card.querySelector('.js-file-size');
        const originalLink = card.querySelector('.js-original-link');
        const clipLink = card.querySelector('.js-clip-link');
        const clipDebug = card.querySelector('.js-clip-debug');
        const forms = card.querySelectorAll('form[data-detection-id]');
        const webhookButton = card.querySelector('.js-webhook-button');
        const telegramButton = card.querySelector('.js-telegram-button');
        const annotateLink = card.querySelector('.js-annotate-link');
        if (summary) summary.textContent = entry.summary || '';
        if (webhook) webhook.textContent = entry.webhook || 'not sent';
        if (pooping) pooping.textContent = entry.pooping || 'no';
        if (telegram) telegram.textContent = entry.telegram || 'not available';
        if (detectionCount) detectionCount.textContent = String(entry.detection_count || 0);
        if (fileSize) fileSize.textContent = String(entry.file_size_kb || 0) + ' KB';
        if (originalLink && entry.original_href) originalLink.setAttribute('href', entry.original_href);
        if (clipLink) {{
          if (entry.clip_href) {{
            clipLink.setAttribute('href', entry.clip_href);
            clipLink.style.display = '';
            if (clipDebug) clipDebug.style.display = '';
          }} else {{
            clipLink.setAttribute('href', '#');
            clipLink.style.display = 'none';
            if (clipDebug) clipDebug.style.display = 'none';
          }}
        }}
        if (forms[0]) forms[0].dataset.detectionId = String(entry.id || '');
        if (forms[1]) forms[1].dataset.detectionId = String(entry.id || '');
        if (forms[2]) forms[2].dataset.detectionId = String(entry.id || '');
        if (webhookButton) webhookButton.disabled = !(entry.id > 0);
        if (telegramButton) telegramButton.disabled = !(entry.id > 0);
        if (annotateLink) {{
          if (entry.annotate_href) {{
            annotateLink.setAttribute('href', entry.annotate_href);
            annotateLink.style.display = '';
          }} else {{
            annotateLink.setAttribute('href', '#');
            annotateLink.style.display = 'none';
          }}
        }}
      }};
      const updateRangeButtons = () => {{
        rangeButtons.forEach((button) => {{
          const isActive = (button.dataset.slot || '') === activeSlot;
          button.classList.toggle('active', isActive);
          button.setAttribute('aria-pressed', isActive ? 'true' : 'false');
        }});
      }};
      const recalculateRange = async () => {{
        histories = await ensureSlotHistory(activeSlot);
        rangeTimestamps = timestampsFromHistories(histories);
        slider.disabled = rangeTimestamps.length === 0;
        slider.max = String(Math.max(0, rangeTimestamps.length - 1));
        slider.value = String(Math.max(0, rangeTimestamps.length - 1));
      }};
      const apply = () => {{
        if (rangeTimestamps.length === 0) {{
          cards.forEach((card) => renderCameraCard(card, null));
          label.textContent = `${{latestDateKey}} (${{slotLabel[activeSlot] || ''}})`;
          count.textContent = 'No captures in this time range';
          return;
        }}
        const selectedTs = rangeTimestamps[Number(slider.value)];
        let visibleCards = 0;
        cards.forEach((card) => {{
          const camera = card.dataset.cameraIp || '';
          const history = histories[camera] || [];
          let selectedEntry = null;
          for (const entry of history) {{
            const entryTs = Date.parse(entry.captured_at || '');
            if (!Number.isNaN(entryTs) && entryTs <= selectedTs) {{
              selectedEntry = entry;
            }}
          }}
          renderCameraCard(card, selectedEntry);
          if (card.style.display !== 'none') {{
            visibleCards += 1;
          }}
        }});
        label.textContent = `${{timeFormatter.format(new Date(selectedTs))}} GMT+8 (${{slotLabel[activeSlot] || ''}})`;
        count.textContent = visibleCards + ' cameras shown';
      }};
      slider.addEventListener('input', () => {{
        stopPlayback();
        apply();
      }});
      document.addEventListener('keydown', (event) => {{
        const target = event.target;
        if (
          target instanceof HTMLInputElement
          || target instanceof HTMLTextAreaElement
          || target instanceof HTMLSelectElement
          || (target instanceof HTMLElement && target.isContentEditable)
        ) {{
          return;
        }}
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') {{
          return;
        }}
        const currentValue = Number(slider.value);
        const delta = event.key === 'ArrowLeft' ? -1 : 1;
        const nextValue = Math.max(0, Math.min(rangeTimestamps.length - 1, currentValue + delta));
        if (nextValue === currentValue) {{
          return;
        }}
        event.preventDefault();
        stopPlayback();
        slider.value = String(nextValue);
        apply();
      }});
      if (playButton) {{
        playButton.addEventListener('click', () => {{
          if (sliderPlaybackTimer !== null) {{
            stopPlayback();
            return;
          }}
          if (Number(slider.value) >= rangeTimestamps.length - 1) {{
            slider.value = '0';
            apply();
          }}
          setPlayback(true);
          sliderPlaybackTimer = window.setInterval(() => {{
            const nextValue = Number(slider.value) + 1;
            if (nextValue >= rangeTimestamps.length) {{
              slider.value = String(rangeTimestamps.length - 1);
              apply();
              stopPlayback();
              return;
            }}
            slider.value = String(nextValue);
            apply();
            if (nextValue >= rangeTimestamps.length - 1) {{
              stopPlayback();
            }}
          }}, 700);
        }});
      }}
      rangeButtons.forEach((button) => {{
        button.addEventListener('click', async () => {{
          const slot = button.dataset.slot || '';
          if (!slot || slot === activeSlot) return;
          stopPlayback();
          activeSlot = slot;
          updateRangeButtons();
          await recalculateRange();
          apply();
        }});
      }});
      updateRangeButtons();
      await recalculateRange();
      apply();
    }}
    function setMultiSelectValues(selectId, values) {{
      const wanted = new Set(values || []);
      const select = document.getElementById(selectId);
      if (!select) return;
      Array.from(select.options).forEach((option) => {{
        option.selected = wanted.has(option.value);
      }});
    }}
    function selectedValues(select) {{
      return Array.from(select.selectedOptions || []).map((option) => option.value);
    }}
    function setSidebarOpen(open) {{
      const sidebar = document.getElementById('capture-sidebar');
      const backdrop = document.getElementById('sidebar-backdrop');
      if (!sidebar || !backdrop) return;
      sidebar.classList.toggle('open', open);
      backdrop.classList.toggle('open', open);
      document.body.classList.toggle('sidebar-open', open);
    }}
    function toggleSidebar() {{
      const sidebar = document.getElementById('capture-sidebar');
      setSidebarOpen(!(sidebar && sidebar.classList.contains('open')));
    }}
    function populateAcWatchForm() {{
      const config = {json.dumps(ac_watch_config)};
      const roomSelect = document.getElementById('ac_watch_room_select');
      const roomNameInput = document.getElementById('ac_watch_room_name');
      const current = config[roomSelect.value] || {{}};
      roomNameInput.value = roomSelect.value || '';
      document.getElementById('ac_watch_enabled').checked = !!current.enabled;
      setMultiSelectValues('ac_watch_camera_ips', current.camera_ips || []);
      setMultiSelectValues('ac_watch_sensibo_pod_ids', current.sensibo_pod_ids || []);
      document.getElementById('ac_watch_vacancy_seconds').value = current.vacancy_seconds || {DEFAULT_AC_VACANCY_SECONDS};
    }}
    async function saveAcWatchConfig(event) {{
      event.preventDefault();
      const form = event.target;
      const roomName = form.ac_watch_room_name.value.trim();
      if (!roomName) {{
        alert('Room name is required.');
        return false;
      }}
      const payload = {{
        ac_watch_room_name: roomName,
        ac_watch_enabled: form.ac_watch_enabled.checked,
        ac_watch_camera_ips: selectedValues(form.ac_watch_camera_ips),
        ac_watch_sensibo_pod_ids: selectedValues(form.ac_watch_sensibo_pod_ids),
        ac_watch_vacancy_seconds: Number(form.ac_watch_vacancy_seconds.value)
      }};
      const response = await fetch('/api/config', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify(payload)
      }});
      const data = await response.json();
      alert(response.ok ? 'AC watch room settings saved.' : ('Error: ' + (data.error || 'unknown error')));
      if (response.ok) window.location.reload();
      return false;
    }}
  </script>
</head>
<body onload="populateAcWatchForm(); attachDragHandlers(); buildTimeSlider(); updateSortButton(); resumeRestartStatusPolling();">
  <header>
    <div class="header-top">
      <div>
        <h1>{heading}</h1>
        <div class="sub">Cameras: {status['cameras']} | Period: {status['period_seconds']}s | Last cycle: {html_escape(format_display_timestamp(status['last_cycle_finished_at']))} | Free disk: {status['disk_free_gb']} GB | Timezone: GMT+8</div>
      </div>
      <div class="header-actions">
        <form class="topbar-filter" method="get" action="/">
          <input type="hidden" name="view" value="{view_mode}" />
          <input type="hidden" name="camera_ip" value="{html_escape(selected_camera)}" />
          <input type="hidden" name="all_cameras" value="{"1" if show_all_cameras else "0"}" />
          <label>Calendar
            <input type="date" name="date" value="{html_escape(selected_date)}" />
          </label>
          <button type="submit" class="secondary">Go</button>
        </form>
        <form class="topbar-filter" method="get" action="/video/playback" target="_blank">
          <label>Playback camera
            <select name="camera_ip">{''.join(playback_camera_options)}</select>
          </label>
          <label>Date/time
            <input type="datetime-local" name="start_at" value="{html_escape(playback_start_value)}" step="1" />
          </label>
          <label>Seconds
            <input type="number" name="duration" min="1" max="{MAX_VIDEO_CLIP_SECONDS}" value="{playback_duration_seconds}" style="width:88px;" />
          </label>
          <button type="submit" class="secondary">Open Playback</button>
        </form>
        <button type="button" class="secondary sidebar-toggle" onclick="toggleSidebar()">Show Capture Settings</button>
      </div>
    </div>
    <div class="header-nav">
      <div class="header-tabs tabs">
        <a class="{active_detected}" href="/?{detected_query}">Detected pictures</a>
        <a class="{active_all}" href="/?{all_query}">All pictures retrieved</a>
      </div>
      <div class="toolbar-row">
        {sort_button_html}
        {show_all_link}
      </div>
    </div>
    <div class="header-slider">
      {f'<div class="sub">{html_escape(camera_scope_note)}</div>' if camera_scope_note else ''}
      <div class="slider-box">
        <div class="slider-controls">
          <strong>Time slider</strong>
          <button id="time-slider-play" type="button" class="secondary">Play</button>
        </div>
        <div class="slider-range-buttons">
          <button type="button" class="slider-range-btn" data-slot="late_night" aria-pressed="false">12am-4am</button>
          <button type="button" class="slider-range-btn" data-slot="early_morning" aria-pressed="false">4am-8am</button>
          <button type="button" class="slider-range-btn active" data-slot="morning" aria-pressed="true">8am-12pm</button>
          <button type="button" class="slider-range-btn" data-slot="midday" aria-pressed="false">12pm-4pm</button>
          <button type="button" class="slider-range-btn" data-slot="evening" aria-pressed="false">4pm-8pm</button>
          <button type="button" class="slider-range-btn" data-slot="night" aria-pressed="false">8pm-12am</button>
        </div>
        <input id="time-slider" type="range" />
        <div id="time-slider-label">Latest</div>
        <div id="time-slider-count"></div>
      </div>
    </div>
  </header>
  <div id="sidebar-backdrop" class="sidebar-backdrop" onclick="setSidebarOpen(false)"></div>
  <main class="layout">
    <section id="capture-sidebar" class="panel controls sidebar">
      <div class="sidebar-header">
        <h2>Capture Settings</h2>
        <button type="button" class="secondary sidebar-close" onclick="setSidebarOpen(false)">Hide</button>
      </div>
      <form onsubmit="updateConfig(event)">
        <label>Snapshot period (seconds)
          <input type="number" min="1" name="period_seconds" value="{status['period_seconds']}" />
        </label>
        <label>Webhook URL
          <input type="url" name="webhook_url" value="{html_escape(status['webhook_url'])}" placeholder="https://example.com/webhook" />
        </label>
        <label>Telegram bot token
          <input type="password" name="telegram_bot_token" value="" placeholder="123456:ABCDEF..." />
        </label>
        <label>Telegram chat ID
          <input type="text" name="telegram_chat_id" value="{html_escape(status['telegram_chat_id'])}" placeholder="123456789 or -100..." />
        </label>
        <label>NTP server/path for cameras
          <input id="camera_ntp_server" type="text" name="camera_ntp_server" value="{html_escape(status['camera_ntp_server'])}" placeholder="pool.ntp.org" />
        </label>
        <button type="submit">Save settings</button>
        <button type="button" class="secondary" onclick="triggerCapture()">Capture now</button>
        <button type="button" class="secondary" onclick="rescanNvrs()">Rescan for new NVR</button>
        <button type="button" class="secondary" onclick="syncAllCameraTime()">Sync all camera time</button>
        <button type="button" class="secondary" onclick="testTelegram()">Test Telegram</button>
        <button type="button" class="secondary" onclick="clearOldestStoredDays()">Clear oldest 3 days</button>
        <button type="button" class="secondary" onclick="updateFromGitHub()">Pull latest from GitHub and restart</button>
      </form>
      <h2>AC Watch</h2>
      <form onsubmit="saveAcWatchConfig(event)">
        <label>Room
          <select id="ac_watch_room_select" name="ac_watch_room_select" onchange="populateAcWatchForm()">{''.join(ac_watch_room_options)}</select>
        </label>
        <label>Room name
          <input id="ac_watch_room_name" name="ac_watch_room_name" type="text" placeholder="Living Room" />
        </label>
        <label>Cameras in this room
          <select id="ac_watch_camera_ips" name="ac_watch_camera_ips" multiple size="6">{''.join(ac_watch_camera_options)}</select>
        </label>
        <label>Sensibo devices in this room
          <select id="ac_watch_sensibo_pod_ids" name="ac_watch_sensibo_pod_ids" multiple size="6">{''.join(sensibo_pod_options)}</select>
        </label>
        <label>Vacancy delay (seconds)
          <input id="ac_watch_vacancy_seconds" type="number" min="30" step="30" name="ac_watch_vacancy_seconds" value="{DEFAULT_AC_VACANCY_SECONDS}" />
        </label>
        <label><input id="ac_watch_enabled" type="checkbox" name="ac_watch_enabled" style="width:auto;" /> Enable AC-left-on alert for this room</label>
        <button type="submit">Save AC watch room</button>
      </form>
      <h2>Browse</h2>
      <form method="get" action="/">
        <input type="hidden" name="view" value="{view_mode}" />
        <input type="hidden" name="all_cameras" value="{"1" if show_all_cameras else "0"}" />
        <label>Date
          <select name="date">{''.join(date_options)}</select>
        </label>
        <label>Camera
          <select name="camera_ip">{''.join(camera_options)}</select>
        </label>
        <button type="submit">Filter results</button>
      </form>
      <h2>Cycle Summary</h2>
      <div>Started: {html_escape(format_display_timestamp(status['last_cycle_started_at']))}</div>
      <div>Finished: {html_escape(format_display_timestamp(status['last_cycle_finished_at']))}</div>
      <div>Summary: {html_escape(json.dumps(status['last_cycle_summary']))}</div>
      <div>Cleanup: {html_escape(json.dumps(status['last_cleanup_summary']))}</div>
      <div>System action: {html_escape(json.dumps(status['last_system_action']))}</div>
      <div>Retrain queue: {html_escape(json.dumps(status['retrain_queue']))}</div>
      <div>Rescan: {html_escape(json.dumps(status['last_rescan_summary']))}</div>
      <div>Telegram configured: {html_escape('yes' if status['telegram_enabled'] else 'no')}</div>
      <div>Sensibo configured: {html_escape('yes' if status['sensibo_enabled'] else 'no')}</div>
      <div>Puddle inference configured: {html_escape('yes' if status['puddle_inference_enabled'] else 'no')}</div>
      <div>AC watch: {html_escape(json.dumps(status['last_ac_watch_summary']))}</div>
      <div>Door monitor: {html_escape(json.dumps(status['door_alert_runtime']))}</div>
      <div>Puddle silence: {html_escape(json.dumps(status['puddle_alert_state']))}</div>
      <div>Telegram trigger: dog pooping, runaway dog, and puddle alerts</div>
      <div>Telegram photo requests: /latest, /list_cameras, /detected, /last_detected, /poop, /status, /help</div>
    </section>
    <section>
      <div id="cards-grid" class="grid">
        {''.join(cards) or f'<p class="panel">No pictures available for the {html_escape(view_mode)} view yet.</p>'}
      </div>
    </section>
  </main>
</body>
</html>"""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-script NVR snapshot and detection service")
    parser.add_argument("--csv", default=os.environ.get("CAMERA_CSV_PATH", CAMERA_CSV), help="Camera CSV file")
    parser.add_argument("--model", default=os.environ.get("YOLO_MODEL_PATH", MODEL_PATH), help="YOLO model file")
    parser.add_argument("--db", default=os.environ.get("NVR_DB_PATH", DB_PATH), help="SQLite database file")
    parser.add_argument("--username", default=os.environ.get("CAMERA_USERNAME", USERNAME), help="Camera username")
    parser.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", PASSWORD), help="Camera password")
    parser.add_argument("--conf", type=float, default=float(os.environ.get("YOLO_CONFIDENCE", CONFIDENCE_THRESHOLD)), help="Detection confidence threshold")
    parser.add_argument("--max-workers", type=int, default=int(os.environ.get("MAX_WORKERS", MAX_WORKERS)), help="Parallel snapshot workers")
    parser.add_argument("--period-seconds", type=int, default=int(os.environ.get("SNAPSHOT_PERIOD_SECONDS", DEFAULT_PERIOD_SECONDS)), help="Initial snapshot period")
    parser.add_argument("--http-port", type=int, default=int(os.environ.get("HTTP_PORT", 8080)), help="HTTP server port")
    parser.add_argument(
        "--migrate-storage-layout",
        action="store_true",
        help="Move snapshot/detection images into YYYY-MM-DD/camera subfolders and update DB paths, then exit.",
    )
    parser.add_argument(
        "--dry-run-migrate-storage-layout",
        action="store_true",
        help="Preview --migrate-storage-layout changes without moving files or updating DB.",
    )
    return parser


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    load_env_files(base_dir)
    global PORT, USE_HTTPS
    PORT = int(os.environ.get("CAMERA_PORT", PORT))
    USE_HTTPS = env_bool("USE_HTTPS", USE_HTTPS)
    args = build_arg_parser().parse_args()
    state = AppState(base_dir, args)
    if args.migrate_storage_layout or args.dry_run_migrate_storage_layout:
        migration_summary = migrate_storage_layout(state, dry_run=args.dry_run_migrate_storage_layout)
        mode = "dry-run" if args.dry_run_migrate_storage_layout else "applied"
        print(f"Storage layout migration ({mode}) summary:")
        print(json.dumps(migration_summary, indent=2, sort_keys=True))
        return 0
    state.restart_command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    capture_worker = threading.Thread(target=capture_loop, args=(state,), daemon=True)
    telegram_worker = threading.Thread(target=telegram_poll_loop, args=(state,), daemon=True)
    capture_worker.start()
    telegram_worker.start()
    try:
        server = NvrHttpServer(("0.0.0.0", args.http_port), NvrRequestHandler)
    except OSError as exc:
        if getattr(exc, "errno", None) in {98, 10048}:
            killed_pids = force_drop_port_listener(args.http_port)
            if killed_pids:
                print(
                    f"Port {args.http_port} already in use. "
                    f"Force-stopped existing listener PID(s): {', '.join(str(pid) for pid in killed_pids)}."
                )
                server = NvrHttpServer(("0.0.0.0", args.http_port), NvrRequestHandler)
            else:
                print(
                    f"Unable to start HTTP server on port {args.http_port}: address already in use. "
                    f"No killable listener was found via 'netstat -nlp'. "
                    f"Stop the existing NVR process or launch with --http-port {args.http_port + 1}."
                )
                state.stop_event.set()
                state.capture_event.set()
                capture_worker.join(timeout=5)
                telegram_worker.join(timeout=5)
                return 1
        else:
            raise
    server.state = state  # type: ignore[attr-defined]
    state.server = server
    print(f"NVR service started on http://127.0.0.1:{args.http_port}")
    print(f"Loaded {len(state.cameras)} cameras from {state.csv_path}")
    print(f"Database: {state.db.path}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\nStopping...")
    finally:
        state.stop_event.set()
        state.capture_event.set()
        server.server_close()
        capture_worker.join(timeout=5)
        telegram_worker.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
