"""
Real-Time Streaming Simulator.

Replays a pre-generated DataFrame row-by-row at configurable speed,
simulating a live PM counter feed. Supports:
  - In-process generator (always available)
  - Optional Kafka producer integration
  - Optional MQTT publish

Consumers (dashboard, AI engine, remediation) attach via a shared queue
or callback pattern.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from typing import Callable, Dict, List, Optional

import pandas as pd

from utils.config import STREAMING_CONFIG
from utils.logger import get_logger

log = get_logger("streaming_simulator")


class StreamingSimulator:
    """
    Streams KPI rows from a DataFrame at a configurable replay rate.

    Usage
    -----
    sim = StreamingSimulator(combined_df, speed_multiplier=60)  # 60× real-time
    sim.register_callback(my_callback)
    sim.start()
    ...
    sim.stop()

    Parameters
    ----------
    dataframe        : Combined multi-cell KPI DataFrame (from MultiCellSimulator)
    speed_multiplier : How many times faster than wall-clock to replay.
                       60 means 60 seconds of sim time per second of real time.
    interval_seconds : Original sampling interval in the DataFrame (60s typical)
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        speed_multiplier: int = 60,
        interval_seconds: int = 60,
        max_buffer: int = 500,
    ) -> None:
        self.df = dataframe.reset_index()
        self.speed = speed_multiplier
        self.interval_s = interval_seconds
        self.buffer: queue.Queue = queue.Queue(maxsize=max_buffer)
        self._callbacks: List[Callable] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._current_idx = 0

    # ------------------------------------------------------------------ PUBLIC

    def register_callback(self, fn: Callable[[dict], None]) -> None:
        """Register a callback to be called with each KPI row as a dict."""
        self._callbacks.append(fn)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
        log.info(f"Streaming started at {self.speed}× speed ({len(self.df)} samples)")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        log.info("Streaming stopped.")

    def reset(self) -> None:
        self._current_idx = 0

    def is_running(self) -> bool:
        return self._running

    def get_next_batch(self, n: int = 1) -> List[dict]:
        """Pull up to n rows from the buffer (non-blocking)."""
        rows = []
        for _ in range(n):
            try:
                rows.append(self.buffer.get_nowait())
            except queue.Empty:
                break
        return rows

    # ------------------------------------------------------------------ PRIVATE

    def _stream_loop(self) -> None:
        sleep_duration = self.interval_s / self.speed
        for idx in range(len(self.df)):
            if not self._running:
                break
            row = self.df.iloc[idx].to_dict()
            row["stream_index"] = idx

            # Convert timestamp to string for JSON serialisation
            if "index" in row and hasattr(row["index"], "isoformat"):
                row["timestamp"] = row["index"].isoformat()
            elif "timestamp" in row and hasattr(row.get("timestamp"), "isoformat"):
                row["timestamp"] = row["timestamp"].isoformat()

            # Put into buffer (drop oldest if full)
            if self.buffer.full():
                try:
                    self.buffer.get_nowait()
                except queue.Empty:
                    pass
            self.buffer.put(row)

            # Fire all registered callbacks
            for cb in self._callbacks:
                try:
                    cb(row)
                except Exception as exc:
                    log.warning(f"Callback error: {exc}")

            self._current_idx = idx
            time.sleep(sleep_duration)

        self._running = False
        log.info("Streaming replay completed.")


# ---------------------------------------------------------------------------
# Optional Kafka integration
# ---------------------------------------------------------------------------

class KafkaKPIProducer:
    """
    Wraps kafka-python to publish KPI rows to a Kafka topic.
    Only active when STREAMING_CONFIG['use_kafka'] is True and kafka-python
    is installed.
    """

    def __init__(self) -> None:
        self._producer = None
        if not STREAMING_CONFIG.get("use_kafka"):
            log.info("Kafka disabled in config – KafkaKPIProducer is a no-op.")
            return
        try:
            from kafka import KafkaProducer as _KafkaProducer
            self._producer = _KafkaProducer(
                bootstrap_servers=STREAMING_CONFIG["kafka_bootstrap_servers"],
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                acks="all",
                retries=3,
            )
            log.info(f"Kafka producer connected: {STREAMING_CONFIG['kafka_bootstrap_servers']}")
        except ImportError:
            log.warning("kafka-python not installed; Kafka publishing disabled.")
        except Exception as exc:
            log.warning(f"Kafka connection failed: {exc}")

    def publish(self, row: dict, topic: Optional[str] = None) -> None:
        if self._producer is None:
            return
        topic = topic or STREAMING_CONFIG["kafka_topic_kpi"]
        self._producer.send(topic, value=row)

    def close(self) -> None:
        if self._producer:
            self._producer.flush()
            self._producer.close()


class MQTTKPIPublisher:
    """
    Publishes KPI rows to an MQTT broker (e.g. Mosquitto).
    Only active when STREAMING_CONFIG['use_mqtt'] is True.
    """

    def __init__(self) -> None:
        self._client = None
        if not STREAMING_CONFIG.get("use_mqtt"):
            return
        try:
            import paho.mqtt.client as mqtt
            self._client = mqtt.Client()
            self._client.connect(
                STREAMING_CONFIG["mqtt_broker"],
                STREAMING_CONFIG["mqtt_port"],
                keepalive=60,
            )
            self._client.loop_start()
            log.info("MQTT publisher connected.")
        except ImportError:
            log.warning("paho-mqtt not installed; MQTT publishing disabled.")
        except Exception as exc:
            log.warning(f"MQTT connection failed: {exc}")

    def publish(self, cell_id: str, row: dict) -> None:
        if self._client is None:
            return
        topic = f"{STREAMING_CONFIG['mqtt_topic_base']}/{cell_id}/kpi"
        self._client.publish(topic, json.dumps(row))

    def close(self) -> None:
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
