"""
Kafka KPI Producer.

Publishes telecom KPI rows to Kafka topics for consumption by
the AI inference pipeline, dashboard, and remediation engine.

Topics:
  telecom.kpi.raw       — raw per-cell KPI JSON rows
  telecom.alerts        — fault event JSON records
  telecom.remediation   — remediation action records

Requires: pip install kafka-python
Enable:  set STREAMING_CONFIG['use_kafka'] = True in utils/config.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Optional

from utils.config import STREAMING_CONFIG
from utils.logger import get_logger

log = get_logger("kafka_producer")


class TelecomKafkaProducer:
    """
    Wraps kafka-python KafkaProducer for telecom KPI publishing.

    Falls back gracefully to a no-op when Kafka is not available.
    """

    def __init__(self) -> None:
        self._producer = None
        self._enabled = STREAMING_CONFIG.get("use_kafka", False)

        if not self._enabled:
            log.info("Kafka producer disabled (use_kafka=False in config).")
            return

        try:
            from kafka import KafkaProducer
            self._producer = KafkaProducer(
                bootstrap_servers=STREAMING_CONFIG["kafka_bootstrap_servers"],
                value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8") if k else None,
                acks="all",
                retries=3,
                retry_backoff_ms=500,
                request_timeout_ms=30000,
            )
            log.info(f"Kafka producer connected: {STREAMING_CONFIG['kafka_bootstrap_servers']}")
        except ImportError:
            log.warning("kafka-python not installed. Run: pip install kafka-python")
        except Exception as exc:
            log.warning(f"Kafka producer connection failed: {exc}")

    def publish_kpi(self, cell_id: str, kpi_row: dict) -> None:
        """Publish a KPI row to the raw KPI topic."""
        if self._producer is None:
            return
        topic = STREAMING_CONFIG["kafka_topic_kpi"]
        kpi_row["published_at"] = datetime.now().isoformat()
        try:
            self._producer.send(topic, key=cell_id, value=kpi_row)
        except Exception as exc:
            log.warning(f"Kafka publish failed (kpi): {exc}")

    def publish_alert(self, fault_event_dict: dict) -> None:
        """Publish a fault event alert to the alerts topic."""
        if self._producer is None:
            return
        topic = STREAMING_CONFIG["kafka_topic_alerts"]
        try:
            self._producer.send(topic, key=fault_event_dict.get("cell_id", ""), value=fault_event_dict)
        except Exception as exc:
            log.warning(f"Kafka publish failed (alert): {exc}")

    def publish_remediation(self, action_dict: dict) -> None:
        """Publish a remediation action record."""
        if self._producer is None:
            return
        topic = STREAMING_CONFIG["kafka_topic_remediation"]
        try:
            self._producer.send(topic, key=action_dict.get("cell_id", ""), value=action_dict)
        except Exception as exc:
            log.warning(f"Kafka publish failed (remediation): {exc}")

    def flush(self) -> None:
        if self._producer:
            self._producer.flush()

    def close(self) -> None:
        if self._producer:
            self._producer.flush()
            self._producer.close()
            log.info("Kafka producer closed.")


if __name__ == "__main__":
    producer = TelecomKafkaProducer()
    test_kpi = {
        "cell_id": "Cell_001",
        "prb_utilization_pct": 87.5,
        "throughput_dl_mbps": 22.3,
        "latency_ms": 55.0,
        "anomaly_label": 1,
        "fault_type": "congestion",
    }
    producer.publish_kpi("Cell_001", test_kpi)
    producer.flush()
    print("Test KPI published (if Kafka is running).")
    producer.close()
