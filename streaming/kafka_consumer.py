"""
Kafka KPI Consumer.

Consumes real-time KPI records from Kafka and feeds them into
the AI inference and fault detection pipeline.

Consumer group: ai_ran_consumer_grp
Subscribes to: telecom.kpi.raw

Requires: pip install kafka-python
Enable:  set STREAMING_CONFIG['use_kafka'] = True in utils/config.py
"""

from __future__ import annotations

import json
import threading
from typing import Callable, Optional

from utils.config import STREAMING_CONFIG
from utils.logger import get_logger

log = get_logger("kafka_consumer")


class TelecomKafkaConsumer:
    """
    Subscribes to Kafka KPI topic and calls a registered callback
    for each consumed message, feeding the AI pipeline.
    """

    def __init__(self, callback: Optional[Callable[[dict], None]] = None) -> None:
        self._consumer = None
        self._callback = callback
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._enabled = STREAMING_CONFIG.get("use_kafka", False)

        if not self._enabled:
            log.info("Kafka consumer disabled (use_kafka=False in config).")
            return

        try:
            from kafka import KafkaConsumer
            self._consumer = KafkaConsumer(
                STREAMING_CONFIG["kafka_topic_kpi"],
                bootstrap_servers=STREAMING_CONFIG["kafka_bootstrap_servers"],
                group_id=STREAMING_CONFIG.get("kafka_consumer_group", "ai_ran_consumer_grp"),
                value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                auto_offset_reset="latest",
                enable_auto_commit=True,
                consumer_timeout_ms=1000,
            )
            log.info("Kafka consumer connected.")
        except ImportError:
            log.warning("kafka-python not installed.")
        except Exception as exc:
            log.warning(f"Kafka consumer connection failed: {exc}")

    def register_callback(self, fn: Callable[[dict], None]) -> None:
        self._callback = fn

    def start(self) -> None:
        if self._consumer is None:
            return
        self._running = True
        self._thread = threading.Thread(target=self._consume_loop, daemon=True)
        self._thread.start()
        log.info("Kafka consumer started.")

    def stop(self) -> None:
        self._running = False
        if self._consumer:
            self._consumer.close()
        log.info("Kafka consumer stopped.")

    def _consume_loop(self) -> None:
        while self._running:
            try:
                for msg in self._consumer:
                    if not self._running:
                        break
                    row = msg.value
                    if self._callback:
                        self._callback(row)
            except Exception as exc:
                if self._running:
                    log.warning(f"Kafka consumer error: {exc}")
