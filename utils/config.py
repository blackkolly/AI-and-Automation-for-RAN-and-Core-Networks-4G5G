"""
Central configuration for the AI-RAN Fault Detection & Auto-Remediation Platform.
Defines simulation parameters, ML hyperparameters, thresholds, and I/O paths.

Aligned with:
  - 3GPP TS 28.541 (SON for 5G)
  - O-RAN Alliance WG2 (Near-RT RIC)
  - ETSI ZSM (Zero-touch Service Management)
"""

import os

# ============================================================
# SIMULATION SETTINGS
# ============================================================
SIMULATION_CONFIG = {
    "num_cells": 5,
    "simulation_duration_hours": 24,
    "sampling_interval_seconds": 60,       # 1-minute PM counters (standard 3GPP)
    "anomaly_injection_rate": 0.08,        # 8% of epochs have injected faults
    "cascade_probability": 0.35,           # prob fault spreads to neighbor
    "traffic_peak_hours": [8, 12, 17, 20], # business rush + evening
    "security_anomaly_rate": 0.03,         # signaling storms, DDoS-like spikes
    "random_seed": 42,
    "warmup_periods": 10,                  # burn-in samples before anomaly injection
}

# ============================================================
# CELL / RAN TOPOLOGY
# ============================================================
CELL_CONFIG = {
    "cell_ids": ["Cell_001", "Cell_002", "Cell_003", "Cell_004", "Cell_005"],
    "cell_types": {
        "Cell_001": "macro_4G_LTE",
        "Cell_002": "macro_5G_NR",
        "Cell_003": "small_cell_5G_NR",
        "Cell_004": "macro_4G_LTE",
        "Cell_005": "small_cell_5G_NR",
    },
    "neighbor_relationships": {
        "Cell_001": ["Cell_002", "Cell_004"],
        "Cell_002": ["Cell_001", "Cell_003", "Cell_005"],
        "Cell_003": ["Cell_002", "Cell_004"],
        "Cell_004": ["Cell_001", "Cell_003"],
        "Cell_005": ["Cell_002"],
    },
    "vendor_map": {
        "Cell_001": "Ericsson",
        "Cell_002": "Nokia",
        "Cell_003": "Samsung",
        "Cell_004": "Ericsson",
        "Cell_005": "Nokia",
    },
    "frequency_bands": {
        "Cell_001": "B3_1800MHz",
        "Cell_002": "n78_3500MHz",
        "Cell_003": "n258_mmWave",
        "Cell_004": "B1_2100MHz",
        "Cell_005": "n41_2500MHz",
    },
    "cell_positions": {
        # (x, y) coordinates for topology rendering
        "Cell_001": (0.0, 0.5),
        "Cell_002": (0.5, 1.0),
        "Cell_003": (1.0, 0.7),
        "Cell_004": (0.3, 0.0),
        "Cell_005": (0.8, 0.2),
    },
    "max_prb": {
        "Cell_001": 100,   # 4G: 100 PRBs (20 MHz)
        "Cell_002": 132,   # 5G NR: 132 PRBs (100 MHz TDD)
        "Cell_003": 66,    # mmWave: variable
        "Cell_004": 100,
        "Cell_005": 132,
    },
}

# ============================================================
# NETWORK SLICING (5G SIMULATION)
# ============================================================
SLICE_CONFIG = {
    "slices": {
        "eMBB": {"priority": 1, "latency_budget_ms": 100, "throughput_mbps": 100},
        "URLLC": {"priority": 0, "latency_budget_ms": 1, "throughput_mbps": 10},
        "mMTC": {"priority": 2, "latency_budget_ms": 1000, "throughput_mbps": 1},
    }
}

# ============================================================
# ML MODEL HYPERPARAMETERS
# ============================================================
MODEL_CONFIG = {
    "isolation_forest": {
        "n_estimators": 200,
        "contamination": 0.08,
        "random_state": 42,
        "max_samples": "auto",
        "bootstrap": False,
    },
    "random_forest_classifier": {
        "n_estimators": 200,
        "max_depth": 12,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
        "class_weight": "balanced",
    },
    "xgboost": {
        "n_estimators": 150,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "eval_metric": "mlogloss",
    },
    "autoencoder": {
        "encoding_dim": 8,
        "epochs": 30,
        "batch_size": 32,
        "validation_split": 0.1,
        "threshold_percentile": 95,
    },
    "anomaly_score_threshold": 0.5,
    "confidence_threshold": 0.65,
    "drift_detection_window": 100,
    "retrain_interval_samples": 500,
    "feature_scaling": "standard",     # standard | minmax | robust
    "test_split_ratio": 0.2,
}

# ============================================================
# FAULT DETECTION ENGINE
# ============================================================
FAULT_DETECTION_CONFIG = {
    # KPI contribution weights for composite health score
    "kpi_weights": {
        "rsrp_dbm": 0.12,
        "rsrq_db": 0.08,
        "sinr_db": 0.10,
        "cqi": 0.06,
        "prb_utilization_pct": 0.12,
        "throughput_dl_mbps": 0.08,
        "throughput_ul_mbps": 0.06,
        "packet_loss_pct": 0.14,
        "latency_ms": 0.10,
        "handover_success_rate": 0.08,
        "call_drop_rate": 0.06,
    },
    "health_state_thresholds": {
        "healthy_max": 0.35,
        "degraded_max": 0.65,
        # above 0.65 → Critical
    },
    "consecutive_violations_alert": 3,  # must breach threshold N times in a row
    "correlation_window": 10,           # samples used for cross-KPI correlation
    "min_anomaly_score_alert": 0.45,
}

# ============================================================
# AUTO-REMEDIATION ENGINE
# ============================================================
REMEDIATION_CONFIG = {
    "auto_remediation_enabled": True,
    "cooldown_seconds": 180,
    "max_attempts_per_fault": 3,
    "recovery_validation_window": 5,   # samples after action to check recovery
    "recovery_improvement_threshold": 0.20,
    "actions": {
        # action_id: {effectiveness, sim_recovery_boost, duration_s, severity_applicability}
        "increase_tx_power": {
            "effectiveness": 0.72, "recovery_boost": 0.18,
            "duration_s": 120, "applies_to": ["radio_degradation", "coverage_hole"]
        },
        "antenna_tilt_adjust": {
            "effectiveness": 0.68, "recovery_boost": 0.15,
            "duration_s": 240, "applies_to": ["radio_degradation", "interference"]
        },
        "load_balancing": {
            "effectiveness": 0.82, "recovery_boost": 0.25,
            "duration_s": 180, "applies_to": ["congestion", "prb_overload"]
        },
        "handover_optimization": {
            "effectiveness": 0.70, "recovery_boost": 0.18,
            "duration_s": 90, "applies_to": ["mobility_failure", "handover_storm"]
        },
        "qos_threshold_adjustment": {
            "effectiveness": 0.65, "recovery_boost": 0.14,
            "duration_s": 60, "applies_to": ["qoe_degradation", "bearer_failure"]
        },
        "congestion_control": {
            "effectiveness": 0.85, "recovery_boost": 0.28,
            "duration_s": 150, "applies_to": ["congestion", "prb_overload", "signaling_storm"]
        },
        "traffic_rerouting": {
            "effectiveness": 0.78, "recovery_boost": 0.22,
            "duration_s": 120, "applies_to": ["backhaul_latency", "transport_bottleneck"]
        },
        "scheduler_optimization": {
            "effectiveness": 0.67, "recovery_boost": 0.16,
            "duration_s": 100, "applies_to": ["prb_overload", "throughput_degradation"]
        },
        "node_restart": {
            "effectiveness": 0.88, "recovery_boost": 0.35,
            "duration_s": 300, "applies_to": ["hardware_fault", "software_crash"]
        },
        "emergency_cell_reset": {
            "effectiveness": 0.95, "recovery_boost": 0.45,
            "duration_s": 420, "applies_to": ["critical_failure", "cascading_fault"]
        },
    },
    # Which actions map to which root cause categories
    "root_cause_action_map": {
        "congestion": ["load_balancing", "congestion_control", "scheduler_optimization"],
        "radio_degradation": ["increase_tx_power", "antenna_tilt_adjust"],
        "interference": ["antenna_tilt_adjust", "increase_tx_power"],
        "backhaul_latency": ["traffic_rerouting", "qos_threshold_adjustment"],
        "mobility_failure": ["handover_optimization", "load_balancing"],
        "hardware_fault": ["node_restart", "emergency_cell_reset"],
        "signaling_storm": ["congestion_control", "qos_threshold_adjustment"],
        "transport_bottleneck": ["traffic_rerouting", "congestion_control"],
        "coverage_hole": ["increase_tx_power", "antenna_tilt_adjust"],
        "prb_overload": ["load_balancing", "scheduler_optimization", "congestion_control"],
        "qoe_degradation": ["qos_threshold_adjustment", "load_balancing"],
        "cascading_fault": ["emergency_cell_reset", "traffic_rerouting"],
        "unknown": ["congestion_control", "load_balancing"],
    },
}

# ============================================================
# STREAMING CONFIGURATION (Kafka / MQTT)
# ============================================================
STREAMING_CONFIG = {
    "kafka_bootstrap_servers": "localhost:9092",
    "kafka_topic_kpi": "telecom.kpi.raw",
    "kafka_topic_alerts": "telecom.alerts",
    "kafka_topic_remediation": "telecom.remediation",
    "kafka_consumer_group": "ai_ran_consumer_grp",
    "streaming_interval_seconds": 5,
    "mqtt_broker": "localhost",
    "mqtt_port": 1883,
    "mqtt_topic_base": "telecom",
    "use_kafka": False,   # set True if Kafka is available
    "use_mqtt": False,    # set True if MQTT broker is available
}

# ============================================================
# DASHBOARD SETTINGS
# ============================================================
DASHBOARD_CONFIG = {
    "refresh_interval_ms": 3000,
    "chart_history_points": 120,
    "topology_layout": "spring",
    "color_healthy": "#00C851",
    "color_degraded": "#FF8800",
    "color_critical": "#FF4444",
    "color_unknown": "#9E9E9E",
    "color_anomaly_marker": "#B71C1C",
    "max_log_display": 50,
    "page_title": "AI-RAN Fault Detection & Auto-Remediation",
    "page_icon": "📡",
}

# ============================================================
# MLOPS SETTINGS
# ============================================================
MLOPS_CONFIG = {
    "model_registry_file": "models_saved/model_registry.json",
    "inference_log_file": "logs/inference/inference_log.csv",
    "drift_threshold_psi": 0.2,          # Population Stability Index threshold
    "drift_check_interval": 200,         # samples between drift checks
    "auto_retrain_on_drift": True,
    "model_evaluation_metrics": ["accuracy", "f1_macro", "roc_auc"],
}

# ============================================================
# FILE PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PATHS = {
    "logs": os.path.join(BASE_DIR, "logs"),
    "models_saved": os.path.join(BASE_DIR, "models_saved"),
    "data_exports": os.path.join(BASE_DIR, "logs", "data_exports"),
    "remediation_logs": os.path.join(BASE_DIR, "logs", "remediation"),
    "inference_logs": os.path.join(BASE_DIR, "logs", "inference"),
}

# Ensure all directories exist at import time
for _path in PATHS.values():
    os.makedirs(_path, exist_ok=True)
