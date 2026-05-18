# AI-Driven Network Fault Detection & Auto-Remediation System

**Telecom AI Operations Platform (AIOps)**
_O-RAN · 3GPP SON · 5G Core · ETSI ZSM Aligned_

---

## Overview

This platform simulates an intelligent telecom network operations centre (NOC) with
fully autonomous closed-loop fault management:

```
KPI Generation → AI Anomaly Detection → Fault Classification
    → Root Cause Analysis → Auto-Remediation → Recovery Validation
                      ↕ (closed loop)
              Real-Time Streamlit Dashboard
```

Designed for:

- **PhD demonstrations** and publications in AI for Telecom
- **AIOps research** aligned with O-RAN and 3GPP standards
- **5G network simulation** with realistic KPI behaviour
- **Engineering teams** evaluating autonomous network management

---

## Standards Alignment

| Standard       | Area                                          |
| -------------- | --------------------------------------------- |
| 3GPP TS 28.541 | AI/ML-assisted SON for 5G                     |
| 3GPP TS 28.552 | 5G performance measurements                   |
| O-RAN WG2      | Near-RT RIC, A1/O1 interface concepts         |
| ETSI ZSM       | Zero-touch Service Management closed-loop     |
| ITU-T M.3100   | Fault management model (Minor/Major/Critical) |
| ITU-T Y.1541   | Network performance objectives                |
| GSMA IR.42     | VoLTE QoE (MOS scoring)                       |

---

## Architecture

```
ai_ran_fault_detection/
│
├── data/                          DATA GENERATION LAYER
│   ├── synthetic_kpi_generator.py    Single-cell KPI simulator (22 KPIs)
│   ├── multi_cell_simulator.py       Multi-cell network + cascading faults
│   └── streaming_simulator.py        Real-time replay + Kafka/MQTT bridge
│
├── models/                        AI / ML LAYER
│   ├── anomaly_detector.py           Isolation Forest + Random Forest ensemble
│   ├── predictor.py                  Rolling / ARIMA / LSTM forecasting
│   ├── root_cause_model.py           Rule-based + ML RCA (13 fault categories)
│   └── explainability.py             SHAP + Feature Importance + XAI narrative
│
├── engine/                        FAULT MANAGEMENT ENGINE
│   ├── fault_detection.py            Weighted KPI scoring + state machine
│   ├── severity_engine.py            Minor / Major / Critical classification
│   ├── remediation_engine.py         UCB1 bandit + 10 corrective actions
│   └── closed_loop_controller.py     O-RAN-inspired closed-loop orchestrator
│
├── dashboard/                     VISUALISATION LAYER
│   ├── app.py                        Streamlit dashboard (10 panels)
│   ├── topology_view.py              NetworkX + Plotly topology graph
│   └── charts.py                     Reusable Plotly chart components
│
├── streaming/                     STREAMING LAYER (optional)
│   ├── kafka_producer.py             kafka-python KPI publisher
│   └── kafka_consumer.py             kafka-python AI pipeline consumer
│
├── utils/
│   ├── config.py                     All system configuration
│   ├── logger.py                     Rotating file + console logger
│   └── telecom_thresholds.py         3GPP-aligned KPI thresholds + normalisation
│
├── logs/                          Auto-created log directories
├── models_saved/                  Persisted ML model artefacts
├── requirements.txt
├── main.py                        CLI entry point
└── README.md
```

---

## KPI Coverage (22 KPIs)

### RAN KPIs

| KPI                        | Unit   | Healthy Range | Description                            |
| -------------------------- | ------ | ------------- | -------------------------------------- |
| rsrp_dbm                   | dBm    | -80 to -44    | Reference Signal Received Power        |
| rsrq_db                    | dB     | -10 to 0      | Signal quality (incl. interference)    |
| sinr_db                    | dB     | 10 to 30      | Signal-to-Interference-Noise Ratio     |
| cqi                        | index  | 10 to 15      | Channel Quality Indicator (MCS driver) |
| prb_utilization_pct        | %      | 0 to 70       | Physical Resource Block utilisation    |
| throughput_dl_mbps         | Mbps   | 50+           | Downlink user throughput               |
| throughput_ul_mbps         | Mbps   | 10+           | Uplink user throughput                 |
| spectral_efficiency_bps_hz | bps/Hz | 3 to 8        | Spectrum efficiency                    |
| handover_success_rate      | %      | 97+           | X2/Xn HO success                       |
| radio_retransmission_rate  | %      | 0 to 5        | HARQ retransmission                    |

### Core Network KPIs

| KPI                      | Unit  | Healthy Range | Description                   |
| ------------------------ | ----- | ------------- | ----------------------------- |
| latency_ms               | ms    | 1 to 20       | E2E round-trip latency        |
| packet_loss_pct          | %     | 0 to 0.5      | Transport + radio packet loss |
| jitter_ms                | ms    | 0 to 5        | Packet delay variation        |
| session_setup_delay_ms   | ms    | 100 to 500    | Bearer establishment time     |
| bearer_failure_rate      | %     | 0 to 1        | EPS/PDU bearer failures       |
| signaling_load_msgs_s    | msg/s | 0 to 500      | Control-plane load            |
| core_cpu_utilization_pct | %     | 0 to 70       | AMF/UPF/SMF CPU               |

### Service KPIs

| KPI                 | Unit | Healthy Range | Description                     |
| ------------------- | ---- | ------------- | ------------------------------- |
| call_drop_rate      | %    | 0 to 0.5      | RRC abnormal releases           |
| voip_mos            | MOS  | 4 to 5        | VoIP quality (ITU-T P.800)      |
| video_buffering_pct | %    | 0 to 1        | Video stall ratio               |
| qoe_score           | 0–10 | 7 to 10       | Composite Quality of Experience |
| sla_violation_rate  | %    | 0 to 1        | SLA breach rate                 |

---

## Fault Types Simulated

| Fault Type         | Root Cause              | Primary KPIs Affected            |
| ------------------ | ----------------------- | -------------------------------- |
| congestion         | High traffic demand     | PRB util, throughput, latency    |
| radio_degradation  | Coverage/antenna issue  | RSRP, SINR, CQI                  |
| interference       | Inter-cell interference | RSRQ, SINR, retransmission       |
| backhaul_latency   | Transport link delay    | Latency, jitter, packet loss     |
| hardware_fault     | Equipment failure       | Throughput, bearer failure       |
| signaling_storm    | Control-plane flood     | Signaling load, CPU, setup delay |
| mobility_failure   | Handover failure        | HO success rate, call drop       |
| prb_overload       | Scheduler saturation    | PRB util, latency                |
| cascading_fault    | Neighbour cell spread   | Multi-KPI degradation            |
| ddos_traffic_spike | Security — DDoS         | PRB, packet loss, latency        |
| rogue_ue           | Security — rogue UE     | Bearer failure, signaling        |
| cp_overload        | Security — CP flood     | CPU, setup delay, latency        |

---

## Auto-Remediation Actions

| Action                   | Target Root Cause           | Effectiveness |
| ------------------------ | --------------------------- | ------------- |
| increase_tx_power        | Radio degradation, coverage | 72%           |
| antenna_tilt_adjust      | Interference, radio         | 68%           |
| load_balancing           | Congestion, PRB overload    | 82%           |
| handover_optimization    | Mobility failure            | 70%           |
| qos_threshold_adjustment | QoE degradation             | 65%           |
| congestion_control       | Congestion, signaling storm | 85%           |
| traffic_rerouting        | Backhaul, transport         | 78%           |
| scheduler_optimization   | PRB overload                | 67%           |
| node_restart             | Hardware fault              | 88%           |
| emergency_cell_reset     | Critical / cascading        | 95%           |

Action selection uses **UCB1 multi-armed bandit** for online learning of
effectiveness per (root_cause, action) pair.

---

## Installation

```bash
# 1. Create virtual environment
python -m venv venv
# Windows:
source venv/Scripts/activate
# Linux/Mac:
source venv/Scripts/activate

# 2. Install dependencies
cd ai_ran_fault_detection
pip install -r requirements.txt

# 3. Optional: for SHAP explanations
pip install shap

# 4. Optional: for ARIMA forecasting
pip install statsmodels

# 5. Optional: for Kafka streaming
pip install kafka-python
```

---

## Running the Platform

### Batch Mode (Recommended First Run)

```bash
cd ai_ran_fault_detection
python main.py --mode batch --hours 6
```

### Demo Mode (Quick 2-hour run)

```bash
python main.py --mode demo
```

### Live Stream Mode

```bash
python main.py --mode stream --hours 12 --speed 60
```

### Streamlit Dashboard

```bash
python main.py --mode dashboard
# or directly:
streamlit run dashboard/app.py
```

Then open: **http://localhost:8501**

---

## Dashboard Panels

1. **Network State Panel** — Per-cell health cards (🟢 Healthy / 🟡 Degraded / 🔴 Critical)
2. **RAN Network Topology** — Interactive NetworkX+Plotly topology with fault propagation arrows
3. **KPI Monitoring** — Time-series with anomaly markers, rolling average, threshold bands
4. **AI Anomaly Detection** — Score timeline, anomaly distribution pie, fault type breakdown
5. **Root Cause Analysis** — Ranked causes with confidence bars + evidence per rule
6. **Auto-Remediation Panel** — Action timeline, success/failure stats, effectiveness table
7. **Explainable AI** — Feature importance, SHAP waterfall (if installed), KPI contribution
8. **Predictive Analytics** — Early-warning alerts before KPI breach, outage probability
9. **Digital Twin Snapshots** — Live cell state mirror for what-if analysis
10. **Data Export** — Download fault log and KPI CSV

---

## Sample Output (Batch Mode)

```
════════════════════════════════════════════════════════════
  AI-RAN PIPELINE SUMMARY
════════════════════════════════════════════════════════════
  Simulation duration  : 6h
  Total KPI samples    : 1,800 (5 cells × 360 minutes)
  Fault events         : 87
  Remediation actions  : 54
  Predictive alerts    : 23

  Cell Network States:
    🟢 Cell_001: Healthy / Minor  (score=0.142)
    🟡 Cell_002: Degraded / Major (score=0.561)
    🔴 Cell_003: Critical / Critical (score=0.831)
    🟢 Cell_004: Healthy / Minor  (score=0.098)
    🟡 Cell_005: Degraded / Minor (score=0.412)

  Remediation Effectiveness:
    congestion_control          | success=78%  | n=12
    load_balancing              | success=83%  | n=9
    traffic_rerouting           | success=71%  | n=7
    node_restart                | success=90%  | n=4
════════════════════════════════════════════════════════════
```

---

## AI Model Details

### Isolation Forest (Primary — Unsupervised)

- Trained on **healthy KPI samples only** (no labels needed)
- Anomaly score = inverted path length through random trees
- Contamination parameter = 8% (matches injection rate)
- Score converted to [0,1] via min-max normalisation

### Random Forest Classifier (Supervised)

- 200 estimators, max depth 12, balanced class weights
- Trained on labelled fault_type column (13 classes)
- Output: class probability vector → fault type + confidence
- Evaluated with F1-macro on 20% test split

### Ensemble Scoring

```
anomaly_score = 0.55 × iso_score + 0.45 × rf_anomaly_score
pred_anomaly = 1 if anomaly_score >= 0.50
```

### XAI Methods

- **SHAP TreeExplainer**: local feature attribution per prediction (requires `pip install shap`)
- **Feature Importance**: global RF intrinsic importance ranking
- **KPI Contribution**: z-score deviation from healthy mean (always available)
- **Narrative Generator**: human-readable NOC alert text

---

## Extending the Platform

### Add a New Fault Type

1. Add entry to `AnomalyProfile.PROFILES` in `data/synthetic_kpi_generator.py`
2. Add entry to `ROOT_CAUSE_SIGNATURES` in `models/root_cause_model.py`
3. Map to remediation actions in `REMEDIATION_CONFIG` in `utils/config.py`

### Add a New KPI

1. Add to `_BASELINE` and `_NOISE_STD` in `synthetic_kpi_generator.py`
2. Add to `KPI_THRESHOLDS` in `utils/telecom_thresholds.py`
3. Add to `ML_FEATURE_KPIS` list

### Enable LSTM Forecasting

```python
# In engine/closed_loop_controller.py
self.predictor = PredictiveAnalyticsEngine(method="lstm", horizon=10)
# Requires: pip install tensorflow
```

### Enable Kafka Streaming

```python
# In utils/config.py
STREAMING_CONFIG["use_kafka"] = True
# Requires: pip install kafka-python + running Kafka broker
```

---

## Future Research Directions

1. **Reinforcement Learning**: Replace UCB1 with PPO/SAC (Stable-Baselines3) for optimal action selection
2. **Graph Neural Networks**: Model inter-cell relationships for cascade prediction
3. **Federated Learning**: Distributed model training across multiple RAN vendors
4. **Digital Twin Integration**: Real-time twin synchronisation with physical network
5. **Intent-Based Networking**: Natural language → policy → automated enforcement
6. **O-RAN xApp deployment**: Package the anomaly detector as a Near-RT RIC xApp

---

## Citation (for Research Use)

```bibtex
@software{ai_ran_fault_detection_2024,
  title     = {AI-Driven Network Fault Detection and Auto-Remediation System for Telecom Networks},
  year      = {2024},
  note      = {Aligned with 3GPP TS 28.541, O-RAN WG2, ETSI ZSM},
  keywords  = {AIOps, O-RAN, SON, 5G, anomaly detection, self-healing}
}
```
