import sys, os
sys.path.insert(0, os.getcwd())

print("1. Testing KPI Generator...")
from data.synthetic_kpi_generator import SyntheticKPIGenerator
gen = SyntheticKPIGenerator(cell_id="Cell_001", cell_type="macro_5G_NR", duration_hours=1)
df = gen.generate()
assert len(df) == 60, f"Expected 60 samples, got {len(df)}"
assert df["anomaly_label"].dtype.kind in "iu"
print(f"   OK: {len(df)} samples, {df['anomaly_label'].sum()} anomalies, {len(df.columns)} columns")

print("2. Testing Multi-Cell Simulator...")
from data.multi_cell_simulator import MultiCellSimulator
sim = MultiCellSimulator(duration_h=1)
cell_dfs, combined = sim.simulate()
assert len(cell_dfs) == 5
assert len(combined) == 300  # 5 cells * 60 samples
print(f"   OK: {len(cell_dfs)} cells, {len(combined)} total samples")

print("3. Testing Anomaly Detector...")
from models.anomaly_detector import TelecomAnomalyDetector
detector = TelecomAnomalyDetector()
detector.fit(combined)
preds = detector.predict(combined.tail(20))
assert "anomaly_score" in preds.columns
assert "pred_fault_type" in preds.columns
n_anom = preds["pred_anomaly"].sum()
print(f"   OK: trained & predicted, {n_anom}/20 anomalies flagged")

print("4. Testing Root Cause Analyzer...")
from models.root_cause_model import RootCauseAnalyzer
rca = RootCauseAnalyzer()
rca.train(combined)
snap = combined.iloc[-1].to_dict()
causes = rca.analyze("Cell_001", snap, anomaly_score=0.7)
assert len(causes) > 0
print(f"   OK: top cause = {causes[0]['cause']} (conf={causes[0]['confidence']:.2%})")

print("5. Testing Fault Detection Engine...")
from engine.fault_detection import FaultDetectionEngine
fd = FaultDetectionEngine()
events = fd.process_batch("Cell_001", cell_dfs["Cell_001"], detector.predict(cell_dfs["Cell_001"]))
states = fd.get_current_states()
assert "Cell_001" in states
print(f"   OK: {len(events)} fault events, state={states['Cell_001']['state']}")

print("6. Testing Severity Engine...")
from engine.severity_engine import SeverityEngine
sev = SeverityEngine()
if events:
    report = sev.evaluate(events[0])
    print(f"   OK: severity={report.severity_level}, score={report.severity_score:.3f}")
else:
    print("   OK: (no events in 1h window to evaluate)")

print("7. Testing Remediation Engine...")
from engine.remediation_engine import RemediationEngine
rem = RemediationEngine()
if events:
    from engine.severity_engine import SeverityEngine
    sev2 = SeverityEngine()
    rep = sev2.evaluate(events[0])
    causes2 = rca.analyze("Cell_001", events[0].kpi_snapshot, anomaly_score=events[0].anomaly_score)
    action = rem.handle_fault(events[0], rep, causes2)
    print(f"   OK: action triggered = {action.action_id if action else 'None (cooldown)'}")
else:
    print("   OK: (no events to remediate)")

print("8. Testing Predictive Analytics...")
from models.predictor import PredictiveAnalyticsEngine
pred = PredictiveAnalyticsEngine(method="rolling", horizon=5)
alerts = pred.analyze("Cell_001", cell_dfs["Cell_001"])
print(f"   OK: {len(alerts)} predictive alerts")

print("")
print("All smoke tests passed!")
