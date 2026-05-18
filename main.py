"""
AI-RAN Fault Detection & Auto-Remediation — Main Entry Point.

Modes:
  1. batch    : Generate data → Train → Run full pipeline → Print summary
  2. stream   : Train then start live streaming simulation
  3. demo     : Quick 2-hour demo with printed results
  4. dashboard: Launch Streamlit dashboard (calls subprocess)

Usage:
    python main.py                     # batch mode (default)
    python main.py --mode demo
    python main.py --mode stream --speed 120
    python main.py --mode dashboard
    python main.py --hours 12 --mode batch
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

# Ensure project root is on path when running from project directory
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.logger import get_logger

log = get_logger("main")


def run_batch(hours: int = 6) -> None:
    from engine.closed_loop_controller import ClosedLoopController
    log.info(f"=== BATCH MODE | Simulation: {hours}h ===")
    ctrl = ClosedLoopController(simulation_duration_hours=hours)
    summary = ctrl.train_and_run()

    print("\n" + "=" * 60)
    print("  AI-RAN PIPELINE SUMMARY")
    print("=" * 60)
    print(f"  Simulation duration  : {hours}h")
    print(f"  Total KPI samples    : {summary['total_samples']:,}")
    print(f"  Fault events         : {summary['total_fault_events']:,}")
    print(f"  Remediation actions  : {summary['total_remediation_actions']:,}")
    print(f"  Predictive alerts    : {summary['predictive_alerts']:,}")
    print()
    print("  Cell Network States:")
    for cid, state in summary["cell_states"].items():
        icon = "🟢" if state["state"] == "Healthy" else "🟡" if state["state"] == "Degraded" else "🔴"
        print(f"    {icon} {cid}: {state['state']} / {state['severity']} "
              f"(score={state['rolling_score']:.3f}, violations={state['consecutive_violations']})")
    print()
    print("  Remediation Effectiveness:")
    eff_df = ctrl.rem_engine.get_effectiveness_summary()
    if not eff_df.empty:
        for _, row in eff_df.iterrows():
            print(f"    {row['action_id']:35s} | success={row['success_rate']:.0%} | n={int(row['total'])}")
    else:
        print("    (no completed validations in this run)")
    print("=" * 60)


def run_stream(hours: int = 6, speed: int = 60) -> None:
    from engine.closed_loop_controller import ClosedLoopController
    log.info(f"=== STREAM MODE | Simulation: {hours}h | Speed: {speed}× ===")
    ctrl = ClosedLoopController(simulation_duration_hours=hours, stream_speed_multiplier=speed)

    log.info("Training models on historical data…")
    ctrl.train()

    log.info("Starting live stream…")
    ctrl.start_stream()

    print("\nStreaming live KPI data. Press Ctrl+C to stop.\n")
    try:
        while ctrl.is_streaming():
            states = ctrl.fd_engine.get_current_states()
            line = "  |  ".join(
                f"{cid}: {s['state'][:3]}({s['rolling_score']:.2f})"
                for cid, s in states.items()
            )
            print(f"\r[LIVE] {line}", end="", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.stop_stream()
        print("\n\nStream stopped.")
        print(f"Fault events: {len(ctrl.fd_engine.get_fault_log())}")
        print(f"Remediations: {len(ctrl.rem_engine.get_history())}")


def run_demo() -> None:
    log.info("=== DEMO MODE (2h simulation) ===")
    run_batch(hours=2)


def run_dashboard() -> None:
    """Launch the Streamlit dashboard as a subprocess."""
    app_path = os.path.join(_ROOT, "dashboard", "app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", app_path,
           "--server.headless", "false",
           "--browser.gatherUsageStats", "false",
           "--theme.base", "dark"]
    log.info(f"Launching dashboard: {' '.join(cmd)}")
    print(f"\n📡 Launching AI-RAN Dashboard at http://localhost:8501\n")
    subprocess.run(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-RAN Fault Detection Platform")
    parser.add_argument("--mode", choices=["batch", "stream", "demo", "dashboard"],
                        default="batch", help="Operating mode")
    parser.add_argument("--hours", type=int, default=6, help="Simulation duration in hours")
    parser.add_argument("--speed", type=int, default=60, help="Stream replay speed multiplier")
    args = parser.parse_args()

    print("""
╔══════════════════════════════════════════════════════════════════╗
║   AI-Driven Network Fault Detection & Auto-Remediation System   ║
║   Telecom AI Operations Platform (AIOps)                        ║
║   O-RAN · 3GPP SON · 5G Core · ETSI ZSM Aligned               ║
╚══════════════════════════════════════════════════════════════════╝
""")

    if args.mode == "batch":
        run_batch(hours=args.hours)
    elif args.mode == "stream":
        run_stream(hours=args.hours, speed=args.speed)
    elif args.mode == "demo":
        run_demo()
    elif args.mode == "dashboard":
        run_dashboard()


if __name__ == "__main__":
    main()
