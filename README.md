# Adaptive Building Structural Health Monitoring Network with Sensor Self-Recovery

> **SAFETY DISCLAIMER:** This is a **research prototype**, not a certified building safety system. It must not be used for life-safety decisions or code-compliant structural monitoring.

## Overview
An adaptive Structural Health Monitoring (SHM) network for a scaled 3-storey frame model (and simulated/benchmark structures) using 4–6 ESP32 nodes with accelerometers and temperature sensors, ESP-NOW communication, and a Python gateway. The system detects sensor faults, separates them from structural damage, recovers or quarantines faulty channels, estimates quarantined channels via virtual sensors with uncertainty bounds, and reroutes around failed nodes.

## Stages
1. **Stage 1:** Design document and fault model *(Current)*
2. **Stage 2:** Structural simulator and data pipeline
3. **Stage 3:** Damage detection baselines (temperature/loading compensated)
4. **Stage 4:** Sensor fault detection, recovery, and virtual sensors
5. **Stage 5:** ESP32 firmware and self-healing ESP-NOW network
6. **Stage 6:** Scale-model tests, dashboard, and final evaluation report

## Quick Start (Stage 1)
Run the fault model tests and demo:
```powershell
python -m unittest discover -s tests -v
python -m shm.fault_model
```
