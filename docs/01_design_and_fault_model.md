# Stage 1: Design Document & Fault Model

> **Safety Notice:** This is a research prototype, not a certified building safety system.

## 1. System Architecture
The system is divided into two mirrored layers so that all algorithms can be developed, tested, and benchmarked in simulation before hardware deployment:
1. **Sensor & Network Layer (Simulator / ESP32 + ESP-NOW):**
   - **Nodes:** 4–6 nodes distributed across the 3-storey frame (e.g., Base/Reference, Storey 1, Storey 2, Storey 3, plus optional redundant/relay nodes).
   - **Sensors per node:** Tri-axial MEMS accelerometer (e.g., ADXL345 / MPU6050 / ICM-20948) + temperature sensor (e.g., DS18B20 or on-chip/BME280).
   - **Sampling:** Time-synchronized vibration sampling (target 100–200 Hz) via gateway beacon / PTP-like offset estimation over ESP-NOW.
   - **Networking:** Star-mesh hybrid over ESP-NOW. Nodes buffer packets in ring buffers during outages and reroute via healthy neighbour relays if direct gateway link fails.
2. **Gateway & Analytics Layer (Python):**
   - **Ingest & Sync:** Receives frames, aligns timestamps, tracks packet loss and node heartbeats.
   - **Fault Detection & Self-Recovery:** Evaluates each channel for stuck, drifting, noisy, biased, or silent faults; cross-checks against neighbouring sensors to separate sensor faults from structural damage.
   - **Virtual Sensor:** Estimates quarantined channels from correlated neighbours, always tagged `is_estimated=True` with `uncertainty` ($\sigma$).
   - **SHM Pipeline:** Computes RMS, FFT, natural frequencies, and mode shapes; compares against temperature- and load-compensated healthy baselines.

## 2. Fault Model
| Fault Type | Mathematical / Behavioural Definition | Primary Detection Signal |
| :--- | :--- | :--- |
| **Stuck** | Output freezes at constant $c$ (or $\Delta x \approx 0$ for $N$ samples) | Near-zero rolling variance ($\sigma^2 < \epsilon_{\text{stuck}}$) |
| **Drifting** | Slow additive trend $b(t) = \alpha t$ | Moving-mean divergence from neighbour/baseline trend |
| **Noisy** | Excess broadband noise $\eta \sim \mathcal{N}(0, \sigma_{\text{fault}}^2)$ | High-frequency energy / RMS spike without neighbour agreement |
| **Biased** | Step offset $x'(t) = x(t) + B$ | Sudden DC shift not present in neighbours |
| **Silent** | No packets / NaNs / timeout $> T_{\text{timeout}}$ | Heartbeat / sequence gap |
| **Node Loss** | All channels on node silent simultaneously | Node-level heartbeat timeout |

## 3. Sensor vs. Structural Change Separation
- **Agreement Check:** When channel $i$ flags an anomaly, compare its residual/feature shift against spatially/modally correlated neighbours $\mathcal{N}(i)$.
- **Decision Rule:**
  - Neighbours agree on modal/RMS shift $\rightarrow$ **Structural Change** (or environmental shift if temperature-correlated).
  - Neighbours remain nominal $\rightarrow$ **Sensor Fault**.
  - Insufficient healthy neighbours or ambiguous correlation $\rightarrow$ **Uncertain** (flagged explicitly; never guessed).

## 4. Self-Recovery Escalation Order
1. **Reset:** Software/bus reset of the sensor peripheral.
2. **Reinitialize:** Re-apply configuration registers (ODR, range, filters).
3. **Recalibrate:** Re-zero DC bias/scale *only* when a valid reference exists (e.g., known quiescent state or healthy neighbour reference).
4. **Quarantine:** Isolate channel from direct SHM input; activate **Virtual Sensor** estimation from neighbours with explicit uncertainty.
5. **Re-admission:** A quarantined sensor is re-admitted only after passing consecutive health checks over a validation window $W_{\text{readmit}}$.
