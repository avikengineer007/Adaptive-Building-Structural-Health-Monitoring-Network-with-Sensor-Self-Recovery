# Public SHM Benchmark Terms of Use & Integration Notes

1. **IASC-ASCE Structural Health Monitoring Benchmark (Phase I & II)**
   - **Source:** University of British Columbia / IASC-ASCE Task Group on SHM.
   - **Terms of Use:** Publicly available for academic and non-commercial research with proper citation (Johnson et al., 2004, *Journal of Engineering Mechanics*). Do not redistribute raw proprietary formats without attribution.
   - **Integration:** Our `shm.simulator.BenchmarkAdapter` normalizes 3-storey/4-storey acceleration matrices `(n_samples, n_channels)` at `fs` Hz into the same `SensorFrame` stream used by the simulator.

2. **LANL 3-Storey Frame Structure Dataset**
   - **Source:** Los Alamos National Laboratory (LANL) Engineering Institute SHM Data Repository.
   - **Terms of Use:** Released for open research and educational use; requires citing Figueiredo et al. (2009), *Los Alamos National Laboratory Report LA-14393*.
   - **Integration:** `BenchmarkAdapter.from_array(...)` ingests LANL time-series matrices (channels 2–5: base + 3 storeys) directly into the Stage 3–4 pipeline.
