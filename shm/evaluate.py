"""End-to-end evaluation: Fixed vs Adaptive Self-Recovering SHM Network (Stage 6)."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from shm.damage_detector import DamageBaselineModel
from shm.fault_detector import detect_channel_fault, inject_fault
from shm.fault_model import ChannelStatus, FaultType, RecoveryState
from shm.features import extract_features
from shm.simulator import ThreeStoreySimulator
from shm.virtual_sensor import VirtualSensorEstimator


@dataclass
class EvalMetrics:
    precision: float
    recall: float
    false_alarm_rate: float
    fault_clf_accuracy: float
    mean_recovery_steps: float


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def run_evaluation(seed: int = 101) -> Tuple[EvalMetrics, EvalMetrics]:
    sim = ThreeStoreySimulator(seed=seed)
    rng = np.random.default_rng(seed)

    # 1. Fit baseline on healthy runs across temperatures
    temps_train = [12.0, 18.0, 22.0, 28.0, 35.0]
    healthy_feats = []
    healthy_accels = []
    for t in temps_train:
        res = sim.simulate(duration_s=10.0, fs_hz=200.0, temp_c=t)
        healthy_accels.append(res.accel_g[:, 1:])
        healthy_feats.append(extract_features(res.accel_g[:, 1:], fs_hz=res.fs_hz))

    detector = DamageBaselineModel(threshold=1.5)
    detector.fit(healthy_feats, temps_train)

    baseline_concat = np.vstack(healthy_accels)
    baseline_rms = float(np.sqrt(np.mean(baseline_concat[:, 1] ** 2)))

    vs = VirtualSensorEstimator()
    vs.fit_channel(target_idx=1, neighbour_indices=[0, 2], healthy_accel=baseline_concat)

    # 2. Test scenarios: (is_damaged, fault_type)
    fault_types = [
        FaultType.NONE,
        FaultType.STUCK,
        FaultType.DRIFTING,
        FaultType.NOISY,
        FaultType.BIASED,
        FaultType.SILENT,
    ]
    scenarios: List[Tuple[bool, FaultType, float]] = []
    for ft in fault_types:
        scenarios.append((False, ft, 26.0))
        scenarios.append((True, ft, 26.0))

    fixed_tp = fixed_fp = fixed_fn = fixed_tn = 0
    adapt_tp = adapt_fp = adapt_fn = adapt_tn = 0
    fault_correct = 0
    fault_total = 0
    recovery_steps: List[int] = []

    for is_dmg, ft, temp_c in scenarios:
        dmg_ratios = (0.30, 0.0, 0.0) if is_dmg else (0.0, 0.0, 0.0)
        res = sim.simulate(duration_s=10.0, fs_hz=200.0, temp_c=temp_c, damage_ratios=dmg_ratios)
        accel = res.accel_g[:, 1:].copy()
        accel[:, 1] = inject_fault(accel[:, 1], ft, rng=rng)

        # Fixed network (no recovery)
        if np.any(np.isnan(accel)):
            fixed_pred = True  # NaN/silent crashes/triggers alarm in naive fixed pipeline
        else:
            f_fixed = extract_features(accel, fs_hz=res.fs_hz)
            fixed_pred = detector.score(f_fixed, temp_c=temp_c).is_damaged

        if is_dmg and fixed_pred:
            fixed_tp += 1
        elif not is_dmg and fixed_pred:
            fixed_fp += 1
        elif is_dmg and not fixed_pred:
            fixed_fn += 1
        else:
            fixed_tn += 1

        # Adaptive network (fault detection + quarantine + virtual sensor)
        detected_ft = detect_channel_fault(accel[:, 1], baseline_rms=baseline_rms)
        if ft != FaultType.NONE:
            fault_total += 1
            if detected_ft == ft:
                fault_correct += 1

        if detected_ft != FaultType.NONE:
            ch = ChannelStatus(channel_id="S2_Z", node_id="node_2")
            steps = 0
            while ch.state != RecoveryState.QUARANTINED:
                ch.escalate(detected_ft, has_valid_reference=False)
                steps += 1
            recovery_steps.append(steps)
            est = vs.estimate(target_idx=1, accel=accel)
            accel[:, 1] = est.values

        f_adapt = extract_features(accel, fs_hz=res.fs_hz)
        adapt_pred = detector.score(f_adapt, temp_c=temp_c).is_damaged

        if is_dmg and adapt_pred:
            adapt_tp += 1
        elif not is_dmg and adapt_pred:
            adapt_fp += 1
        elif is_dmg and not adapt_pred:
            adapt_fn += 1
        else:
            adapt_tn += 1

    fixed_metrics = EvalMetrics(
        precision=_safe_div(fixed_tp, fixed_tp + fixed_fp),
        recall=_safe_div(fixed_tp, fixed_tp + fixed_fn),
        false_alarm_rate=_safe_div(fixed_fp, fixed_fp + fixed_tn),
        fault_clf_accuracy=0.0,
        mean_recovery_steps=0.0,
    )
    adapt_metrics = EvalMetrics(
        precision=_safe_div(adapt_tp, adapt_tp + adapt_fp),
        recall=_safe_div(adapt_tp, adapt_tp + adapt_fn),
        false_alarm_rate=_safe_div(adapt_fp, adapt_fp + adapt_tn),
        fault_clf_accuracy=_safe_div(fault_correct, fault_total),
        mean_recovery_steps=float(np.mean(recovery_steps)) if recovery_steps else 0.0,
    )
    return fixed_metrics, adapt_metrics


if __name__ == "__main__":
    fixed, adapt = run_evaluation()
    print("=== Evaluation Results (Fixed vs Adaptive) ===")
    print(f"Fixed   : Precision={fixed.precision:.2f}, Recall={fixed.recall:.2f}, FAR={fixed.false_alarm_rate:.2f}")
    print(
        f"Adaptive: Precision={adapt.precision:.2f}, Recall={adapt.recall:.2f}, "
        f"FAR={adapt.false_alarm_rate:.2f}, FaultAcc={adapt.fault_clf_accuracy:.2f}, "
        f"MeanRecoverySteps={adapt.mean_recovery_steps:.1f}"
    )
