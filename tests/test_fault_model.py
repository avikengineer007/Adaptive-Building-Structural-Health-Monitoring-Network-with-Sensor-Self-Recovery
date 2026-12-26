import unittest

from shm.fault_model import (
    ChannelStatus,
    FaultType,
    RecoveryState,
    SeparationVerdict,
    separate_fault_from_structure,
)


class TestFaultModel(unittest.TestCase):
    def test_escalation_order_without_reference_skips_recalibrate(self):
        ch = ChannelStatus(channel_id="S1_Z", node_id="node_1")
        self.assertEqual(ch.escalate(FaultType.STUCK, has_valid_reference=False), RecoveryState.RESET)
        self.assertEqual(ch.escalate(FaultType.STUCK, has_valid_reference=False), RecoveryState.REINITIALIZE)
        self.assertEqual(ch.escalate(FaultType.STUCK, has_valid_reference=False), RecoveryState.QUARANTINED)
        self.assertTrue(ch.is_estimated)

    def test_escalation_order_with_reference_includes_recalibrate(self):
        ch = ChannelStatus(channel_id="S1_Z", node_id="node_1")
        self.assertEqual(ch.escalate(FaultType.BIASED, has_valid_reference=True), RecoveryState.RESET)
        self.assertEqual(ch.escalate(FaultType.BIASED, has_valid_reference=True), RecoveryState.REINITIALIZE)
        self.assertEqual(ch.escalate(FaultType.BIASED, has_valid_reference=True), RecoveryState.RECALIBRATE)
        self.assertEqual(ch.escalate(FaultType.BIASED, has_valid_reference=True), RecoveryState.QUARANTINED)

    def test_readmission_requires_consecutive_passes(self):
        ch = ChannelStatus(channel_id="S2_Z", node_id="node_2")
        for _ in range(4):
            ch.escalate(FaultType.NOISY, has_valid_reference=True)
        self.assertEqual(ch.state, RecoveryState.QUARANTINED)

        ch.record_health_check(passed=True, required_passes=3)
        self.assertEqual(ch.state, RecoveryState.READMIT_PROBATION)
        ch.record_health_check(passed=False, required_passes=3)
        self.assertEqual(ch.state, RecoveryState.QUARANTINED)
        self.assertTrue(ch.is_estimated)

        for _ in range(3):
            ch.record_health_check(passed=True, required_passes=3)
        self.assertEqual(ch.state, RecoveryState.HEALTHY)
        self.assertFalse(ch.is_estimated)

    def test_separation_verdicts(self):
        self.assertEqual(
            separate_fault_from_structure(False, {"S1": False, "S3": False}),
            SeparationVerdict.NOMINAL,
        )
        self.assertEqual(
            separate_fault_from_structure(True, {"S1": False, "S3": False}),
            SeparationVerdict.SENSOR_FAULT,
        )
        self.assertEqual(
            separate_fault_from_structure(True, {"S1": True, "S3": True}),
            SeparationVerdict.STRUCTURAL_CHANGE,
        )
        self.assertEqual(
            separate_fault_from_structure(True, {"S1": False}),
            SeparationVerdict.UNCERTAIN,
        )


if __name__ == "__main__":
    unittest.main()
