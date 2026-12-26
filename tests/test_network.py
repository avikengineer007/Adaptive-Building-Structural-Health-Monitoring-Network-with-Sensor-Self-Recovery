import unittest

from shm.network import NetworkNode, SensorPacket


class TestSelfHealingNetwork(unittest.TestCase):
    def test_reroute_and_buffer_flush(self):
        n1 = NetworkNode(node_id="node_1", neighbours=["node_2"])
        n2 = NetworkNode(node_id="node_2", neighbours=["node_1"])
        nodes = {"node_1": n1, "node_2": n2}
        inbox: list[SensorPacket] = []

        # Direct link fails on node_1 -> reroutes through node_2
        n1.direct_gateway_ok = False
        status = n1.sample_and_send(
            SensorPacket("node_1", 1, 5.0, (0.0, 0.0, 1.0), 22.0),
            nodes,
            inbox,
        )
        self.assertEqual(status, "REROUTED:node_2")
        self.assertEqual(len(inbox), 1)

        # Relay node_2 also dies -> node_1 buffers
        n2.alive = False
        status = n1.sample_and_send(
            SensorPacket("node_1", 2, 10.0, (0.0, 0.0, 1.0), 22.0),
            nodes,
            inbox,
        )
        self.assertEqual(status, "BUFFERED")
        self.assertEqual(len(n1.buffer), 1)

        # Direct link recovers -> flushes buffer + delivers new packet
        n1.direct_gateway_ok = True
        status = n1.sample_and_send(
            SensorPacket("node_1", 3, 15.0, (0.0, 0.0, 1.0), 22.0),
            nodes,
            inbox,
        )
        self.assertEqual(status, "DIRECT")
        self.assertEqual(len(n1.buffer), 0)
        self.assertEqual(len(inbox), 3)


if __name__ == "__main__":
    unittest.main()
