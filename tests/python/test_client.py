import unittest
from python.client import AIMemoryClient
import os

class TestAIMemoryClient(unittest.TestCase):
    def setUp(self):
        # Using a small model for testing if possible, or mocking
        # For now, this is a placeholder for a real integration test
        pass

    def test_basic_flow(self):
        # Note: This requires the aimemory module to be compiled
        # client = AIMemoryClient(index_type="brute_force")
        # id = client.remember("This is a test memory")
        # self.assertTrue(id.startswith("mem_"))
        # results = client.recall("test")
        # self.assertGreater(len(results), 0)
        pass

if __name__ == "__main__":
    unittest.main()
