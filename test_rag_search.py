import unittest
from unittest.mock import patch
import numpy as np

import rag_search

# Synthetic fixtures to exercise ranking without publishing or relying on a CV.
FIXTURE = """1. IDENTITY AND PROFESSIONAL POSITIONING
Product Manager. Data Product Owner. Product discovery.
2. PROFESSIONAL EXPERIENCE
ACOUSTIC
Latest employer. Example campaign work.
RWAZI
Example user analysis.
SOLERA
Example product backlog and sprint work.
LOCONAV
Example discovery work.
"""


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = rag_search.make_chunks(FIXTURE)
        self.patch = patch.object(rag_search, "CHUNKS", self.chunks)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def keyword_context(self, question):
        with patch.object(rag_search, "get_semantic_index", side_effect=RuntimeError("offline")):
            return rag_search.retrieve_context(question)

    def test_latest_role_does_not_mix_employers(self):
        result = self.keyword_context("What was the most recent role?")
        self.assertIn("Latest employer", result)
        self.assertNotIn("LOCONAV", result)

    def test_specific_employer(self):
        result = self.keyword_context("What happened at Solera with product backlog?")
        self.assertIn("product backlog", result)
        self.assertNotIn("ACOUSTIC", result)

    def test_target_roles(self):
        self.assertIn("Product Manager", self.keyword_context("What product roles are you targeting?"))

    def test_unrelated_query(self):
        self.assertEqual("", self.keyword_context("volcanic eruptions on Mars"))

    def test_empty_query(self):
        self.assertEqual("", rag_search.retrieve_context("  "))

    def test_multiple_employers(self):
        result = self.keyword_context("Compare Acoustic and Rwazi")
        self.assertIn("ACOUSTIC", result)
        self.assertIn("RWAZI", result)

    def test_semantic_rank(self):
        vectors = np.eye(len(self.chunks), dtype=np.float32)
        class FakeModel:
            def embed(self, values):
                yield vectors[0]
        with patch.object(rag_search, "get_semantic_index", return_value=(FakeModel(), vectors)):
            self.assertIn("Product Manager", rag_search.retrieve_context("Product discovery", top_k=1))


if __name__ == "__main__":
    unittest.main()
