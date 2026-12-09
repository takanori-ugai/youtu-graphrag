import json
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import torch

from utils.graph_processor import load_graph
from utils.tree_comm import FastTreeComm


FIXTURES = Path(__file__).resolve().parents[1] / "kotlin/src/test/resources/parity"


class KotlinParityTest(unittest.TestCase):
    def test_treecomm_embedding_inputs_and_partitions(self):
        fixture = json.loads((FIXTURES / "treecomm.json").read_text())
        graph = nx.MultiDiGraph()
        for source, relation, target in fixture["edges"]:
            for node in (source, target):
                label, name = fixture["nodes"][node]
                graph.add_node(node, label=label, properties={"name": name})
            graph.add_edge(source, target, relation=relation)

        class FixedModel:
            def encode(self, texts, **kwargs):
                return torch.tensor([fixture["vectors"][text] for text in texts], dtype=torch.float32)

        for case in fixture["cases"]:
            with self.subTest(case=case), patch("utils.tree_comm.SentenceTransformer", return_value=FixedModel()), \
                    patch("utils.tree_comm.call_llm_api.LLMCompletionCall"), \
                    patch("utils.tree_comm.get_config", return_value=None):
                tree = FastTreeComm(graph)
                entity_ids = [node for node, data in graph.nodes(data=True) if data["label"] == "entity"]
                partition = tree.detect_communities(entity_ids, merge_threshold=case["threshold"],
                                                    max_total_communities=case["limit"])
                actual = sorted(sorted(group) for group in partition.values())
                self.assertEqual(case["partition"], actual)
                self.assertCountEqual(fixture["vectors"], [" ".join(tree._get_triple_strings(node)) or tree.node_names[node]
                                                            for node in entity_ids])

    def test_python_loads_kotlin_graphml_properties(self):
        graph = load_graph(str(FIXTURES / "kotlin.graphml"))
        self.assertEqual(graph.nodes["n0"]["properties"], {"name": "東京 & 江戸", "chunk id": "c1"})
        self.assertEqual(graph.nodes["n1"]["properties"], {"name": "日本"})
