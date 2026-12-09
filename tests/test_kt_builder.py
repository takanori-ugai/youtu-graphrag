import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from models.constructor.kt_gen import KTBuilder


class KTBuilderTest(unittest.TestCase):
    def setUp(self):
        self.builder = KTBuilder.__new__(KTBuilder)
        self.builder.dataset_name = "test"

    def test_extraction_keeps_valid_entries_when_a_triple_is_malformed(self):
        attributes = {"Alice": ["author"]}
        valid = ["Alice", "leads", "Alpha"]
        payload = {"attributes": attributes, "triples": [valid, ["incomplete"], [1, "leads", "Alpha"]]}

        with patch.object(self.builder, "_get_construction_prompt"), patch.object(self.builder, "extract_with_llm"):
            with patch.object(self.builder, "_validate_and_parse_llm_response", return_value=payload):
                result = self.builder._extract_chunk("chunk")
            with patch.object(self.builder, "_validate_and_parse_llm_response", return_value=[]):
                self.assertEqual({}, self.builder._extract_chunk("chunk"))

        self.assertEqual(attributes, result["attributes"])
        self.assertEqual([valid], result["triples"])

    def test_schema_refreshes_when_another_builder_already_saved_the_type(self):
        with tempfile.TemporaryDirectory() as temp:
            schema_path = Path(temp) / "schema.json"
            schema_path.write_text(json.dumps({"Nodes": ["Person", "Author"]}), encoding="utf-8")
            self.builder.schema_path = schema_path
            self.builder.schema = {"Nodes": ["Person"]}

            with patch("models.constructor.kt_gen.os.replace") as replace:
                self.builder._update_schema_with_new_types({"Nodes": ["Author"]})
            replace.assert_not_called()
            self.assertEqual({"Nodes": ["Person", "Author"]}, self.builder.schema)

            with patch("models.constructor.kt_gen.os.replace", side_effect=OSError("failed")):
                self.builder._update_schema_with_new_types({"Nodes": ["Publisher"]})
            self.assertEqual({"Nodes": ["Person", "Author"]}, self.builder.schema)
