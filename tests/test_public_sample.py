"""Check the public format fixture and source grouping on CPU with the standard library."""

import json
import re
import unittest
from pathlib import Path

from src.palmistry.schema import (
    REQUIRED_LINE_NAMES,
    TOP_LEVEL_KEY,
    canonicalize_palmistry_json,
    load_palmistry_payload,
    validate_palmistry_payload,
)
from tools.split_sft_dataset import DEFAULT_CLUSTER_REGEX, cluster_key_for_record


EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"


class PublicSampleTests(unittest.TestCase):
    def test_training_record_matches_manifest_and_schema(self):
        manifest = (EXAMPLES / "palmistry_teacher_manifest.sample.jsonl").read_text(encoding="utf-8")
        images = {row["id"]: row["image"] for row in map(json.loads, manifest.splitlines())}
        rows = json.loads((EXAMPLES / "palmistry_llava.sample.json").read_text(encoding="utf-8"))
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(images[row["id"]], row["image"])
            prompt, target = row["conversations"]
            self.assertEqual((prompt["from"], target["from"]), ("human", "gpt"))
            self.assertEqual(prompt["value"].count("<image>"), 1)
            payload = load_palmistry_payload(target["value"])
            self.assertEqual(validate_palmistry_payload(payload), [])
            self.assertEqual(json.loads(canonicalize_palmistry_json(payload)), payload)
            lines = payload[TOP_LEVEL_KEY]["lines"]
            del lines[REQUIRED_LINE_NAMES[0]]
            self.assertTrue(validate_palmistry_payload(payload))

    def test_augmented_filenames_share_a_cluster(self):
        pattern = re.compile(DEFAULT_CLUSTER_REGEX)

        def key(name):
            return cluster_key_for_record({"image": name}, pattern)

        self.assertEqual(key("a.rf.001.jpg"), key("a.rf.002.jpg"))
        self.assertNotEqual(key("a.rf.001.jpg"), key("b.rf.001.jpg"))
