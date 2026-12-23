import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import colab_llm_worker as worker
import model_catalog as catalog


class ModelCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "profiles.json"
        self.profiles = copy.deepcopy(catalog.CATALOG)

    def load(self):
        self.path.write_text(json.dumps(self.profiles))
        with patch.dict(os.environ, COLAB_MODELS_CONFIG=str(self.path)):
            return catalog.load_catalog()

    def test_default_cache_and_workers_agree(self):
        rows = {name: (url, size) for name, url, size in catalog.drive_files(catalog.CATALOG)}
        for key in catalog.MODES:
            data = catalog.worker_config(key, catalog.CONTEXT_TARGETS[key], 20)
            self.assertEqual(data["model_alias"], f"colab-{key}")
            url, minimum = rows[data["model_file"]]
            self.assertEqual(url, f"https://huggingface.co/{data['hf_repo']}/resolve/main/{data['model_file']}")
            self.assertEqual(minimum, data["min_bytes"])

    def test_override_and_optional_files(self):
        self.profiles["flash"].update(hf_repo="example/demo", model_file="custom.gguf",
                                      mmproj_file="vision.gguf", mtp_file="draft.gguf", ctx_size=8192)
        result = self.load()
        self.assertIn(("vision.gguf", "https://huggingface.co/example/demo/resolve/main/vision.gguf", 1),
                      catalog.drive_files(result))
        with patch.object(catalog, "CATALOG", result):
            self.assertEqual("custom.gguf", catalog.worker_config("flash", 4096, 10)["model_file"])
            with self.assertRaises(ValueError):
                catalog.worker_config("flash", 16384, 5)

    def test_no_path_traversal_or_unexpected_fields(self):
        for field, bad in [("model_file", "../other.gguf"), ("hf_repo", "a/b/c"),
                           ("ctx_size", 0), ("min_bytes", -1), ("extra", "bad"),
                           ("lora_file", "/other.gguf"), ("lora_scale", 45)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.profiles = copy.deepcopy(catalog.CATALOG)
                self.profiles["daily"][field] = bad
                self.load()

    def test_detects_name_collision_in_drive(self):
        self.profiles["max"]["model_file"] = self.profiles["daily"]["model_file"]
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.load()

    def test_text_only_launch_omits_vision_and_draft(self):
        with patch.object(worker, "stop_backend_process"), patch.object(worker, "LLAMA_PROC"), \
                patch.object(worker, "LAST_LAUNCH_SPEC"), patch.object(worker.subprocess, "Popen") as spawn, \
                patch.object(worker.urllib.request, "urlopen", return_value=Mock(status=200)):
            spawn.return_value.poll.return_value = None
            self.assertTrue(worker.launch_llama_server("fixture", "model.gguf", "", {}, 8192, mtp_mode="none"))
            cmd = spawn.call_args.args[0]
            self.assertNotIn("--mmproj", cmd)
            self.assertNotIn("--spec-type", cmd)
            self.assertEqual(cmd[cmd.index("-c") + 1], "8192")
            self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
            self.assertEqual(cmd[cmd.index("--alias") + 1], worker.MODEL_ALIAS)
