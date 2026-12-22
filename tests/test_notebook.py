"""Check the archived notebook without training or downloading CIFAKE."""
import base64
import json
from pathlib import Path
import unittest


class ArchiveTests(unittest.TestCase):
    def test_saved_searches_and_plots(self):
        notebook = next(Path(__file__).resolve().parents[1].glob("*.ipynb"))
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        source = "\n".join("".join(c["source"]) for c in cells)
        outputs = [o for c in cells for o in c.get("outputs", [])]
        log = "".join("".join(o.get("text", [])) for o in outputs)
        for name in ("simulated_annealing", "tabu_search", "hill_climb"):
            self.assertIn(f"def {name}(", source)
        self.assertIn("Tabu Search", log)
        self.assertIn("Simulated Annealing", log)
        images = [o["data"]["image/png"] for o in outputs if "image/png" in o.get("data", {})]
        self.assertTrue(images)
        for image in images:
            self.assertTrue(base64.b64decode(image).startswith(b"\x89PNG"))
