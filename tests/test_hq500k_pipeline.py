from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
STAGE2_ROOT = ROOT / "colmap-trellis"
if str(STAGE2_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE2_ROOT))

import hq500k_pipeline as baseline
from stage2.contracts import ScaleMethod, ScaleRecord
from stage2.runner import Stage2Runner


class HQ500KBaselineTests(unittest.TestCase):
    def test_canonical_params_pin_producing_settings(self):
        params = baseline.canonical_params("fresh-run")
        self.assertEqual(params["dense_profile"], "detail_strict")
        self.assertEqual(params["stage2_base_triangles"], 500_000)
        self.assertEqual(params["stage2_target_triangles"], 500_000)
        self.assertEqual(params["stage2_native_max"], 1600)
        self.assertEqual(params["stage2_evidence_per_view"], 12_000)
        self.assertEqual(params["stage2_profile"], baseline.BASELINE_VERSION)
        self.assertEqual(tuple(params["stage2_code_paths"]), baseline.BASELINE_STAGE2_SOURCES)

    def test_graph_stops_at_consumed_parent_surface(self):
        names = tuple(name for name, _ in baseline.canonical_stages())
        self.assertEqual(names, baseline.PARENT_GRAPH)
        self.assertEqual(names[-2:], ("FillHoles", "RunStage2Core"))
        for redundant in ("DecimateMesh", "GenerateTextures", "PackageResults"):
            self.assertNotIn(redundant, names)

    def test_source_manifest_excludes_hybrid_research_modules(self):
        hashes = baseline.source_hashes()
        self.assertIn("colmap-trellis/stage2/classical_stack.py", hashes)
        self.assertIn("reconstruction_pipeline.py", hashes)
        self.assertNotIn("colmap-trellis/stage2/hybrid_stack.py", hashes)
        self.assertNotIn("colmap-trellis/stage2/backends/vggt_envelope.py", hashes)

    def test_stage2_runner_records_explicit_classical_code_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Stage2Runner(
                directory, "scoped-run", "classical", [], [0],
                ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN),
                code_paths=["__init__.py", "runner.py"])
            runner.run()
            manifest = json.loads(
                (Path(directory) / "stage2" / "runs" / "scoped-run" / "manifest.json").read_text())
            self.assertEqual(manifest["code"]["scope"], ["__init__.py", "runner.py"])
            self.assertEqual(set(manifest["code"]["files"]), {"__init__.py", "runner.py"})

    def test_preflight_pins_capture_and_rejects_immutable_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "capture.mov"
            video.write_bytes(b"phone-video")
            with mock.patch("hq500k_pipeline.shutil.which", return_value="/qualified/tool"):
                result = baseline.preflight(video, root / "new-job", "new-run", False)
            self.assertEqual(result["input_sha256"], baseline.hash_file(video))
            with self.assertRaises(baseline.BaselineError):
                baseline.preflight(video, root / "new-job",
                                   baseline.IMMUTABLE_REFERENCE_RUN, False)

    def test_prepare_job_requires_identical_spec_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "capture.mov"
            video.write_bytes(b"phone-video")
            job = root / "job"
            checked = {
                "input": str(video.resolve()),
                "input_sha256": baseline.hash_file(video),
                "job_dir": str(job.resolve()),
                "run_id": "fresh-run",
                "tools": {"ffmpeg": "/x", "ffprobe": "/x", "colmap": "/x"},
            }
            spec = baseline.build_spec(checked)
            baseline.prepare_job(video, job, spec, resume=False)
            baseline.prepare_job(video, job, spec, resume=True)
            changed = json.loads(json.dumps(spec))
            changed["params"]["stage2_target_triangles"] = 499_999
            with self.assertRaises(baseline.BaselineError):
                baseline.prepare_job(video, job, changed, resume=True)


if __name__ == "__main__":
    unittest.main()
