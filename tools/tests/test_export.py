"""Run: python -m unittest discover -s tools/tests -p test_export.py.

Set COHERE_EXPORT_TEST_ROOT and COHERE_EXPORT_TEST_CACHE to additionally check
real full/nano exports against their pinned publisher snapshots (CPU only).
"""
from __future__ import annotations

import importlib.util
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

EXPORT = Path(__file__).resolve().parents[1] / "export.py"
spec = importlib.util.spec_from_file_location("cohere_export", EXPORT)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class ExportContracts(unittest.TestCase):
    def test_projection_preserves_channel_first_linear_at_both_widths(self) -> None:
        torch.manual_seed(42)
        for width in (768, 1280):
            with self.subTest(width=width):
                weights = torch.randn(width, 4096)
                activations = torch.randn(3, 256, 16)
                expected = F.linear(activations.flatten(1), weights)
                actual = F.linear(activations.transpose(1, 2).flatten(1),
                                  export.permute_subsampler_projection(weights))
                torch.testing.assert_close(actual, expected, atol=0.0003, rtol=0.0001)

    def test_projection_rejects_wrong_input_width(self) -> None:
        with self.assertRaises(ValueError):
            export.permute_subsampler_projection(torch.empty(1280, 2048))

    def test_snapshot_identity_rejects_moving_revision(self) -> None:
        with self.assertRaises(ValueError):
            export.resolve_snapshot(export.MODEL_ID, "main", None)

    def test_directory_name_alone_does_not_prove_snapshot_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            for model_id, revision in export.REVISIONS.items():
                snapshot = Path(temp) / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
                snapshot.mkdir(parents=True)
                (snapshot / "config.json").write_text('{}')
                with self.assertRaises(ValueError):
                    export.resolve_snapshot(str(snapshot), revision, None)

    def test_staging_write_failure_leaves_no_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "bundle"
            with self.assertRaises(OSError):
                with export.staged_output(destination) as staging:
                    (staging / "weights.bin").write_bytes(b"partial")
                    raise OSError("disk write failed")
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_publish_failure_removes_owned_files_and_publishes_index_last(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "bundle"
            rename = Path.rename

            def fail_index(path: Path, target: Path) -> Path:
                if path.name == "index.json":
                    self.assertTrue((destination / "weights.bin").exists())
                    self.assertTrue((destination / "manifest.json").exists())
                    raise OSError("index publish failed")
                return rename(path, target)

            with self.assertRaises(OSError), patch.object(Path, "rename", fail_index):
                with export.staged_output(destination) as staging:
                    for name in ("index.json", "weights.bin", "manifest.json"):
                        (staging / name).write_bytes(b"complete")
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_publication_preserves_concurrently_created_destination(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "bundle"
            with self.assertRaises(FileExistsError):
                with export.staged_output(destination) as staging:
                    (staging / "index.json").write_text("new")
                    destination.mkdir()
                    (destination / "index.json").write_text("unowned")
            self.assertEqual((destination / "index.json").read_text(), "unowned")
            self.assertEqual(list(Path(temp).iterdir()), [destination])

    def test_staging_success_preserves_file_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "bundle"
            with export.staged_output(destination) as staging:
                (staging / "weights.bin").write_bytes(b"weights")
                (staging / "index.json").write_bytes(b"index")
            self.assertEqual((destination / "weights.bin").read_bytes(), b"weights")
            self.assertEqual((destination / "index.json").read_bytes(), b"index")

    def test_cli_does_not_overwrite_existing_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sentinel = Path(temp) / "weights.bin"
            sentinel.write_bytes(b"existing export")
            result = subprocess.run([sys.executable, str(EXPORT), "--out", temp],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output already exists", result.stderr)
            self.assertEqual(sentinel.read_bytes(), b"existing export")

    @unittest.skipUnless(os.environ.get("COHERE_EXPORT_TEST_ROOT") and os.environ.get("COHERE_EXPORT_TEST_CACHE"),
                         "set export and snapshot roots for real-checkpoint integration")
    def test_real_exports_preserve_publisher_transforms_and_provenance(self) -> None:
        from transformers import AutoModelForSpeechSeq2Seq

        torch.manual_seed(42)
        torch.set_num_threads(4)
        root = Path(os.environ["COHERE_EXPORT_TEST_ROOT"])
        cache = Path(os.environ["COHERE_EXPORT_TEST_CACHE"])
        for model_id, revision in export.REVISIONS.items():
            name = "nano" if model_id.endswith("-nano") else "full"
            with self.subTest(model=name):
                folder = root / name
                snapshot = cache / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
                self.assertEqual(export.resolve_snapshot(str(snapshot), None, None),
                                 (snapshot.resolve(), model_id, revision))
                with tempfile.TemporaryDirectory() as temp:
                    copied = Path(temp) / "copied-checkpoint"
                    copied.mkdir()
                    for filename in export.SHARED_SOURCE_SHA256 | export.MODEL_SOURCE_SHA256[model_id]:
                        target = copied / filename
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.symlink_to(snapshot / filename)
                    self.assertEqual(export.resolve_snapshot(str(copied), None, None),
                                     (copied.resolve(), model_id, revision))
                    # Genuine config/revision with altered weights must still be rejected.
                    (copied / "model.safetensors").unlink()
                    (copied / "model.safetensors").write_bytes(b"not the pinned weights")
                    with self.assertRaisesRegex(ValueError, "model.safetensors does not match"):
                        export.resolve_snapshot(str(copied), revision, None)
                    with self.assertRaises(ValueError):
                        export.resolve_snapshot(str(copied), "main", None)
                with tempfile.TemporaryDirectory() as temp:
                    default = Path(temp) / ".cache/cohere-metal" / name
                    default.mkdir(parents=True)
                    stderr = io.StringIO()
                    with patch.object(Path, "home", return_value=Path(temp)), \
                         patch.object(sys, "argv", [str(EXPORT), "--model-dir", str(snapshot)]), \
                         redirect_stderr(stderr), self.assertRaises(SystemExit):
                        export.main()
                    self.assertIn(f"output already exists; choose a new directory: {default}", stderr.getvalue())
                meta = json.loads((folder / "index.json").read_text())
                manifest = json.loads((folder / "manifest.json").read_text())
                self.assertEqual((meta["config"]["model"], meta["config"]["revision"]), (model_id, revision))
                self.assertEqual((manifest["model"], manifest["revision"]), (model_id, revision))
                for filename, digest in manifest["source_sha256"].items():
                    self.assertEqual(export.sha256(snapshot / filename), digest)
                for filename, digest in manifest["bundle_sha256"].items():
                    self.assertEqual(export.sha256(folder / filename), digest)
                raw = np.memmap(folder / "weights.bin", dtype=np.uint8, mode="r")

                def tensor(key: str) -> torch.Tensor:
                    entry = meta["tensors"][key]
                    dtype = np.float16 if entry["dtype"] == "f16" else np.float32
                    arr = np.frombuffer(raw, dtype=dtype, count=int(np.prod(entry["shape"])),
                                        offset=entry["offset"]).reshape(entry["shape"])
                    return torch.from_numpy(arr.astype(np.float32))

                last_end = 0
                for entry in meta["tensors"].values():
                    offset = entry["offset"]
                    self.assertEqual(offset % export.ALIGN, 0)
                    self.assertGreaterEqual(offset, last_end)
                    last_end = offset + int(np.prod(entry["shape"])) * (2 if entry["dtype"] == "f16" else 4)
                    self.assertLessEqual(last_end, len(raw))
                self.assertEqual(len(raw) % export.ALIGN, 0)
                cross_entries = [meta["tensors"][f"dec.{i}.cross.kv.w"]
                                 for i in range(meta["config"]["decoder"]["layers"])]
                for current, following in zip(cross_entries, cross_entries[1:]):
                    self.assertEqual(current["dtype"], "f16")
                    self.assertEqual(following["offset"], current["offset"] + int(np.prod(current["shape"])) * 2)
                model, info = AutoModelForSpeechSeq2Seq.from_pretrained(
                    snapshot, dtype=torch.float32, local_files_only=True, output_loading_info=True)
                model.eval()
                self.assertFalse(any(info.values()))
                sd = model.state_dict()
                width = model.config.encoder_config.hidden_size
                activations = torch.randn(3, 256, 16)
                expected = F.linear(activations.flatten(1), sd["model.encoder.subsampler.linear.weight"].half().float())
                actual = F.linear(activations.transpose(1, 2).flatten(1), tensor("sub.out.w"))
                torch.testing.assert_close(actual, expected, atol=0.0002, rtol=0.0001)
                torch.testing.assert_close(tensor("dec.embed"), sd["proj_out.weight"].half().float(), rtol=0, atol=0)
                self.assertTrue(torch.equal(sd["proj_out.weight"], sd["model.decoder.embed_tokens.weight"]))
                for i, layer in enumerate(model.model.encoder.layers):
                    x = torch.randn(1, width, 13)
                    expected = layer.conv.norm(layer.conv.depthwise_conv(x))
                    actual = F.conv1d(x, tensor(f"enc.{i}.conv.dw.w")[:, None], tensor(f"enc.{i}.conv.dw.b"),
                                      padding=4, groups=width)
                    torch.testing.assert_close(actual, expected, atol=0.0001, rtol=0.0001)
                x = torch.randn(3, width)
                bridge = sd["model.multi_modal_projector.linear.weight"]
                errors = []
                for i in range(model.config.decoder_config.num_hidden_layers):
                    prefix = f"model.decoder.layers.{i}.encoder_attn."
                    expected = torch.cat([F.linear(F.linear(x, bridge), sd[prefix + role + "_proj.weight"])
                                          for role in ("k", "v")], dim=-1)
                    actual = F.linear(x, tensor(f"dec.{i}.cross.kv.w"))
                    relative_rms = ((actual - expected).square().mean() / expected.square().mean()).sqrt().item()
                    errors.append(relative_rms)
                    self.assertLess(relative_rms, 0.001)
                print(f"{name}: all {len(model.model.encoder.layers)} BN folds verified; "
                      f"cross-KV max relative RMS={max(errors):.8f}; tied head, permutation, hashes and ranges verified")
                del model, sd, raw


if __name__ == "__main__":
    unittest.main()
