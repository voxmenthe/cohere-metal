"""CPU oracle input and window contracts; run unittest discover -s tools/tests."""
import importlib.util
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("reference", Path(__file__).resolve().parents[1] / "reference.py")
reference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reference)


class ReferenceContractTests(unittest.TestCase):
    def test_flat_and_nested_prompts_both_modes(self):
        flat = {"clean": [1, 2], "verbatim": [1, 3]}
        for mode in flat:
            for prompts in (flat, {"en": flat}):
                self.assertEqual(reference.prompt_ids({"prompts": prompts}, mode), flat[mode])
        with self.assertRaises(ValueError):
            reference.prompt_ids({"prompts": flat}, "clean", "fr")

    def test_publisher_rejects_unpinned_or_mismatched_snapshot_before_loading(self):
        with self.assertRaises(ValueError):
            reference.Publisher({"revision": "main"})
        with self.assertRaises(ValueError):
            reference.Publisher({"revision": "a" * 40}, Path("b" * 40))

    def test_wav_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "audio.wav")
            for channels, width, rate, frames, valid in [
                (1, 2, 16000, 48272, True), (2, 2, 16000, 400, False),
                (1, 1, 16000, 400, False), (1, 2, 8000, 400, False),
                (1, 2, 16000, 0, False), (1, 2, 16000, 319, False),
            ]:
                with wave.open(path, "wb") as w:
                    w.setparams((channels, width, rate, frames, "NONE", "not compressed"))
                    w.writeframes(b"\0" * frames * channels * width)
                if valid:
                    self.assertEqual(len(reference.read_wav(path)), frames)
                else:
                    with self.assertRaises(ValueError):
                        reference.read_wav(path)
            with wave.open(path, "wb") as w:
                w.setparams((1, 2, 16000, 400, "NONE", "not compressed"))
                w.writeframes(b"\0" * 800)
            Path(path).write_bytes(Path(path).read_bytes()[:-2])
            with self.assertRaises(ValueError):
                reference.read_wav(path)

    def test_windows_cover_samples_once_and_choose_quiet_boundary(self):
        config = {"mel": {"max_clip_s": 35, "overlap_s": 5, "min_energy_window": 1600}}
        for count in (48272, 176000, 560000, 560001, 704000, 1200000):
            audio = np.ones(count, dtype=np.float32)
            if count > 560000:
                audio[496000:497600] = 0
            spans = reference.split_ranges(audio, config)
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], count)
            self.assertTrue(all(0 < end - start <= 560000 for start, end in spans))
            self.assertTrue(all(left[1] == right[0] for left, right in zip(spans, spans[1:])))
            if count > 560000:
                self.assertEqual(spans[0][1], 496000)


if __name__ == "__main__":
    unittest.main()
