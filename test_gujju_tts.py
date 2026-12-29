"""Unit tests for smol_gujju_tts.py (mirroring small-tts test_tts.py)."""

import ast
import pathlib
import subprocess
import sys
import tempfile
import unittest
import wave

import smol_gujju_tts as tts


class SmolGujjuTests(unittest.TestCase):
    def test_phrases_and_g2p(self):
        self.assertEqual(tts.read("કેમ"), "kem")
        self.assertEqual(tts.read("છો"), "Co")
        self.assertEqual(tts.read("ગુજરાત"), "gujrAt")
        self.assertEqual(tts.read("નમસ્તે"), "n@m@ste")
        self.assertEqual(tts.read("૩"), "tr@N")

    def test_weights(self):
        for mat, rows, cols, limit in [
            (tts.A, 215, 44, 15),
            (tts.U, 40, 44, 15),
            (tts.O, 41, 40, 15),
            (tts.H, 144, 18, 31),
        ]:
            self.assertEqual(len(mat), rows)
            for row in mat:
                self.assertEqual(len(row), cols)
                self.assertLessEqual(max(map(abs, row)), limit)

    def test_audio_generation(self):
        pcm_q = tts.speak("કેમ છો?")
        pcm_s = tts.speak("કેમ છો.")
        self.assertIsInstance(pcm_q, bytes)
        self.assertGreater(len(pcm_q), 8000)
        self.assertTrue(any(pcm_q))
        self.assertNotEqual(pcm_q, pcm_s)

    def test_standalone_zero_imports(self):
        source = pathlib.Path(tts.__file__).read_bytes()
        for node in ast.walk(ast.parse(source)):
            self.assertNotIsInstance(node, (ast.Import, ast.ImportFrom))

        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / "smol_gujju_tts.py").write_bytes(source)
            cmd = [sys.executable, "-I", "-S", "smol_gujju_tts.py"]
            res = subprocess.run(
                cmd,
                cwd=root,
                input="નમસ્તે ગુજરાત!".encode("utf-8"),
                capture_output=True,
                check=True,
            )
            wav_name = res.stdout.decode().strip()
            self.assertEqual(wav_name, "gujju_voice.wav")
            with wave.open(str(root / wav_name)) as wf:
                self.assertEqual(wf.getparams()[:3], (1, 2, 16000))
                self.assertGreater(wf.getnframes(), 8000)


if __name__ == "__main__":
    unittest.main()
