"""Unit tests for smol_gujju_tts.py (female) and smol_gujju_tts_male.py (male)."""

import ast
import importlib
import pathlib
import subprocess
import sys
import tempfile
import unittest
import wave

import smol_gujju_tts as tts

ROOT = pathlib.Path(__file__).resolve().parent


class SmolGujjuTests(unittest.TestCase):
    def test_phrases_and_g2p(self):
        self.assertEqual(tts.read("કેમ"), "kem")
        self.assertEqual(tts.read("છો"), "Co")
        self.assertEqual(tts.read("ગુજરાત"), "gujrAt")
        self.assertEqual(tts.read("નમસ્તે"), "n@m@ste")
        self.assertEqual(tts.read("૩"), "tr@N")
        self.assertEqual(tts.read("Mota"), "moTA")
        self.assertEqual(tts.read("Bhai"), "BAi")
        self.assertEqual(tts.read("ungh"), "unG")

    def test_weights_and_standalone_all_voices(self):
        voices = [("smol_gujju_tts", "gujju_voice.wav")]
        if (ROOT / "smol_gujju_tts_male.py").exists():
            voices.append(("smol_gujju_tts_male", "gujju_male_voice.wav"))

        for mod_name, expected_wav in voices:
            with self.subTest(voice=mod_name):
                mod = importlib.import_module(mod_name)
                for mat, rows, cols, limit in [
                    (mod.A, 215, 44, 15),
                    (mod.U, 40, 44, 15),
                    (mod.O, 41, 40, 15),
                    (mod.H, 144, 18, 31),
                ]:
                    self.assertEqual(len(mat), rows)
                    for row in mat:
                        self.assertEqual(len(row), cols)
                        self.assertLessEqual(max(map(abs, row)), limit)

                pcm_q = mod.speak("કેમ છો?")
                pcm_s = mod.speak("કેમ છો.")
                self.assertIsInstance(pcm_q, bytes)
                self.assertGreater(len(pcm_q), 8000)
                self.assertTrue(any(pcm_q))
                self.assertNotEqual(pcm_q, pcm_s)

                source = pathlib.Path(mod.__file__).read_bytes()
                for node in ast.walk(ast.parse(source)):
                    self.assertNotIsInstance(node, (ast.Import, ast.ImportFrom))

                with tempfile.TemporaryDirectory() as d:
                    tmp = pathlib.Path(d)
                    script = f"{mod_name}.py"
                    (tmp / script).write_bytes(source)
                    cmd = [sys.executable, "-I", "-S", script]
                    res = subprocess.run(
                        cmd,
                        cwd=tmp,
                        input="કેમ છો મોટા ભાઈ!".encode("utf-8"),
                        capture_output=True,
                        check=True,
                    )
                    wav_name = res.stdout.decode().strip()
                    self.assertEqual(wav_name, expected_wav)
                    with wave.open(str(tmp / wav_name)) as wf:
                        self.assertEqual(wf.getparams()[:3], (1, 2, 16000))
                        self.assertGreater(wf.getnframes(), 8000)


if __name__ == "__main__":
    unittest.main()
