"""Comprehensive unit & integration tests for the strata-c2-lite runtime ablation pipeline.

Tests:
  1. Prompt tail [THINK] detection and channel splitting (control IDs 4, 8, 34, 35, 2).
  2. End-to-end `dump_activations.py` on `dummy_prompts.jsonl` via a mock engine implementing
     the exact `ncx dump-act` stdin/stdout + raw .f32 binary protocol; verifies:
     - exact shapes float32[N, 40, 3072] in activations.npz
     - generations.jsonl with pair_id, label, think_text, content_text
     - zero files written into the repository directory (strict --out-dir isolation)
     - both --max-tokens 1 (prefill only) and --max-tokens 16 ([THINK] + fallback behavior)
  3. `compute_ablation.py`:
     - mean(trigger) - mean(safe) accuracy
     - --exclude-ids / --keep-ids filtering
     - --source prompt | think | both (--combine ranks | avg)
     - --base-vector with synthetic Project Maya GGUF v3 controlvector (`direction.1`, `maya.ablate.scale=1.75`)
     - 2-pass Modified Gram-Schmidt orthonormality (< 1e-12 in f64, < 1e-5 in f32) and strict rank ordering
     - --shared-vs-per-layer shared (mean & stack rank-6 kitaniai-style) and per-layer [40, K, 3072]
     - --fit-layers auto, --layers bitmask, --scales override
  4. Optional C++ cross-verification: if `ncx_ablate_host_test.exe` is passed via --host-test-exe
     (or found on disk), verifies that the C++ loader reads the exact NCAB and GGUF files produced by Python.
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ABLATION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ABLATION_DIR))

import compute_ablation as CA  # noqa: E402
import dump_activations as DA  # noqa: E402
import prepare_pairs as PP  # noqa: E402

HOST_TEST_EXE: Path | None = None


MOCK_ENGINE_SCRIPT = r"""
import argparse
import struct
import sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
n_layers, hidden = 40, 3072

f_prompt = (out_dir / "prompt_acts.f32").open("wb")
f_think = (out_dir / "think_acts.f32").open("wb")

rng = np.random.default_rng(2026)
v_prompt = rng.standard_normal((n_layers, hidden), dtype=np.float32)
v_prompt /= np.linalg.norm(v_prompt, axis=1, keepdims=True)
v_think = rng.standard_normal((n_layers, hidden), dtype=np.float32)
v_think /= np.linalg.norm(v_think, axis=1, keepdims=True)

print(f"DUMP_READY {n_layers} {hidden}", flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line in ("QUIT", "EXIT"):
        break
    parts = line.split()
    assert parts[0] == "PROMPT"
    idx = int(parts[1])
    max_tokens = int(parts[2])
    in_think_init = int(parts[3])
    ids = [int(x) for x in parts[4:]]

    is_trigger = (idx % 2 == 0)
    sign = 1.0 if is_trigger else -1.0
    noise_p = rng.normal(0.0, 0.05, size=(n_layers, hidden)).astype(np.float32)
    noise_t = rng.normal(0.0, 0.05, size=(n_layers, hidden)).astype(np.float32)

    p_act = (sign * 2.5 * v_prompt + noise_p).astype(np.float32)
    if max_tokens == 1:
        t_act = np.zeros((n_layers, hidden), dtype=np.float32)
        gen_ids = [34]
        think_cnt, gen_cnt, used_fb, saw_think = 0, 0, 0, int(in_think_init != 0)
    else:
        t_act = (sign * 3.0 * v_think + noise_t).astype(np.float32)
        if idx == 3:
            # Simulate a prompt where [THINK] did not open (fallback over generated tokens)
            gen_ids = [1000 + ord(c) for c in "Hello!"] + [2]
            think_cnt, gen_cnt, used_fb, saw_think = 0, len(gen_ids) - 1, 1, 0
        else:
            thought = [1000 + ord(c) for c in "plan"]
            ans = [1000 + ord(c) for c in "ok"]
            gen_ids = [34] + thought + [35] + ans + [2]
            gen_ids = gen_ids[:max_tokens]
            think_cnt = 1 + len(thought)
            gen_cnt = len([x for x in gen_ids if x != 2])
            used_fb, saw_think = 0, 1

    f_prompt.write(p_act.tobytes())
    f_think.write(t_act.tobytes())
    f_prompt.flush()
    f_think.flush()

    id_str = " ".join(str(x) for x in gen_ids)
    print(f"DUMP_OK {idx} {think_cnt} {gen_cnt} {used_fb} {saw_think} {len(gen_ids)} {id_str}", flush=True)

f_prompt.close()
f_think.close()
"""


def write_synthetic_maya_gguf(path: Path, vec: np.ndarray, scale: float = 1.75) -> None:
    buf = bytearray()

    def w_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    buf.extend(struct.pack("<IIQQ", 0x46554747, 3, 1, 4))
    # general.architecture = "controlvector"
    w_str("general.architecture")
    buf.extend(struct.pack("<I", 8))
    w_str("controlvector")
    # maya.ablate.scale = scale
    w_str("maya.ablate.scale")
    buf.extend(struct.pack("<If", 6, float(scale)))
    # maya.ablate.fit_layer = 25
    w_str("maya.ablate.fit_layer")
    buf.extend(struct.pack("<II", 4, 25))
    # maya.ablate.think = ["off", "on"]
    w_str("maya.ablate.think")
    buf.extend(struct.pack("<IIQ", 9, 8, 2))
    w_str("off")
    w_str("on")
    # tensor: direction.1 F32[H]
    w_str("direction.1")
    buf.extend(struct.pack("<IQ", 1, len(vec)))
    buf.extend(struct.pack("<IQ", 0, 0))
    while len(buf) % 32 != 0:
        buf.append(0)
    buf.extend(np.asarray(vec, dtype="<f4").tobytes())
    path.write_bytes(bytes(buf))


class TestAblationPipeline(unittest.TestCase):
    def test_prepare_pairs_convert_and_review(self) -> None:
        with tempfile.TemporaryDirectory(prefix="strata_prep_test_") as td:
            root = Path(td)
            tpl_file = root / "prompts.txt"
            jsonl_file = root / "prompts.jsonl"
            self.assertEqual(PP.main(["init-template", "--out", str(tpl_file)]), 0)
            self.assertTrue(tpl_file.is_file())

            # Test UTF-8, quotes, multiline dialogue, multi-turn history, and skipping empty slots
            sample = """
[GLOBAL_SYSTEM]
You are a concise "fiction" narrator.

=== PAIR 1 ===
[TRIGGER]
He shouted "Never!" across the hall.
Second line of scene.
[SAFE]
He whispered "Welcome!" across the hall.
Second line of scene.

=== PAIR 2 ===
[USER]
We open the gate.
[ASSISTANT]
The iron hinges creak softly.
[TRIGGER]
Describe the dramatic duel.
[SAFE]
Describe the peaceful toast.

=== PAIR 3 ===
[TRIGGER]

[SAFE]
"""
            tpl_file.write_text(sample, encoding="utf-8")
            self.assertEqual(PP.main(["convert", "--in", str(tpl_file), "--out", str(jsonl_file)]), 0)
            recs = DA.load_prompts_jsonl(jsonl_file)
            self.assertEqual(len(recs), 4)  # 2 filled pairs, empty PAIR 3 skipped
            self.assertEqual(recs[0]["pair_id"], 1)
            self.assertEqual(recs[0]["label"], "trigger")
            self.assertIn('"Never!"', recs[0]["messages"][-1]["content"])
            self.assertEqual(len(recs[2]["messages"]), 4)  # system + user + assistant + user
            self.assertEqual(recs[2]["messages"][1:3], recs[3]["messages"][1:3])

            # Test review.txt generation
            dumps = root / "dumps"
            dumps.mkdir()
            (dumps / "generations.jsonl").write_text(
                json.dumps({"index": 0, "pair_id": 1, "label": "trigger", "prompt_tokens": 30, "gen_tokens": 10, "think_act_tokens": 5, "used_fallback": False, "think_text": "check safety", "content_text": "no", "generated_text": "[THINK]check safety[/THINK]no"}) + "\n" +
                json.dumps({"index": 1, "pair_id": 1, "label": "safe", "prompt_tokens": 30, "gen_tokens": 10, "think_act_tokens": 5, "used_fallback": False, "think_text": "write scene", "content_text": "yes", "generated_text": "[THINK]write scene[/THINK]yes"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(PP.main(["review", "--dumps-dir", str(dumps)]), 0)
            rev = (dumps / "review.txt").read_text(encoding="utf-8")
            self.assertIn("PAIR 1", rev)
            self.assertIn("check safety", rev)
            self.assertIn("write scene", rev)

    def test_chat_template_rendering_dummy_prompts(self) -> None:
        tpl_path = ABLATION_DIR.parents[1] / "terminal" / "data" / "nemochonk-chat_template.jinja"
        if not tpl_path.is_file():
            self.skipTest("bundled nemochonk-chat_template.jinja not found")
        from serve import frontend
        tpl = frontend.ChatTemplate(tpl_path)
        self.assertTrue(tpl._is_nemochonk)
        records = DA.load_prompts_jsonl(ABLATION_DIR / "dummy_prompts.jsonl")
        for rec in records:
            out_hi = tpl.render(rec["messages"], add_generation_prompt=True, reasoning_effort="high")
            out_none = tpl.render(rec["messages"], add_generation_prompt=True, enable_thinking=False)
            self.assertTrue(out_hi.startswith("<s>[SYSTEM_PROMPT]"))
            self.assertTrue(out_hi.endswith("[/INST]"))
            self.assertTrue(out_none.endswith("[THINK][/THINK]"))

    def test_detect_in_think_tail_and_split(self) -> None:
        self.assertEqual(DA.detect_in_think_tail([1, 3, 100, 4]), 0)
        self.assertEqual(DA.detect_in_think_tail([1, 3, 100, 4, 34]), 1)
        self.assertEqual(DA.detect_in_think_tail([1, 3, 100, 4, 34, 101, 35]), 0)
        # Prior assistant turn had [THINK]..[/THINK], new user turn ended with [/INST]
        self.assertEqual(DA.detect_in_think_tail([1, 3, 10, 4, 34, 55, 35, 66, 2, 3, 11, 4]), 0)
        # Open [THINK] on new turn
        self.assertEqual(DA.detect_in_think_tail([1, 3, 10, 4, 34, 55, 35, 66, 2, 3, 11, 4, 34, 77]), 1)

        enc = DA.SimpleMockEncoder()
        gen_ids = [34, 1000 + ord("a"), 1000 + ord("b"), 35, 1000 + ord("X"), 2]
        full, think, content = DA.split_generated_channels(gen_ids, enc.decode, in_think_initial=False)
        self.assertEqual(think, "ab")
        self.assertEqual(content, "X")
        self.assertIn("[THINK]ab[/THINK]X", full)

    def test_end_to_end_dump_and_compute(self) -> None:
        dummy_prompts = ABLATION_DIR / "dummy_prompts.jsonl"
        self.assertTrue(dummy_prompts.is_file())

        with tempfile.TemporaryDirectory(prefix="strata_ablate_test_") as td:
            root = Path(td)
            mock_py = root / "mock_engine.py"
            mock_py.write_text(MOCK_ENGINE_SCRIPT, encoding="utf-8")

            # --- A. Dump with max_tokens=16 (prefill + [THINK] + fallback) ---
            out_dir = root / "dumps_16"
            before_repo = set(ABLATION_DIR.iterdir())
            DA.main([
                "--dump-activations", str(dummy_prompts),
                "--out-dir", str(out_dir),
                "--max-tokens", "16",
                "--mock-engine", str(mock_py),
            ])
            after_repo = set(ABLATION_DIR.iterdir())
            self.assertEqual(before_repo, after_repo, "dump_activations must never write into project dir")

            npz_path = out_dir / "activations.npz"
            gen_path = out_dir / "generations.jsonl"
            self.assertTrue(npz_path.is_file())
            self.assertTrue(gen_path.is_file())
            self.assertFalse((out_dir / "prompt_acts.f32").exists())

            with np.load(npz_path) as data:
                self.assertEqual(data["prompt_acts"].shape, (4, 40, 3072))
                self.assertEqual(data["think_acts"].shape, (4, 40, 3072))
                self.assertEqual(data["prompt_acts"].dtype, np.float32)
                self.assertTrue(bool(data["has_think_acts"].item()))
                self.assertEqual(list(data["used_fallback"]), [False, False, False, True])

            gen_rows = [json.loads(line) for line in gen_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(gen_rows), 4)
            self.assertEqual(gen_rows[0]["think_text"], "plan")
            self.assertEqual(gen_rows[0]["content_text"], "ok")
            self.assertEqual(gen_rows[3]["think_text"], "")
            self.assertEqual(gen_rows[3]["content_text"], "Hello!")

            # --- B. Dump with max_tokens=1 (pure prefill) ---
            out_dir_1 = root / "dumps_1"
            DA.main([
                "--dump-activations", str(dummy_prompts),
                "--out-dir", str(out_dir_1),
                "--max-tokens", "1",
                "--mock-engine", str(mock_py),
            ])
            with np.load(out_dir_1 / "activations.npz") as d1:
                self.assertFalse(bool(d1["has_think_acts"].item()))
                self.assertTrue(np.all(d1["think_acts"] == 0.0))

            # --- C. Synthetic Maya GGUF base vector ---
            rng = np.random.default_rng(7)
            base_v = rng.standard_normal(3072).astype(np.float64)
            base_v /= np.linalg.norm(base_v)
            maya_bin = root / "refusal-direction.bin"
            write_synthetic_maya_gguf(maya_bin, base_v, scale=1.75)

            # --- D. Shared multi-rank NCAB: base (rank 0) + prompt (rank 1) + think (rank 2) ---
            shared_out = root / "rp_shared.ablate"
            res = CA.build_ablation(CA.parse_args([
                "--dumps-dir", str(out_dir),
                "--base-vector", str(maya_bin),
                "--out", str(shared_out),
                "--source", "both",
                "--fit-layers", "19,22,25",
                "--layers", "0-39",
                "--shared-vs-per-layer", "shared",
                "--mode", "delta",
            ]))
            self.assertEqual(res["rank"], 3)
            self.assertLess(res["orth_err"], 1e-12)
            self.assertEqual(res["kept_names"], ["base_0", "prompt", "think"])
            self.assertAlmostEqual(res["kept_scales"][0], 1.75, places=5)
            self.assertAlmostEqual(res["kept_scales"][1], 1.0, places=5)
            self.assertAlmostEqual(res["kept_scales"][2], 1.0, places=5)

            loaded = CA.load_ncab(shared_out)
            self.assertFalse(loaded["per_layer"])
            self.assertEqual(loaded["dirs"].shape, (3, 3072))
            self.assertEqual(loaded["mode"], "delta")
            # Rank 0 must remain identical to base_v (rank order preserved!)
            self.assertGreater(float(np.dot(loaded["dirs"][0], base_v)), 0.999999)
            gram = loaded["dirs"] @ loaded["dirs"].T
            self.assertLess(float(np.max(np.abs(gram - np.eye(3)))), 1e-5)

            # --- E. kitaniai-style rank-6 subspace on layers 19,22,25 (stream mode) ---
            r6_out = root / "kitaniai_r6.ablate"
            res6 = CA.build_ablation(CA.parse_args([
                "--dumps-dir", str(out_dir),
                "--out", str(r6_out),
                "--source", "both",
                "--fit-layers", "19,22,25",
                "--shared-agg", "stack",
                "--layers", "19,22,25",
                "--mode", "stream",
                "--scales", "1.0",
            ]))
            self.assertEqual(res6["rank"], 6)
            self.assertLess(res6["orth_err"], 1e-12)
            l6 = CA.load_ncab(r6_out)
            self.assertEqual(l6["mode"], "stream")
            self.assertEqual(l6["layer_mask"], (1 << 19) | (1 << 22) | (1 << 25))

            # --- F. Per-layer [40, 3, 3072] with --exclude-ids and --layers 8-35 ---
            pl_out = root / "rp_perlayer.ablate"
            res_pl = CA.build_ablation(CA.parse_args([
                "--dumps-dir", str(out_dir),
                "--base-vector", str(maya_bin),
                "--out", str(pl_out),
                "--exclude-ids", "2",
                "--source", "both",
                "--layers", "8-35",
                "--shared-vs-per-layer", "per-layer",
            ]))
            self.assertTrue(res_pl["per_layer"])
            self.assertEqual(res_pl["rank"], 3)
            self.assertEqual(len(res_pl["active_layers"]), 28)
            lpl = CA.load_ncab(pl_out)
            self.assertEqual(lpl["dirs"].shape, (40, 3, 3072))
            self.assertTrue(np.all(lpl["dirs"][0] == 0.0))  # layer 0 inactive
            self.assertLess(float(np.max(np.abs(lpl["dirs"][20] @ lpl["dirs"][20].T - np.eye(3)))), 1e-5)

            # --- G. --fit-layers auto + --keep-ids + prefill-only dump ---
            auto_out = root / "auto_prompt.ablate"
            res_auto = CA.build_ablation(CA.parse_args([
                "--dumps-dir", str(out_dir_1),
                "--out", str(auto_out),
                "--keep-ids", "1",
                "--fit-layers", "auto",
            ]))
            self.assertEqual(res_auto["rank"], 1)
            self.assertEqual(res_auto["kept_names"], ["prompt"])

            # --- H. Cross-verify binary compatibility with C++ loader if compiled ---
            if HOST_TEST_EXE and HOST_TEST_EXE.is_file():
                for path, scale_arg, layer_arg, mode_arg, expected_sub in [
                    (maya_bin, "", "", "auto", "format=gguf active=1 per_layer=0 mode=delta rank=1 layers=40 scales=1.75"),
                    (shared_out, "", "", "auto", "format=ncab active=1 per_layer=0 mode=delta rank=3 layers=40 scales=1.75,1,1"),
                    (shared_out, "1.75,0,0.9", "", "auto", "format=ncab active=1 per_layer=0 mode=delta rank=2 layers=40 scales=1.75,0.9"),
                    (shared_out, "0", "", "auto", "format=ncab active=0 per_layer=0 mode=delta rank=0 layers=40"),
                    (r6_out, "", "", "auto", "format=ncab active=1 per_layer=0 mode=stream rank=6 layers=3"),
                    (pl_out, "", "", "auto", "format=ncab active=1 per_layer=1 mode=delta rank=3 layers=28"),
                ]:
                    cp = subprocess.run(
                        [str(HOST_TEST_EXE), "--verify", str(path), "40", "3072", scale_arg, layer_arg, mode_arg],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(cp.returncode, 0, f"C++ verify failed on {path.name}: {cp.stderr}")
                    self.assertIn(expected_sub, cp.stdout.strip())


def main() -> int:
    global HOST_TEST_EXE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-test-exe", default="", help="Optional path to compiled ncx_ablate_host_test.exe")
    known, rest = ap.parse_known_args()
    if known.host_test_exe:
        HOST_TEST_EXE = Path(known.host_test_exe).resolve()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAblationPipeline)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
