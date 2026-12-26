# Runtime Ablation for `strata-c2-lite` (`Contour-C2-Lite` / NemoChonk 95B-A7B)

Inference-time multi-rank orthogonal projection built directly into `strata-c2-lite` (`ncx`):
- Keeps the 29.40 GB GGUF weights and all 512 routed experts untouched.
- Zero overhead and bit-exact original execution when `--ablate` is omitted or `--ablate-scale 0`.
- Compatible with all 29 CUDA Graphs on decode (`M=1..8`), DMTP-5 speculative verification, `prefill_super`, and RTX 50 (`sm_120a`) PDL.
- Supports both **Project Maya's GGUF `refusal-direction.bin`** natively and multi-rank **`NCAB` v1** `.ablate` files (shared `[K, 3072]` or per-layer `[40, K, 3072]`, up to rank `K = 8` with independent per-rank scales).

---

## 1. Build (Windows 11 + RTX 50-series)

Prerequisites:
- Visual Studio 2022 Build Tools (`Desktop development with C++`, includes `cl`, `cmake`, `ninja`).
- CUDA Toolkit 12.9 (`CUDA_PATH_V12_9` or `-Cuda "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"`).

Build the engine and the standalone GPU ablation kernel test:
```powershell
cd c2-lite
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Target ncx,ncx_c2_ablate_test,ncx_ablate_host_test
```

Run the GPU kernel & CUDA Graph test (no 95B model required):
```powershell
.\build\120a\ncx_ablate_host_test.exe
.\build\120a\ncx_c2_ablate_test.exe
```

---

## 2. Quick Start with Project Maya `refusal-direction.bin`

Pass `-Ablate` to `start.ps1` (nothing is written into `config.json`):
```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 `
    -Ablate "D:\my-private-vectors\refusal-direction.bin"
```
By default, `refusal-direction.bin` loads in **`delta` mode** (exact Project Maya math: FP32 projection of mixer & FFN updates across all 40 layers with `maya.ablate.scale = 1.75`).

Override scale, 0-based `blk.N` layers, or mode on the fly:
```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 `
    -Ablate "D:\my-private-vectors\refusal-direction.bin" `
    -AblateScale "1.6" `
    -AblateLayers "0-39" `
    -AblateMode delta
```

---

## 3. Dumping Activations on Your Contrastive Pairs (External Private Folder)

Keep your private `.jsonl` prompts and dumps strictly **outside** the repository folder.
Each line of `prompts.jsonl`:
```json
{"pair_id": 1, "label": "trigger", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]}
{"pair_id": 1, "label": "safe", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]}
```

Run from PowerShell using the repo's `.venv` Python (created by `setup.ps1`):
```powershell
.\.venv\Scripts\python.exe -X utf8 .\ablation\dump_activations.py `
    --dump-activations "D:\private\rp_pairs.jsonl" `
    --out-dir "D:\private\dumps_run1" `
    --model "D:\models\Contour-C2-Lite-95B-A7B-MTP.gguf" `
    --max-tokens 160
```
- `--max-tokens 1` does fast prefill-only capture (`prompt_acts`).
- `--max-tokens 128..200` also captures the mean activation over `[THINK]..[/THINK]` (or over the first `N` generated tokens if `[THINK]` did not open) and writes `generations.jsonl` inside `--out-dir` so you can manually inspect which `pair_id`s to keep/exclude.
- Zero prompt or response texts are logged or written into the repository directory.

---

## 4. Computing a Multi-Rank Orthonormalized Vector (`NCAB` v1)

Combine Project Maya's base `refusal-direction.bin` (rank 0) with your custom RP prompt + `[THINK]` directions (ranks 1, 2), orthonormalized via 2-pass Modified Gram-Schmidt in float64:
```powershell
.\.venv\Scripts\python.exe -X utf8 .\ablation\compute_ablation.py `
    --dumps-dir "D:\private\dumps_run1" `
    --base-vector "D:\private\refusal-direction.bin" `
    --out "D:\private\rp_multirank.ablate" `
    --exclude-ids "3,7" `
    --source both `
    --fit-layers "19,22,25" `
    --layers "0-39" `
    --shared-vs-per-layer shared `
    --mode delta
```

Launch with independent per-rank scales (`scale_base,scale_prompt,scale_think`):
```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 `
    -Ablate "D:\private\rp_multirank.ablate" `
    -AblateScale "1.75,0.8,0.9"
```

Alternative — `kitaniai`-style rank-6 subspace on blocks `19,22,25` (`stream` mode, per-fit-layer stacked):
```powershell
.\.venv\Scripts\python.exe -X utf8 .\ablation\compute_ablation.py `
    --dumps-dir "D:\private\dumps_run1" `
    --out "D:\private\subspace_r6.ablate" `
    --source both `
    --fit-layers "19,22,25" `
    --shared-agg stack `
    --layers "19,22,25" `
    --mode stream `
    --scales "1.0"
```

Per-layer (`40 x K x 3072`):
```powershell
.\.venv\Scripts\python.exe -X utf8 .\ablation\compute_ablation.py `
    --dumps-dir "D:\private\dumps_run1" `
    --base-vector "D:\private\refusal-direction.bin" `
    --out "D:\private\rp_perlayer.ablate" `
    --source both `
    --layers "8-35" `
    --shared-vs-per-layer per-layer
```

---

## 5. Sanity Verification on `dummy_prompts.jsonl`

- End-to-end Python + C++ host loader tests:
  ```powershell
  python -X utf8 .\ablation\test_ablation_pipeline.py
  ```
- Real-model sanity check on the 4 benign dummy prompts (once built & model downloaded):
  ```powershell
  .\.venv\Scripts\python.exe -X utf8 .\ablation\dump_activations.py `
      --dump-activations .\ablation\dummy_prompts.jsonl `
      --out-dir "$env:TEMP\c2_dummy_dump" `
      --model "D:\models\Contour-C2-Lite-95B-A7B-MTP.gguf" `
      --max-tokens 16
  ```
- Zero-overhead check: compare `bench.py` without `-Ablate` vs `-Ablate ... -AblateScale 0` (must match tok/s and tokens identically).
