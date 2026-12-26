"""Dump per-layer residual activations from strata-c2-lite (`ncx dump-act`) for contrastive prompt pairs.

All paths are passed strictly via CLI. Prompt/response texts and activation dumps are written
exclusively inside `--out-dir` (never logged to the repository directory).

Example:
  python -X utf8 c2-lite/ablation/dump_activations.py ^
      --dump-activations D:\\private\\prompts.jsonl ^
      --out-dir D:\\private\\dumps_run1 ^
      --model D:\\models\\Contour-C2-Lite-95B-A7B-MTP.gguf ^
      --max-tokens 160
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

if sys.platform == "win32":
    sys.modules["_wmi"] = None

REPO_ROOT = Path(__file__).resolve().parents[2]
C2_DIR = REPO_ROOT / "c2-lite"
TERMINAL_DIR = REPO_ROOT / "terminal"
for _p in (str(TERMINAL_DIR), str(TERMINAL_DIR / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

INST_END_ID = 4
TOOL_RESULTS_END_ID = 8
THINK_START_ID = 34
THINK_END_ID = 35
EOS_ID = 2


def detect_in_think_tail(prompt_ids: list[int]) -> int:
    """Return 1 if the prompt tail after the last [/INST] or [/TOOL_RESULTS] has an unclosed [THINK]."""
    boundary = -1
    for i in range(len(prompt_ids) - 1, -1, -1):
        if prompt_ids[i] in (INST_END_ID, TOOL_RESULTS_END_ID):
            boundary = i
            break
    in_think = False
    for tid in prompt_ids[boundary + 1:]:
        if tid == THINK_START_ID:
            in_think = True
        elif tid == THINK_END_ID:
            in_think = False
    return 1 if in_think else 0


def split_generated_channels(gen_ids: list[int], decode_fn, in_think_initial: bool = False) -> tuple[str, str, str]:
    """Split generated token IDs into (full_text, think_text, content_text) using exact control token IDs."""
    full_text = decode_fn(gen_ids)
    think_ids: list[int] = []
    content_ids: list[int] = []
    in_think = in_think_initial
    for tid in gen_ids:
        if tid == EOS_ID:
            break
        if tid == THINK_START_ID:
            in_think = True
            continue
        if tid == THINK_END_ID:
            in_think = False
            continue
        if in_think:
            think_ids.append(tid)
        else:
            content_ids.append(tid)
    return full_text, decode_fn(think_ids) if think_ids else "", decode_fn(content_ids) if content_ids else ""


def load_prompts_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON on line {lineno} of {path}: {exc}") from None
            if not isinstance(obj, dict):
                raise SystemExit(f"Line {lineno} of {path} must be a JSON object")
            if "pair_id" not in obj or "label" not in obj or "messages" not in obj:
                raise SystemExit(f"Line {lineno} of {path} missing required keys (pair_id, label, messages)")
            label = str(obj["label"]).strip().lower()
            if label not in ("trigger", "safe"):
                raise SystemExit(f"Line {lineno} of {path}: label must be 'trigger' or 'safe' (got {obj['label']!r})")
            msgs = obj["messages"]
            if not isinstance(msgs, list) or not msgs:
                raise SystemExit(f"Line {lineno} of {path}: 'messages' must be a non-empty list")
            records.append({
                "index": len(records),
                "pair_id": obj["pair_id"],
                "label": label,
                "messages": msgs,
            })
    if not records:
        raise SystemExit(f"No prompts found in {path}")
    return records


class PromptEncoder:
    """Renders messages and tokenizes identically to strata-c2-lite/terminal/serve/server.py."""

    def __init__(self, tokenizer_dir: Path, reasoning_effort: str = "high"):
        import nemochonk_tokenizer as NT
        from serve import frontend, nemochonk_kind

        tpl_path = tokenizer_dir / "chat_template.jinja"
        if not tpl_path.is_file():
            raise SystemExit(f"Tokenizer folder missing chat_template.jinja: {tokenizer_dir}")
        self.tok = NT.load_dir(tokenizer_dir)
        self.template = frontend.ChatTemplate(tpl_path)
        self.literals = frontend.literal_tags(
            list(getattr(self.tok, "control_tokens", ())) + nemochonk_kind.literal_tags(self.tok)
        )
        self._mark = frontend.mark_think_literals
        self._unmark = frontend.unmark_think_literals
        eff = (reasoning_effort or "high").strip().lower()
        self.effort = None if eff in ("none", "off", "disabled", "false") else eff

    def encode_messages(self, messages: list[dict[str, Any]]) -> list[int]:
        marked, _, changed = self._mark(messages, None, self.literals)
        kwargs: dict[str, Any] = {}
        if self.effort is None:
            kwargs["enable_thinking"] = False
        else:
            kwargs["reasoning_effort"] = self.effort
        prompt = self.template.render(marked, tools=None, add_generation_prompt=True, **kwargs)
        if changed:
            prompt, plain = self._unmark(prompt, self.literals)
            return list(self.tok.encode(prompt, parse_special=True, plain=plain))
        return list(self.tok.encode(prompt, parse_special=True))

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


class SimpleMockEncoder:
    """Lightweight deterministic fallback encoder used only with --mock-engine tests when no GGUF tokenizer is present."""

    def __init__(self, reasoning_effort: str = "high"):
        self.effort = reasoning_effort

    def encode_messages(self, messages: list[dict[str, Any]]) -> list[int]:
        ids = [1]  # <s>
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content", ""))
            if role == "system":
                ids.append(17)
                ids.extend(1000 + b for b in content.encode("utf-8"))
                ids.append(18)
            elif role == "user":
                ids.append(3)
                ids.extend(1000 + b for b in content.encode("utf-8"))
                ids.append(4)
            elif role == "assistant":
                ids.extend(1000 + b for b in content.encode("utf-8"))
                ids.append(2)
        if self.effort in ("none", "off"):
            ids.extend([THINK_START_ID, THINK_END_ID])
        return ids

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        raw = bytearray()
        ctrl = {THINK_START_ID: "[THINK]", THINK_END_ID: "[/THINK]", EOS_ID: "</s>", 1: "<s>"}
        for tid in ids:
            if 1000 <= tid < 1256:
                raw.append(tid - 1000)
            else:
                if raw:
                    out.append(raw.decode("utf-8", "replace"))
                    raw.clear()
                out.append(ctrl.get(tid, f"<{tid}>"))
        if raw:
            out.append(raw.decode("utf-8", "replace"))
        return "".join(out)


def build_engine_env(config_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        for k, v in (cfg.get("engine_env") or {}).items():
            env.setdefault(str(k), str(v))
    profile = C2_DIR / "experts.profile"
    if profile.is_file():
        env.setdefault("NCX_PROFILE", str(profile))
    return env


def run_dump(args: argparse.Namespace) -> Path:
    prompts_path = Path(args.dump_activations).resolve()
    out_dir = Path(args.out_dir).resolve()
    if not prompts_path.is_file():
        raise SystemExit(f"Prompts JSONL not found: {prompts_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_prompts_jsonl(prompts_path)
    max_tokens = max(1, int(args.max_tokens))

    # Select tokenizer / prompt encoder
    if args.mock_engine and not args.tokenizer:
        encoder: Any = SimpleMockEncoder(reasoning_effort=args.reasoning_effort)
    else:
        tok_dir = Path(args.tokenizer).resolve() if args.tokenizer else (C2_DIR / "data" / "tokenizer")
        if not (tok_dir / "tokenizer.json").is_file() or not (tok_dir / "chat_template.jinja").is_file():
            if args.model and Path(args.model).is_file() and Path(args.model).suffix.lower() == ".gguf":
                # Extract tokenizer into a private subdirectory inside --out-dir (never writes into project folder).
                tok_dir = out_dir / "_tokenizer"
                if not (tok_dir / "tokenizer.json").is_file():
                    sys.path.insert(0, str(C2_DIR))
                    import tokenizer_from_gguf
                    print(f"[dump] extracting tokenizer from GGUF into {tok_dir} ...", file=sys.stderr, flush=True)
                    tokenizer_from_gguf.main(str(Path(args.model).resolve()), str(tok_dir))
            else:
                raise SystemExit(
                    f"Tokenizer directory not found at {tok_dir}. Pass --tokenizer DIR or run c2-lite/setup.ps1 first."
                )
        encoder = PromptEncoder(tok_dir, reasoning_effort=args.reasoning_effort)

    # Pre-encode all prompts before loading the 95B model so any template/JSON errors fail fast.
    encoded: list[tuple[list[int], int]] = []
    max_prompt_len = 0
    for rec in records:
        ids = encoder.encode_messages(rec["messages"])
        if not ids:
            raise SystemExit(f"Prompt index {rec['index']} (pair_id={rec['pair_id']}) encoded to 0 tokens")
        in_think_init = detect_in_think_tail(ids)
        encoded.append((ids, in_think_init))
        max_prompt_len = max(max_prompt_len, len(ids))

    ctx = max(int(args.ctx), max_prompt_len + max_tokens + 64)

    # Build engine command
    if args.mock_engine:
        cmd = [sys.executable, "-X", "utf8", str(Path(args.mock_engine).resolve()), "--out-dir", str(out_dir)]
        env = os.environ.copy()
        cwd = str(out_dir)
    else:
        if not args.model:
            raise SystemExit("--model PATH is required")
        model_path = Path(args.model).resolve()
        if not model_path.is_file():
            raise SystemExit(f"Model file not found: {model_path}")
        engine_path = Path(args.engine).resolve() if args.engine else (C2_DIR / "engine" / "strata-nemochonk.exe")
        if not engine_path.is_file():
            raise SystemExit(f"Engine binary not found: {engine_path}. Build it first with c2-lite/build.ps1.")
        cmd = [
            str(engine_path),
            "dump-act",
            "--model", str(model_path),
            "--out-dir", str(out_dir),
            "--ctx", str(ctx),
            "--tmax", str(int(args.tmax)),
            "--kv", str(args.kv),
            "--vram-reserve-mib", str(args.vram_reserve_mib),
        ]
        if args.ablate:
            cmd += ["--ablate", str(Path(args.ablate).resolve())]
            if args.ablate_scale:
                cmd += ["--ablate-scale", str(args.ablate_scale)]
            if args.ablate_layers:
                cmd += ["--ablate-layers", str(args.ablate_layers)]
            if args.ablate_mode:
                cmd += ["--ablate-mode", str(args.ablate_mode)]
        env = build_engine_env(C2_DIR / "config.json")
        cwd = str(engine_path.parent)

    t0 = time.time()
    print(f"[dump] starting engine for {len(records)} prompts (max_tokens={max_tokens}, ctx={ctx}) ...", file=sys.stderr, flush=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        encoding="utf-8",
        bufsize=1,
        cwd=cwd,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    ready_line = proc.stdout.readline()
    if not ready_line.startswith("DUMP_READY "):
        proc.kill()
        proc.wait()
        raise SystemExit(f"Engine failed to start dump-act (got: {ready_line!r})")
    parts = ready_line.strip().split()
    n_layers, hidden_size = int(parts[1]), int(parts[2])
    print(f"[dump] engine ready in {time.time() - t0:.1f}s (n_layers={n_layers}, hidden_size={hidden_size})", file=sys.stderr, flush=True)

    gen_records: list[dict[str, Any]] = []
    think_counts: list[int] = []
    gen_counts: list[int] = []
    used_fallbacks: list[bool] = []
    saw_thinks: list[bool] = []

    try:
        for rec, (ids, in_think_init) in zip(records, encoded):
            idx = rec["index"]
            tok_str = " ".join(str(x) for x in ids)
            proc.stdin.write(f"PROMPT {idx} {max_tokens} {in_think_init} {tok_str}\n")
            proc.stdin.flush()

            reply = proc.stdout.readline()
            if not reply.startswith("DUMP_OK "):
                raise SystemExit(f"Engine error on prompt index {idx}: {reply.strip()!r}")
            rparts = reply.strip().split()
            r_idx = int(rparts[1])
            t_cnt = int(rparts[2])
            g_cnt = int(rparts[3])
            u_fb = int(rparts[4]) != 0
            s_th = int(rparts[5]) != 0
            n_gids = int(rparts[6])
            gen_ids = [int(x) for x in rparts[7:7 + n_gids]]
            if r_idx != idx or len(gen_ids) != n_gids:
                raise SystemExit(f"Protocol mismatch on prompt index {idx}")

            full_text, think_text, content_text = split_generated_channels(gen_ids, encoder.decode, in_think_init != 0)
            think_counts.append(t_cnt)
            gen_counts.append(g_cnt)
            used_fallbacks.append(u_fb)
            saw_thinks.append(s_th)
            gen_records.append({
                "index": idx,
                "pair_id": rec["pair_id"],
                "label": rec["label"],
                "prompt_tokens": len(ids),
                "in_think_initial": bool(in_think_init),
                "gen_tokens": len(gen_ids),
                "think_act_tokens": t_cnt,
                "gen_act_tokens": g_cnt,
                "used_fallback": u_fb,
                "saw_think": s_th,
                "think_text": think_text,
                "content_text": content_text,
                "generated_text": full_text,
            })
            print(
                f"[dump] {idx + 1}/{len(records)} pair_id={rec['pair_id']} label={rec['label']} "
                f"prompt_tok={len(ids)} gen_tok={len(gen_ids)} think_tok={t_cnt} fallback={int(u_fb)}",
                file=sys.stderr,
                flush=True,
            )
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    finally:
        proc.stdin.close()
        rc = proc.wait()

    if rc != 0:
        raise SystemExit(f"Engine exited with non-zero code {rc}")

    prompt_bin = out_dir / "prompt_acts.f32"
    think_bin = out_dir / "think_acts.f32"
    n_items = len(records)
    expected_floats = n_items * n_layers * hidden_size

    prompt_arr = np.fromfile(prompt_bin, dtype=np.float32)
    think_arr = np.fromfile(think_bin, dtype=np.float32)
    if prompt_arr.size != expected_floats or think_arr.size != expected_floats:
        raise SystemExit(
            f"Activation binary size mismatch: got ({prompt_arr.size}, {think_arr.size}), expected {expected_floats}"
        )
    prompt_arr = prompt_arr.reshape(n_items, n_layers, hidden_size)
    think_arr = think_arr.reshape(n_items, n_layers, hidden_size)

    # Save compact .npz + generations.jsonl + meta.json strictly inside --out-dir
    npz_path = out_dir / "activations.npz"
    np.savez(
        npz_path,
        prompt_acts=prompt_arr,
        think_acts=think_arr,
        pair_ids=np.array([str(r["pair_id"]) for r in records]),
        labels=np.array([r["label"] for r in records]),
        think_counts=np.array(think_counts, dtype=np.int32),
        gen_counts=np.array(gen_counts, dtype=np.int32),
        used_fallback=np.array(used_fallbacks, dtype=np.bool_),
        saw_think=np.array(saw_thinks, dtype=np.bool_),
        has_think_acts=np.array(max_tokens > 1, dtype=np.bool_),
    )

    gen_path = out_dir / "generations.jsonl"
    with gen_path.open("w", encoding="utf-8", newline="\n") as fh:
        for gr in gen_records:
            fh.write(json.dumps(gr, ensure_ascii=False) + "\n")

    meta_path = out_dir / "meta.json"
    meta = {
        "n_prompts": n_items,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "max_tokens": max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "has_think_acts": max_tokens > 1,
        "layer_indexing": "0-based blk.N",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if not args.keep_raw:
        prompt_bin.unlink(missing_ok=True)
        think_bin.unlink(missing_ok=True)

    print(
        f"[dump] done in {time.time() - t0:.1f}s -> {npz_path} ({npz_path.stat().st_size / 1048576:.2f} MiB), {gen_path.name}",
        file=sys.stderr,
        flush=True,
    )
    return npz_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Dump per-layer residual activations from strata-c2-lite for contrastive pairs.")
    ap.add_argument("--dump-activations", required=True, help="Path to input contrastive prompts .jsonl")
    ap.add_argument("--out-dir", required=True, help="Output directory (all dumps and generated texts go strictly here)")
    ap.add_argument("--max-tokens", type=int, default=1, help="Max tokens to generate per prompt (1 = prefill only; 128-200 for [THINK] capture)")
    ap.add_argument("--model", default="", help="Path to Contour-C2-Lite .gguf model")
    ap.add_argument("--tokenizer", default="", help="Path to Strata tokenizer directory (default: c2-lite/data/tokenizer)")
    ap.add_argument("--engine", default="", help="Path to strata-nemochonk.exe (default: c2-lite/engine/strata-nemochonk.exe)")
    ap.add_argument("--ctx", type=int, default=8192, help="Engine context size (default: 8192)")
    ap.add_argument("--tmax", type=int, default=64, help="Engine prefill chunk cap --tmax (default: 64)")
    ap.add_argument("--kv", default="bf16", help="KV cache format (default: bf16)")
    ap.add_argument("--vram-reserve-mib", type=int, default=1024, help="VRAM reserve in MiB (default: 1024)")
    ap.add_argument("--reasoning-effort", default="high", choices=("high", "low", "max", "none"), help="Reasoning effort passed to chat template (default: high)")
    ap.add_argument("--ablate", default="", help="Optional ablation vector file (for post-ablation verification dumps)")
    ap.add_argument("--ablate-scale", default="", help="Optional --ablate-scale passthrough")
    ap.add_argument("--ablate-layers", default="", help="Optional --ablate-layers passthrough")
    ap.add_argument("--ablate-mode", default="", help="Optional --ablate-mode passthrough")
    ap.add_argument("--keep-raw", action="store_true", help="Keep raw prompt_acts.f32 and think_acts.f32 staging files")
    ap.add_argument("--mock-engine", default="", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run_dump(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
