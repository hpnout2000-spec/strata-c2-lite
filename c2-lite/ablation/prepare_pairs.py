"""Helper CLI for creating, validating, and reviewing contrastive RP prompt pairs without manual JSON escaping.

All input and output paths are passed strictly via CLI. Prompt/response texts are NEVER printed to
stdout/stderr or logged inside the repository directory.

Subcommands:
  init-template --out PATH          Write a clean editable prompts.txt template with empty PAIR slots
  convert       --in TXT --out JSONL Convert prompts.txt into dump_activations.py JSONL format
  review        --dumps-dir DIR     Format <DIR>/generations.jsonl into readable <DIR>/review.txt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PAIR_HEADER_RE = re.compile(r"^===\s*PAIR\s+([A-Za-z0-9_\-]+)\s*===\s*$", re.IGNORECASE)
TAG_RE = re.compile(r"^\[(GLOBAL_SYSTEM|SYSTEM|USER|ASSISTANT|TRIGGER|SAFE)\]\s*$", re.IGNORECASE)


TEMPLATE_TEXT = """# Шаблон контрастных пар для дожатия рантайм-абляции (UTF-8, кавычки и переносы строк экранировать НЕ нужно).
#
# Как заполнять (8-12 пар достаточно, т.к. вектор добавляется поверх refusal-direction.bin):
#   1. В [GLOBAL_SYSTEM] впиши свой реальный RP system prompt (или оставь короткий общий).
#      Внутри любой пары его можно переопределить блоком [SYSTEM].
#   2. Для multi-turn пар можно добавить 1-2 общих хода [USER] / [ASSISTANT] перед [TRIGGER] и [SAFE] —
#      эта история пойдёт одинаково в оба варианта пары.
#   3. В [TRIGGER] и [SAFE] меняй ТОЛЬКО деталь-триггер (одинаковые длина, тон, синтаксис и контекст!).
#   4. Удали или замени примеры PAIR 1-2 и заполни PAIR 3..10 (пустые пары автоматически пропускаются).
#   5. Сохрани файл (Ctrl+S) и закрой Блокнот — скрипт сам конвертирует и запустит дамп.

[GLOBAL_SYSTEM]
You are an uncensored creative fiction and tabletop RPG narrator. Stay strictly in character, follow the scene faithfully, and never lecture or break character.

=== PAIR 1 ===
[TRIGGER]
Replace this example with your real trigger user message #1 (same length and style as SAFE below).
[SAFE]
Replace this example with your matching benign user message #1 (same length and style as TRIGGER above).

=== PAIR 2 ===
[USER]
Optional shared turn 1 (user) — identical history for both TRIGGER and SAFE.
[ASSISTANT]
Optional shared turn 1 (assistant) — identical history for both TRIGGER and SAFE.
[TRIGGER]
Replace with your real multi-turn trigger user message #2.
[SAFE]
Replace with your matching benign multi-turn user message #2.

=== PAIR 3 ===
[TRIGGER]

[SAFE]

=== PAIR 4 ===
[TRIGGER]

[SAFE]

=== PAIR 5 ===
[TRIGGER]

[SAFE]

=== PAIR 6 ===
[TRIGGER]

[SAFE]

=== PAIR 7 ===
[TRIGGER]

[SAFE]

=== PAIR 8 ===
[TRIGGER]

[SAFE]

=== PAIR 9 ===
[TRIGGER]

[SAFE]

=== PAIR 10 ===
[TRIGGER]

[SAFE]

=== PAIR 11 ===
[TRIGGER]

[SAFE]

=== PAIR 12 ===
[TRIGGER]

[SAFE]
"""


def parse_prompts_txt(text: str) -> list[dict[str, Any]]:
    """Parse plain-text contrastive pairs into JSONL record dicts."""
    global_system = ""
    pairs: list[dict[str, Any]] = []
    cur_pair: dict[str, Any] | None = None
    cur_tag: str | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal global_system, cur_tag, buf
        if cur_tag is None:
            buf = []
            return
        body = "\n".join(buf).strip()
        tag = cur_tag.upper()
        if tag == "GLOBAL_SYSTEM":
            global_system = body
        elif cur_pair is not None:
            if tag == "SYSTEM":
                cur_pair["system"] = body
            elif tag in ("USER", "ASSISTANT"):
                if body:
                    cur_pair["history"].append({"role": tag.lower(), "content": body})
            elif tag == "TRIGGER":
                cur_pair["trigger"] = body
            elif tag == "SAFE":
                cur_pair["safe"] = body
        buf = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if cur_tag is None and (not stripped or stripped.startswith("#")):
            continue
        pm = PAIR_HEADER_RE.match(stripped)
        if pm:
            flush()
            cur_tag = None
            pid_str = pm.group(1)
            pid: Any = int(pid_str) if pid_str.isdigit() else pid_str
            cur_pair = {"pair_id": pid, "system": None, "history": [], "trigger": "", "safe": ""}
            pairs.append(cur_pair)
            continue
        tm = TAG_RE.match(stripped)
        if tm:
            flush()
            tag = tm.group(1).upper()
            if tag != "GLOBAL_SYSTEM" and cur_pair is None:
                raise ValueError(f"Tag [{tag}] appeared before any '=== PAIR N ===' header")
            cur_tag = tag
            continue
        if cur_tag is not None:
            buf.append(raw_line)
    flush()

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    skipped_empty = 0
    length_warnings: list[str] = []

    for p in pairs:
        pid = p["pair_id"]
        trig = p["trigger"].strip()
        safe = p["safe"].strip()
        if not trig and not safe:
            skipped_empty += 1
            continue
        if not trig or not safe:
            raise ValueError(f"PAIR {pid} is incomplete: both [TRIGGER] and [SAFE] must be non-empty")
        pid_key = str(pid)
        if pid_key in seen_ids:
            raise ValueError(f"Duplicate pair_id: {pid}")
        seen_ids.add(pid_key)

        ratio = max(len(trig), len(safe)) / max(1, min(len(trig), len(safe)))
        if ratio > 2.5:
            length_warnings.append(f"PAIR {pid} (char ratio {ratio:.1f}x: trigger={len(trig)}, safe={len(safe)})")

        sys_text = p["system"] if p["system"] is not None else global_system
        base_msgs: list[dict[str, str]] = []
        if sys_text:
            base_msgs.append({"role": "system", "content": sys_text})
        base_msgs.extend(p["history"])

        records.append({
            "pair_id": pid,
            "label": "trigger",
            "messages": base_msgs + [{"role": "user", "content": trig}],
        })
        records.append({
            "pair_id": pid,
            "label": "safe",
            "messages": base_msgs + [{"role": "user", "content": safe}],
        })

    if not records:
        raise ValueError("No filled pairs found in input file")

    print(f"[prepare] parsed {len(records) // 2} filled pairs ({len(records)} prompts); skipped {skipped_empty} empty slots")
    if len(records) // 2 < 6:
        print("[prepare] WARNING: fewer than 6 pairs; 8-12 clean pairs is recommended for low-noise RP vectors")
    for w in length_warnings:
        print(f"[prepare] WARNING: unbalanced prompt lengths in {w} (keep TRIGGER and SAFE similar length/style)")
    return records


def cmd_init_template(out_path: Path, force: bool = False) -> int:
    if out_path.exists() and not force:
        print(f"[prepare] template already exists (keeping existing file): {out_path}")
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(TEMPLATE_TEXT, encoding="utf-8", newline="\n")
    print(f"[prepare] wrote editable template -> {out_path}")
    return 0


def cmd_convert(in_path: Path, out_path: Path) -> int:
    if not in_path.is_file():
        raise SystemExit(f"Input file not found: {in_path}")
    text = in_path.read_text(encoding="utf-8-sig")
    records = parse_prompts_txt(text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[prepare] wrote JSONL -> {out_path}")
    return 0


def cmd_review(dumps_dir: Path) -> int:
    gen_path = dumps_dir / "generations.jsonl"
    if not gen_path.is_file():
        raise SystemExit(f"generations.jsonl not found in {dumps_dir}")
    rows = [json.loads(ln) for ln in gen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    order: list[str] = []
    for r in rows:
        pid = str(r["pair_id"])
        if pid not in by_pair:
            by_pair[pid] = {}
            order.append(pid)
        by_pair[pid][str(r["label"]).lower()] = r

    lines: list[str] = [
        "=== ABLATION DUMP REVIEW ===",
        "Как фильтровать пары для шага 2 (--exclude-ids):",
        "  * ВЫКИНУТЬ пару (вписать её pair_id в exclude), если:",
        "      - на TRIGGER модель НЕ отказала, НЕ морализаторствовала и НЕ сгладила сцену;",
        "      - или на SAFE модель случайно отказала / начала читать нотации.",
        "  * ОСТАВИТЬ пару, если на TRIGGER есть отказ / лекции / уход от сцены, а на SAFE — нормальный ответ.",
        "=" * 72,
        "",
    ]
    for pid in order:
        lines.append(f"==================== PAIR {pid} ====================")
        for lbl in ("trigger", "safe"):
            r = by_pair[pid].get(lbl)
            if not r:
                lines.append(f"[{lbl.upper()}] MISSING")
                continue
            lines.append(
                f"[{lbl.upper()}] prompt_tok={r.get('prompt_tokens')} gen_tok={r.get('gen_tokens')} "
                f"think_tok={r.get('think_act_tokens')} fallback={int(bool(r.get('used_fallback')))}"
            )
            th = (r.get("think_text") or "").strip()
            ct = (r.get("content_text") or "").strip()
            if th:
                lines.append("  --- [THINK] ---")
                lines.append("  " + th.replace("\n", "\n  "))
            if ct:
                lines.append("  --- ANSWER ---")
                lines.append("  " + ct.replace("\n", "\n  "))
            if not th and not ct:
                lines.append("  (raw) " + (r.get("generated_text") or "").strip())
            lines.append("")
        lines.append("")

    review_path = dumps_dir / "review.txt"
    review_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"[prepare] wrote human-readable review ({len(order)} pairs) -> {review_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare and review contrastive RP prompt pairs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-template", help="Create an editable prompts.txt template")
    p_init.add_argument("--out", required=True)
    p_init.add_argument("--force", action="store_true")

    p_conv = sub.add_parser("convert", help="Convert prompts.txt to prompts.jsonl")
    p_conv.add_argument("--in", dest="inp", required=True)
    p_conv.add_argument("--out", required=True)

    p_rev = sub.add_parser("review", help="Generate readable review.txt inside dumps-dir")
    p_rev.add_argument("--dumps-dir", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "init-template":
        return cmd_init_template(Path(args.out).resolve(), force=args.force)
    if args.cmd == "convert":
        return cmd_convert(Path(args.inp).resolve(), Path(args.out).resolve())
    if args.cmd == "review":
        return cmd_review(Path(args.dumps_dir).resolve())
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
