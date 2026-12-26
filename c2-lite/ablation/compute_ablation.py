"""Compute multi-rank orthonormalized runtime ablation vectors (NCAB v1) from dumped activations.

All paths are passed strictly via CLI. Reads `<dumps-dir>/activations.npz` (produced by
`dump_activations.py`), optionally loads a base vector (Project Maya's GGUF `refusal-direction.bin`,
an existing `.ablate` NCAB file, or a `.npy` / raw `.f32` array), computes difference-of-means
`mean(trigger) - mean(safe)`, runs iterated Modified Gram-Schmidt in float64 preserving rank order,
and writes a compact `.ablate` binary readable directly by `strata-c2-lite`.

Example:
  python -X utf8 c2-lite/ablation/compute_ablation.py ^
      --dumps-dir D:\\private\\dumps_run1 ^
      --base-vector D:\\private\\refusal-direction.bin ^
      --out D:\\private\\rp_multi_rank.ablate ^
      --exclude-ids 3,7 ^
      --source both ^
      --fit-layers 19,22,25 ^
      --layers 0-39 ^
      --shared-vs-per-layer shared
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

if sys.platform == "win32":
    sys.modules["_wmi"] = None

NCAB_MAGIC = b"NCAB"
NCAB_VERSION = 1
NCAB_MAX_RANK = 8
NCAB_FLAG_PER_LAYER = 1 << 0
NCAB_FLAG_ORTHONORMAL = 1 << 1
NCAB_FLAG_MODE_STREAM = 1 << 2
NCAB_HEADER_FMT = "<4s7I8f"
assert struct.calcsize(NCAB_HEADER_FMT) == 64

GGUF_MAGIC = b"GGUF"


def parse_layer_spec(spec: str, n_layers: int) -> list[int]:
    """Parse 0-based blk.N layer spec ('all', '19,22,25', '8-35', '8-15,19,22')."""
    s = (spec or "").strip().lower()
    if not s or s in ("all", "*"):
        return list(range(n_layers))
    layers: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Empty item in layer spec {spec!r}")
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2:
                raise ValueError(f"Invalid range {part!r} in layer spec {spec!r}")
            lo, hi = int(pieces[0].strip()), int(pieces[1].strip())
            if lo < 0 or hi >= n_layers or lo > hi:
                raise ValueError(f"Layer range {part!r} out of [0, {n_layers - 1}]")
            layers.update(range(lo, hi + 1))
        else:
            idx = int(part)
            if idx < 0 or idx >= n_layers:
                raise ValueError(f"Layer index {idx} out of [0, {n_layers - 1}]")
            layers.add(idx)
    return sorted(layers)


def layers_to_mask(layers: list[int]) -> int:
    mask = 0
    for l in layers:
        mask |= (1 << l)
    return mask


def parse_id_set(raw: str) -> set[str]:
    if not raw or not raw.strip():
        return set()
    return {tok.strip() for tok in raw.split(",") if tok.strip()}


def parse_float_list(raw: str) -> list[float]:
    if not raw or not raw.strip():
        return []
    return [float(tok.strip()) for tok in raw.split(",") if tok.strip()]


def load_gguf_controlvector(path: Path, n_layers: int, hidden_size: int) -> dict[str, Any]:
    """Minimal pure-Python GGUF v3 reader for controlvector files (e.g., Maya refusal-direction.bin)."""
    data = path.read_bytes()
    sz = len(data)
    pos = 0

    def unpack(fmt: str):
        nonlocal pos
        n = struct.calcsize(fmt)
        if pos + n > sz:
            raise ValueError(f"{path.name}: truncated GGUF header")
        vals = struct.unpack_from(fmt, data, pos)
        pos += n
        return vals

    def rstr() -> str:
        nonlocal pos
        (n,) = unpack("<Q")
        if pos + n > sz:
            raise ValueError(f"{path.name}: truncated GGUF string")
        s = data[pos:pos + n].decode("utf-8", "replace")
        pos += n
        return s

    meta_fmts = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }

    def rval(vt: int):
        if vt == 8:
            return rstr()
        if vt == 9:
            et, cnt = unpack("<IQ")
            if et == 8:
                return [rstr() for _ in range(cnt)]
            if et not in meta_fmts:
                raise ValueError(f"{path.name}: unsupported GGUF array element type {et}")
            efmt = meta_fmts[et]
            esize = struct.calcsize(efmt)
            nonlocal pos
            if pos + cnt * esize > sz:
                raise ValueError(f"{path.name}: truncated GGUF array")
            vals = list(struct.unpack_from(f"<{cnt}{efmt[1:]}", data, pos))
            pos += cnt * esize
            return vals
        if vt not in meta_fmts:
            raise ValueError(f"{path.name}: unsupported GGUF metadata type {vt}")
        return unpack(meta_fmts[vt])[0]

    magic = data[:4]
    if magic != GGUF_MAGIC:
        raise ValueError(f"{path.name}: bad GGUF magic")
    pos = 4
    version, n_tensors, n_kv = unpack("<IQQ")
    if version != 3:
        raise ValueError(f"{path.name}: unsupported GGUF version {version} (expected 3)")

    md: dict[str, Any] = {}
    for _ in range(n_kv):
        k = rstr()
        (vt,) = unpack("<I")
        md[k] = rval(vt)

    arch = md.get("general.architecture")
    if arch != "controlvector":
        raise ValueError(f"{path.name}: expected general.architecture='controlvector', got {arch!r}")

    align = int(md.get("general.alignment", 32))
    scale = float(md.get("maya.ablate.scale", 1.0))

    tensors: list[tuple[int, int, str]] = []
    for _ in range(n_tensors):
        name = rstr()
        (nd,) = unpack("<I")
        dims = list(unpack(f"<{nd}Q"))
        gtype, rel_off = unpack("<IQ")
        if not name.startswith("direction."):
            continue
        suf = name[len("direction."):]
        if not suf.isdigit():
            continue
        if gtype != 0:
            raise ValueError(f"{path.name}: tensor {name} must be F32 (got type {gtype})")
        if not ((nd == 1 and dims[0] == hidden_size) or (nd == 2 and dims[0] == hidden_size and dims[1] == 1)):
            raise ValueError(f"{path.name}: tensor {name} shape {dims} does not match hidden_size={hidden_size}")
        tensors.append((int(suf), rel_off, name))

    if not tensors:
        raise ValueError(f"{path.name}: no direction.<N> F32 tensors found")

    data_start = ((pos + align - 1) // align) * align
    vec_bytes = hidden_size * 4

    if len(tensors) == 1:
        _, rel_off, _ = tensors[0]
        off = data_start + rel_off
        vec = np.frombuffer(data, dtype="<f4", count=hidden_size, offset=off).astype(np.float64).copy()
        return {
            "per_layer": False,
            "dirs": vec.reshape(1, hidden_size),  # [1, H]
            "scales": [scale],
            "mode": "delta",
            "format": "gguf",
        }

    has_zero = any(idx == 0 for idx, _, _ in tensors)
    arr = np.zeros((n_layers, 1, hidden_size), dtype=np.float64)
    for idx, rel_off, name in tensors:
        li = idx if has_zero else idx - 1
        if li < 0 or li >= n_layers:
            raise ValueError(f"{path.name}: tensor {name} maps to invalid layer {li}")
        off = data_start + rel_off
        arr[li, 0, :] = np.frombuffer(data, dtype="<f4", count=hidden_size, offset=off).astype(np.float64)
    return {
        "per_layer": True,
        "dirs": arr,  # [L, 1, H]
        "scales": [scale],
        "mode": "delta",
        "format": "gguf",
    }


def load_ncab(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < 64:
        raise ValueError(f"{path.name}: file smaller than 64-byte NCAB header")
    unpacked = struct.unpack_from(NCAB_HEADER_FMT, data, 0)
    magic = unpacked[0]
    if magic != NCAB_MAGIC:
        raise ValueError(f"{path.name}: bad NCAB magic")
    version, flags, n_layers, hidden_size, rank, mask_lo, mask_hi = unpacked[1:8]
    scales = list(unpacked[8:8 + rank])
    if version != NCAB_VERSION:
        raise ValueError(f"{path.name}: unsupported NCAB version {version}")
    per_layer = bool(flags & NCAB_FLAG_PER_LAYER)
    n_slices = n_layers if per_layer else 1
    expected = 64 + n_slices * rank * hidden_size * 4
    if len(data) != expected:
        raise ValueError(f"{path.name}: size {len(data)} != expected {expected}")
    arr = np.frombuffer(data, dtype="<f4", offset=64).astype(np.float64).copy()
    if per_layer:
        arr = arr.reshape(n_layers, rank, hidden_size)
    else:
        arr = arr.reshape(rank, hidden_size)
    mask = mask_lo | (mask_hi << 32)
    return {
        "per_layer": per_layer,
        "dirs": arr,
        "scales": scales,
        "mode": "stream" if (flags & NCAB_FLAG_MODE_STREAM) else "delta",
        "layer_mask": mask,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "format": "ncab",
    }


def write_ncab(
    path: Path,
    dirs: np.ndarray,
    n_layers: int,
    hidden_size: int,
    per_layer: bool,
    layer_mask: int,
    scales: list[float],
    mode: str = "delta",
    orthonormal: bool = True,
) -> None:
    arr = np.asarray(dirs, dtype="<f4")
    if per_layer:
        if arr.ndim != 3 or arr.shape[0] != n_layers or arr.shape[2] != hidden_size:
            raise ValueError(f"Expected per-layer dirs shape ({n_layers}, K, {hidden_size}), got {arr.shape}")
        rank = int(arr.shape[1])
    else:
        if arr.ndim != 2 or arr.shape[1] != hidden_size:
            raise ValueError(f"Expected shared dirs shape (K, {hidden_size}), got {arr.shape}")
        rank = int(arr.shape[0])
    if not (1 <= rank <= NCAB_MAX_RANK):
        raise ValueError(f"Rank {rank} out of [1, {NCAB_MAX_RANK}]")
    if len(scales) != rank:
        raise ValueError(f"Expected {rank} default scales, got {len(scales)}")

    flags = 0
    if per_layer:
        flags |= NCAB_FLAG_PER_LAYER
    if orthonormal:
        flags |= NCAB_FLAG_ORTHONORMAL
    if mode == "stream":
        flags |= NCAB_FLAG_MODE_STREAM

    sc8 = [0.0] * NCAB_MAX_RANK
    for i, s in enumerate(scales):
        sc8[i] = float(s)

    hdr = struct.pack(
        NCAB_HEADER_FMT,
        NCAB_MAGIC,
        NCAB_VERSION,
        flags,
        n_layers,
        hidden_size,
        rank,
        layer_mask & 0xFFFFFFFF,
        (layer_mask >> 32) & 0xFFFFFFFF,
        *sc8,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(hdr)
        fh.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def load_base_vector(path: Path, n_layers: int, hidden_size: int) -> dict[str, Any]:
    raw_head = path.read_bytes()[:4]
    if raw_head == GGUF_MAGIC:
        return load_gguf_controlvector(path, n_layers, hidden_size)
    if raw_head == NCAB_MAGIC:
        info = load_ncab(path)
        if info["hidden_size"] != hidden_size:
            raise ValueError(f"Base NCAB hidden_size={info['hidden_size']} != {hidden_size}")
        if info["per_layer"] and info["n_layers"] != n_layers:
            raise ValueError(f"Base per-layer NCAB n_layers={info['n_layers']} != {n_layers}")
        return info
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float64)
        if arr.ndim == 1 and arr.shape[0] == hidden_size:
            return {"per_layer": False, "dirs": arr.reshape(1, hidden_size), "scales": [1.0], "mode": "delta", "format": "npy"}
        if arr.ndim == 2 and arr.shape[1] == hidden_size:
            if arr.shape[0] == n_layers:
                return {"per_layer": True, "dirs": arr.reshape(n_layers, 1, hidden_size), "scales": [1.0], "mode": "delta", "format": "npy"}
            return {"per_layer": False, "dirs": arr, "scales": [1.0] * arr.shape[0], "mode": "delta", "format": "npy"}
        if arr.ndim == 3 and arr.shape[0] == n_layers and arr.shape[2] == hidden_size:
            return {"per_layer": True, "dirs": arr, "scales": [1.0] * arr.shape[1], "mode": "delta", "format": "npy"}
        raise ValueError(f"Unsupported .npy base vector shape {arr.shape}")
    # Raw float32 fallback
    raw = np.fromfile(path, dtype="<f4").astype(np.float64)
    if raw.size == hidden_size:
        return {"per_layer": False, "dirs": raw.reshape(1, hidden_size), "scales": [1.0], "mode": "delta", "format": "f32"}
    raise ValueError(f"Unrecognized base vector format/size in {path.name}")


def orthonormalize_mgs(
    vectors: list[tuple[str, np.ndarray, float]],
    min_orth_norm: float = 1e-4,
) -> tuple[np.ndarray, list[str], list[float], list[dict[str, float]]]:
    """2-pass Modified Gram-Schmidt in float64 strictly preserving input rank order.

    Each entry in `vectors` is `(name, vec_1d, default_scale)`.
    Returns `(Q [K, H] float64, kept_names, kept_scales, stats_list)`.
    """
    basis: list[np.ndarray] = []
    kept_names: list[str] = []
    kept_scales: list[float] = []
    stats: list[dict[str, float]] = []

    for name, raw_v, scale in vectors:
        v = np.asarray(raw_v, dtype=np.float64).copy()
        orig_norm = float(np.linalg.norm(v))
        if orig_norm <= 1e-12:
            stats.append({"name": name, "orig_norm": orig_norm, "cos_base": 0.0, "orth_norm": 0.0, "kept": 0.0})
            continue
        v_unit = v / orig_norm
        cos_base = float(np.dot(v_unit, basis[0])) if basis else 0.0

        # Two-pass (DGKS) Modified Gram-Schmidt for machine-precision orthogonality
        u = v_unit.copy()
        for _ in range(2):
            for q in basis:
                u -= float(np.dot(u, q)) * q
        orth_norm = float(np.linalg.norm(u))
        if orth_norm < min_orth_norm:
            stats.append({"name": name, "orig_norm": orig_norm, "cos_base": cos_base, "orth_norm": orth_norm, "kept": 0.0})
            continue
        if len(basis) >= NCAB_MAX_RANK:
            raise ValueError(f"Exceeded maximum rank {NCAB_MAX_RANK} while adding {name!r}")
        basis.append(u / orth_norm)
        kept_names.append(name)
        kept_scales.append(float(scale))
        stats.append({"name": name, "orig_norm": orig_norm, "cos_base": cos_base, "orth_norm": orth_norm, "kept": 1.0})

    if not basis:
        raise ValueError("No non-degenerate direction vectors remained after orthonormalization")
    return np.stack(basis, axis=0), kept_names, kept_scales, stats


def compute_layer_separation(trig: np.ndarray, safe: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-layer diff vectors [L, H], L2 norms [L], and Cohen's d separation [L] along diff."""
    mean_t = trig.astype(np.float64).mean(axis=0)  # [L, H]
    mean_s = safe.astype(np.float64).mean(axis=0)  # [L, H]
    diff = mean_t - mean_s
    norms = np.linalg.norm(diff, axis=1)
    n_layers = diff.shape[0]
    cohen_d = np.zeros(n_layers, dtype=np.float64)
    for l in range(n_layers):
        if norms[l] <= 1e-12:
            continue
        u = diff[l] / norms[l]
        pt = trig[:, l, :].astype(np.float64) @ u
        ps = safe[:, l, :].astype(np.float64) @ u
        vt = float(np.var(pt, ddof=1)) if pt.size > 1 else 0.0
        vs = float(np.var(ps, ddof=1)) if ps.size > 1 else 0.0
        pooled = np.sqrt(0.5 * (vt + vs))
        cohen_d[l] = (float(pt.mean()) - float(ps.mean())) / pooled if pooled > 1e-12 else 0.0
    return diff, norms, cohen_d


def build_ablation(args: argparse.Namespace) -> dict[str, Any]:
    dumps_dir = Path(args.dumps_dir).resolve()
    npz_path = dumps_dir / "activations.npz"
    if not npz_path.is_file():
        raise SystemExit(f"activations.npz not found in {dumps_dir}")

    with np.load(npz_path, allow_pickle=False) as data:
        prompt_acts = data["prompt_acts"].copy()  # [N, L, H]
        think_acts = data["think_acts"].copy()    # [N, L, H]
        pair_ids = [str(x) for x in data["pair_ids"].tolist()]
        labels = [str(x).strip().lower() for x in data["labels"].tolist()]
        think_counts = data["think_counts"].astype(np.int32)
        gen_counts = data["gen_counts"].astype(np.int32)
        has_think_acts = bool(data["has_think_acts"].item()) if "has_think_acts" in data else bool(np.any(gen_counts > 0))

    n_total, n_layers, hidden_size = prompt_acts.shape

    keep_ids = parse_id_set(args.keep_ids)
    exclude_ids = parse_id_set(args.exclude_ids)
    if keep_ids and exclude_ids:
        raise SystemExit("Pass either --keep-ids or --exclude-ids, not both")

    sel_idx: list[int] = []
    for i, pid in enumerate(pair_ids):
        if keep_ids and pid not in keep_ids:
            continue
        if exclude_ids and pid in exclude_ids:
            continue
        sel_idx.append(i)

    trig_idx = [i for i in sel_idx if labels[i] == "trigger"]
    safe_idx = [i for i in sel_idx if labels[i] == "safe"]
    if not trig_idx or not safe_idx:
        raise SystemExit(f"Need at least 1 trigger and 1 safe sample after filtering (got trigger={len(trig_idx)}, safe={len(safe_idx)})")

    source = args.source
    if source == "auto":
        source = "both" if has_think_acts else "prompt"
    if source in ("think", "both") and not has_think_acts:
        raise SystemExit("--source think/both requested, but dump was created with --max-tokens 1 (no think/gen activations)")

    if args.strict_think and source in ("think", "both"):
        trig_think_idx = [i for i in trig_idx if think_counts[i] > 0]
        safe_think_idx = [i for i in safe_idx if think_counts[i] > 0]
        if not trig_think_idx or not safe_think_idx:
            raise SystemExit("--strict-think left 0 trigger or safe samples with [THINK] tokens")
    else:
        trig_think_idx = [i for i in trig_idx if gen_counts[i] > 0]
        safe_think_idx = [i for i in safe_idx if gen_counts[i] > 0]
        if source in ("think", "both") and (not trig_think_idx or not safe_think_idx):
            raise SystemExit("No generated activations available for --source think/both")

    active_layers = parse_layer_spec(args.layers, n_layers)
    layer_mask = layers_to_mask(active_layers)
    per_layer = (args.shared_vs_per_layer == "per-layer")

    # Compute per-layer difference vectors & separation diagnostics
    sources_diffs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    if source in ("prompt", "both"):
        d_p, n_p, cd_p = compute_layer_separation(prompt_acts[trig_idx], prompt_acts[safe_idx])
        sources_diffs.append(("prompt", d_p, n_p, cd_p))
    if source in ("think", "both"):
        d_t, n_t, cd_t = compute_layer_separation(think_acts[trig_think_idx], think_acts[safe_think_idx])
        sources_diffs.append(("think", d_t, n_t, cd_t))

    # Optional base vector
    base_info = load_base_vector(Path(args.base_vector).resolve(), n_layers, hidden_size) if args.base_vector else None

    # Default scale overrides
    user_scales = parse_float_list(args.scales)

    orth_err = 0.0
    kept_names: list[str] = []
    kept_scales: list[float] = []
    diag_stats: list[dict[str, float]] = []

    if not per_layer:
        # Determine fit layers for shared extraction
        if args.fit_layers.strip().lower() == "auto":
            # Pick layer with highest Cohen's d (tie-break by norm) from the primary source within active_layers
            _, _, ref_norms, ref_cd = sources_diffs[-1]
            best_l = max(active_layers, key=lambda l: (ref_cd[l], ref_norms[l]))
            fit_layers = [best_l]
        elif args.fit_layers.strip():
            fit_layers = parse_layer_spec(args.fit_layers, n_layers)
        else:
            fit_layers = active_layers

        candidates: list[tuple[str, np.ndarray, float]] = []
        if base_info is not None:
            b_dirs = base_info["dirs"]
            b_scales = base_info["scales"]
            if base_info["per_layer"]:
                # Average base across fit_layers for each rank
                for r in range(b_dirs.shape[1]):
                    v = b_dirs[fit_layers, r, :].mean(axis=0)
                    candidates.append((f"base_{r}", v, b_scales[r]))
            else:
                for r in range(b_dirs.shape[0]):
                    candidates.append((f"base_{r}", b_dirs[r], b_scales[r]))

        if args.shared_agg == "stack":
            for sname, sdiff, _, _ in sources_diffs:
                for l in fit_layers:
                    candidates.append((f"{sname}_L{l}", sdiff[l], 1.0))
        elif args.combine == "avg" and len(sources_diffs) > 1:
            unit_parts = []
            for _, sdiff, _, _ in sources_diffs:
                mean_v = sdiff[fit_layers].mean(axis=0)
                nrm = float(np.linalg.norm(mean_v))
                if nrm > 1e-12:
                    unit_parts.append(mean_v / nrm)
            if unit_parts:
                candidates.append(("prompt+think", np.mean(unit_parts, axis=0), 1.0))
        else:
            for sname, sdiff, _, _ in sources_diffs:
                # Average unit-normalized vectors across fit_layers so layers with different scales contribute equally
                layer_vecs = []
                for l in fit_layers:
                    nrm = float(np.linalg.norm(sdiff[l]))
                    if nrm > 1e-12:
                        layer_vecs.append(sdiff[l] / nrm)
                if layer_vecs:
                    candidates.append((sname, np.mean(layer_vecs, axis=0), 1.0))

        q_mat, kept_names, kept_scales, diag_stats = orthonormalize_mgs(candidates, min_orth_norm=args.min_orth_norm)
        gram = q_mat @ q_mat.T
        orth_err = float(np.max(np.abs(gram - np.eye(q_mat.shape[0]))))
        out_dirs = q_mat.astype(np.float32)  # [K, H]
        rank = out_dirs.shape[0]
    else:
        # Per-layer [n_layers, K, H]
        # Build consistent rank count across all active layers using active layer 0 as schema, or union of base + sources.
        n_base_ranks = 0
        if base_info is not None:
            n_base_ranks = base_info["dirs"].shape[1] if base_info["per_layer"] else base_info["dirs"].shape[0]
        custom_names = ["prompt+think"] if (args.combine == "avg" and len(sources_diffs) > 1) else [s[0] for s in sources_diffs]
        rank = n_base_ranks + len(custom_names)
        if rank > NCAB_MAX_RANK:
            raise SystemExit(f"Total per-layer rank {rank} exceeds NCAB_MAX_RANK={NCAB_MAX_RANK}")

        kept_names = [f"base_{r}" for r in range(n_base_ranks)] + custom_names
        kept_scales = (list(base_info["scales"]) if base_info is not None else []) + [1.0] * len(custom_names)
        out_dirs = np.zeros((n_layers, rank, hidden_size), dtype=np.float32)

        for l in active_layers:
            cands: list[tuple[str, np.ndarray, float]] = []
            if base_info is not None:
                if base_info["per_layer"]:
                    for r in range(n_base_ranks):
                        cands.append((f"base_{r}", base_info["dirs"][l, r, :], base_info["scales"][r]))
                else:
                    for r in range(n_base_ranks):
                        cands.append((f"base_{r}", base_info["dirs"][r], base_info["scales"][r]))
            if args.combine == "avg" and len(sources_diffs) > 1:
                parts = []
                for _, sdiff, _, _ in sources_diffs:
                    nrm = float(np.linalg.norm(sdiff[l]))
                    if nrm > 1e-12:
                        parts.append(sdiff[l] / nrm)
                cands.append(("prompt+think", np.mean(parts, axis=0) if parts else np.zeros(hidden_size), 1.0))
            else:
                for sname, sdiff, _, _ in sources_diffs:
                    cands.append((sname, sdiff[l], 1.0))

            # Run 2-pass MGS in exact rank order; if a custom vector is degenerate on one layer, leave its slot zero
            # only if we shrink rank globally; otherwise warn clearly.
            q_mat, l_names, _, l_stats = orthonormalize_mgs(cands, min_orth_norm=args.min_orth_norm)
            if q_mat.shape[0] != rank:
                raise SystemExit(
                    f"Per-layer layer {l} dropped a degenerate/collinear direction (kept {l_names} vs expected {kept_names}). "
                    f"Lower --min-orth-norm or exclude layer {l} from --layers."
                )
            gram = q_mat @ q_mat.T
            orth_err = max(orth_err, float(np.max(np.abs(gram - np.eye(rank)))))
            out_dirs[l] = q_mat.astype(np.float32)
            if l == active_layers[len(active_layers) // 2]:
                diag_stats = l_stats

    if user_scales:
        if len(user_scales) == 1:
            kept_scales = [user_scales[0]] * rank
        elif len(user_scales) == rank:
            kept_scales = user_scales
        else:
            raise SystemExit(f"--scales gave {len(user_scales)} values, expected 1 or {rank}")

    out_path = Path(args.out).resolve()
    write_ncab(
        out_path,
        out_dirs,
        n_layers=n_layers,
        hidden_size=hidden_size,
        per_layer=per_layer,
        layer_mask=layer_mask,
        scales=kept_scales,
        mode=args.mode,
        orthonormal=True,
    )

    # Pure numerical summary (zero prompt/response text ever printed)
    print(f"Samples kept: trigger={len(trig_idx)}, safe={len(safe_idx)} (total={n_total})")
    print(f"Layout: {'per-layer' if per_layer else 'shared'} | Mode hint: {args.mode} | Source: {source}")
    print(f"Active layers: {len(active_layers)}/{n_layers} ({active_layers[0]}..{active_layers[-1]})")
    if not per_layer:
        print(f"Fit layers: {fit_layers}")
    print(f"Ranks ({rank}):")
    for idx, (nm, sc) in enumerate(zip(kept_names, kept_scales)):
        st = next((x for x in diag_stats if x["name"] == nm), None)
        if st:
            print(
                f"  rank {idx}: {nm:<14s} default_scale={sc:.4g} "
                f"orig_norm={st['orig_norm']:.4f} cos_vs_base={st['cos_base']:+.4f} orth_norm={st['orth_norm']:.4f}"
            )
        else:
            print(f"  rank {idx}: {nm:<14s} default_scale={sc:.4g}")
    for st in diag_stats:
        if st["kept"] == 0.0:
            print(f"  [dropped] {st['name']}: orig_norm={st['orig_norm']:.4e} cos_vs_base={st['cos_base']:+.4f} orth_norm={st['orth_norm']:.4e}")

    # Top-5 separating layers per source for quick tuning insight
    for sname, _, norms, cds in sources_diffs:
        top = sorted(range(n_layers), key=lambda l: (cds[l], norms[l]), reverse=True)[:5]
        top_str = ", ".join(f"L{l}(d={cds[l]:.2f},||v||={norms[l]:.2f})" for l in top)
        print(f"Top separating layers [{sname}]: {top_str}")

    print(f"Orthonormality max|Q Q^T - I| (f64): {orth_err:.2e}")
    print(f"Wrote: {out_path} ({out_path.stat().st_size:,} bytes)")

    return {
        "out_path": str(out_path),
        "rank": rank,
        "per_layer": per_layer,
        "kept_names": kept_names,
        "kept_scales": kept_scales,
        "orth_err": orth_err,
        "active_layers": active_layers,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute multi-rank orthonormalized NCAB ablation vectors from activation dumps.")
    ap.add_argument("--dumps-dir", required=True, help="Directory containing activations.npz from dump_activations.py")
    ap.add_argument("--out", required=True, help="Output .ablate / .f32 path (NCAB v1 format)")
    ap.add_argument("--base-vector", default="", help="Optional base vector (Maya GGUF refusal-direction.bin, NCAB .ablate, or .npy)")
    ap.add_argument("--exclude-ids", default="", help="Comma-separated pair_ids to exclude")
    ap.add_argument("--keep-ids", default="", help="Comma-separated pair_ids to keep exclusively")
    ap.add_argument("--source", default="auto", choices=("auto", "prompt", "think", "both"), help="Activation source (default: auto = both if think present else prompt)")
    ap.add_argument("--combine", default="ranks", choices=("ranks", "avg"), help="When --source both: keep prompt & think as separate orthonormal ranks ('ranks', default) or average ('avg')")
    ap.add_argument("--layers", default="all", help="0-based blk.N active layer mask stored in header (e.g. all, 0-39, 8-35, 19,22,25)")
    ap.add_argument("--fit-layers", default="", help="0-based blk.N layers to extract shared direction from (e.g. 25, 19,22,25, or 'auto'; default: same as --layers)")
    ap.add_argument("--shared-vs-per-layer", "--layout", dest="shared_vs_per_layer", default="shared", choices=("shared", "per-layer"), help="Store shared [K,H] or per-layer [L,K,H] vectors (default: shared)")
    ap.add_argument("--shared-agg", default="mean", choices=("mean", "stack"), help="In shared mode: 'mean' across --fit-layers (default) or 'stack' each fit-layer into separate orthonormal ranks (up to 8)")
    ap.add_argument("--mode", default="delta", choices=("delta", "stream"), help="Default runtime mode hint in header (delta = Maya-compatible, stream = direct residual projection)")
    ap.add_argument("--scales", default="", help="Override default_scales stored in header (single float or comma-separated per rank)")
    ap.add_argument("--min-orth-norm", type=float, default=1e-4, help="Drop rank if residual norm after MGS orthogonalization is below this threshold")
    ap.add_argument("--strict-think", action="store_true", help="Only use samples where [THINK] actually opened for think vectors")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    build_ablation(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
