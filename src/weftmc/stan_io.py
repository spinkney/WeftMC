"""Automatic Stan model compilation, parameter/dimension discovery, and draw summaries."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


_BLOCK_HEADER_RE = re.compile(
    r"\b(functions|data|transformed\s+data|parameters|transformed\s+parameters|model|generated\s+quantities)\s*\{"
)


def strip_stan_comments(source: str) -> str:
    """Blank // and /* ... */ comments with spaces while preserving exact character offsets and newlines."""
    chars = list(source)
    n = len(chars)
    i = 0
    in_str = False
    while i < n:
        ch = chars[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "/" and i + 1 < n and chars[i + 1] == "/":
            while i < n and chars[i] != "\n":
                chars[i] = " "
                i += 1
            continue
        if ch == "/" and i + 1 < n and chars[i + 1] == "*":
            chars[i] = " "
            chars[i + 1] = " "
            i += 2
            while i < n:
                if chars[i] == "*" and i + 1 < n and chars[i + 1] == "/":
                    chars[i] = " "
                    chars[i + 1] = " "
                    i += 2
                    break
                if chars[i] != "\n":
                    chars[i] = " "
                i += 1
            continue
        i += 1
    return "".join(chars)


def split_stan_blocks(source: str) -> dict[str, tuple[int, int, str]]:
    """Return mapping of normalized block_name -> (body_start, body_end, body_text)."""
    clean = strip_stan_comments(source)
    blocks: dict[str, tuple[int, int, str]] = {}
    pos = 0
    n = len(clean)
    while pos < n:
        m = _BLOCK_HEADER_RE.search(clean, pos)
        if not m:
            break
        bname = re.sub(r"\s+", " ", m.group(1).strip())
        brace_open = m.end() - 1
        depth = 0
        idx = brace_open
        while idx < n:
            ch = clean[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blocks[bname] = (brace_open + 1, idx, source[brace_open + 1 : idx])
                    pos = idx + 1
                    break
            idx += 1
        else:
            break
    return blocks


def find_companion_stan_file(library_or_stan: str | Path) -> Path | None:
    """Locate the .stan source file corresponding to a .stan path or compiled _model.so."""
    p = Path(library_or_stan).resolve()
    if p.suffix == ".stan" and p.is_file():
        return p
    stem = p.name
    for suf in ("_model.so", "_model.dylib", "_model.dll", ".so", ".dylib", ".dll"):
        if stem.endswith(suf):
            base = stem[: -len(suf)]
            cand = p.with_name(f"{base}.stan")
            if cand.is_file():
                return cand
    return None


def resolve_stan_library(
    model_or_stan: str | Path,
    *,
    stan_threads: bool = True,
    user_header: str | Path | None = None,
    stanc_args: Sequence[str] | None = None,
    make_args: Sequence[str] | None = None,
) -> tuple[Path, Path | None]:
    """Accept a compiled BridgeStan library, a .stan file, or an inline Stan source string.

    Sanitizes filenames containing spaces or parentheses (e.g. ``model (1).stan``) so GNU Make
    and ``stanc3`` succeed cleanly, and caches inline Stan strings under ``~/.cache/weftmc/stan_models``.
    Returns ``(library_path, stan_source_path_or_None)``.
    """
    if isinstance(model_or_stan, str) and ("{" in model_or_stan or "\n" in model_or_stan):
        sha16 = hashlib.sha256(model_or_stan.encode("utf-8")).hexdigest()[:16]
        cache_dir = Path.home() / ".cache" / "weftmc" / "stan_models" / f"inline_{sha16}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        p = cache_dir / f"inline_{sha16}.stan"
        if not p.is_file() or p.read_text(encoding="utf-8") != model_or_stan:
            p.write_text(model_or_stan, encoding="utf-8")
    else:
        p = Path(model_or_stan).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Stan model or library not found: {p}")

    if p.suffix in (".so", ".dylib", ".dll"):
        return p, find_companion_stan_file(p)
    if p.suffix != ".stan":
        raise ValueError(f"Expected a .stan file or compiled BridgeStan library (.so/.dylib/.dll), got: {p}")

    orig_stan = p
    clean_stem = re.sub(r"[^A-Za-z0-9_]+", "_", p.stem).strip("_")
    clean_stem = re.sub(r"_\d+$", "", clean_stem) or "stan_model"
    compile_stan = p
    if p.stem != clean_stem or " " in p.name:
        sanitized = p.with_name(f"{clean_stem}.stan")
        if not sanitized.exists() or sanitized.read_bytes() != p.read_bytes():
            shutil.copy2(p, sanitized)
        compile_stan = sanitized

    import bridgestan

    args = list(make_args) if make_args is not None else []
    s_args = list(stanc_args) if stanc_args is not None else []
    if stan_threads and not any(a.startswith("STAN_THREADS=") for a in args):
        args.append("STAN_THREADS=true")
    if user_header is not None:
        hdr_path = Path(user_header).expanduser().resolve()
        if not hdr_path.is_file():
            raise FileNotFoundError(f"USER_HEADER not found: {hdr_path}")
        if not any(a.startswith("USER_HEADER=") for a in args):
            args.append(f"USER_HEADER={hdr_path}")
        if not any(a.startswith("BRIDGE_O=") for a in args):
            args.append(f"BRIDGE_O={compile_stan.with_suffix('.bridgestan.o')}")
        if "--allow-undefined" not in s_args:
            s_args.append("--allow-undefined")
    lib = Path(bridgestan.compile_model(str(compile_stan), stanc_args=s_args, make_args=args)).resolve()
    return lib, orig_stan


def prepare_stan_data(
    data: str | Path | Mapping | None,
    *,
    stan_source: str | Path | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-9,
    max_steps: int = 500_000,
    extra_data: Mapping | None = None,
) -> tuple[str, dict]:
    """Load Stan data (dict, JSON string, or JSON file) and populate declared ODE tolerances if missing."""
    if data is None or data == "" or data == "{}":
        parsed: dict = {}
    elif isinstance(data, Mapping):
        parsed = dict(data)
    elif isinstance(data, Path) or (isinstance(data, str) and not data.lstrip().startswith("{") and Path(data).is_file()):
        parsed = json.loads(Path(data).read_text())
    elif isinstance(data, str):
        parsed = json.loads(data)
    else:
        raise TypeError(f"Unsupported Stan data type: {type(data)!r}")

    src_text: str | None = None
    if isinstance(stan_source, Path) and stan_source.is_file():
        src_text = stan_source.read_text()
    elif isinstance(stan_source, str):
        if stan_source.endswith(".stan") and Path(stan_source).is_file():
            src_text = Path(stan_source).read_text()
        else:
            src_text = stan_source

    if src_text:
        blocks = split_stan_blocks(src_text)
        data_body = strip_stan_comments(blocks["data"][2]) if "data" in blocks else ""
        defaults = {"rel_tol": rtol, "abs_tol": atol, "max_num_steps": int(max_steps)}
        for key, val in defaults.items():
            if key not in parsed and re.search(rf"\b{key}\b", data_body):
                parsed[key] = val

    if extra_data:
        parsed.update(extra_data)

    return json.dumps(parsed), parsed


def resolve_unconstrained_names(stan_model) -> tuple[list[str], dict[str, list[int]]]:
    """Map each unconstrained coordinate to the actual constrained parameter(s) it perturbs.

    Fixes BridgeStan's column-major ``param_unc_names()`` ordering mismatch on ``array[K] vector[M]``
    blocks (which Stan stores row-major in unconstrained memory): returns ``(resolved_unc_names,
    family_groups)`` where ``array[K] vector[M]`` coordinates are grouped by column ``m`` across
    all ``k = 1..K`` when ``K >= 2`` and ``M >= 2``.
    """
    d = int(stan_model.param_unc_num())
    raw_unc = list(stan_model.param_unc_names())
    con_names = list(stan_model.param_names(include_tp=False, include_gq=False))
    if d == 0:
        return [], {}

    try:
        z0 = np.zeros(d, dtype=np.float64)
        c0 = np.asarray(stan_model.param_constrain(z0, include_tp=False, include_gq=False), dtype=np.float64)
        resolved: list[str] = []
        moved_lists: list[list[str]] = []
        for j in range(d):
            zj = z0.copy()
            zj[j] = 0.37
            cj = np.asarray(stan_model.param_constrain(zj, include_tp=False, include_gq=False), dtype=np.float64)
            nz = [con_names[k] for k in np.where(np.abs(cj - c0) > 1e-12)[0]]
            moved_lists.append(nz)
            if len(nz) == 1:
                resolved.append(nz[0])
            elif len(nz) > 1:
                # Structured vector (simplex, sum_to_zero_vector, corr_matrix, etc.): keep common prefix + ordinal.
                prefix_parts = nz[0].split(".")[:-1]
                prefix = ".".join(prefix_parts) if prefix_parts else raw_unc[j].split(".")[0]
                resolved.append(f"{prefix}.{raw_unc[j].split('.')[-1]}")
            else:
                resolved.append(raw_unc[j])
    except Exception:
        return raw_unc, {}

    # Check if any 2D `base.k.m` array-of-vectors block was reordered relative to raw_unc:
    # if `resolved` has `base.1.1..base.1.M, base.2.1..base.2.M`, group by parameter column `base[:,m]`
    # across subjects `k = 1..K` when each column has >= 2 subjects, OR preserve standard block order.
    by_top: dict[str, list[tuple[int, list[str]]]] = defaultdict(list)
    for j, nm in enumerate(resolved):
        parts = nm.split(".")
        by_top[parts[0]].append((j, parts))

    family_groups: dict[str, list[int]] = {}
    reordered_detected = resolved != raw_unc
    if reordered_detected:
        for top, entries in by_top.items():
            if all(len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit() for _, parts in entries):
                rows = sorted({int(parts[1]) for _, parts in entries})
                cols = sorted({int(parts[2]) for _, parts in entries})
                # Check if memory is row-major (subject-major) while raw_unc was column-major:
                first_pair = entries[: min(2, len(entries))]
                is_row_major = len(first_pair) == 2 and first_pair[0][1][1] == first_pair[1][1][1]
                if is_row_major and len(rows) >= 2 and len(cols) >= 2:
                    for col in cols:
                        col_idxs = [j for j, parts in entries if int(parts[2]) == col]
                        if col_idxs:
                            family_groups[f"{top}[*,{col}]"] = col_idxs
                    continue
            if all(len(parts) >= 3 and parts[1].isdigit() for _, parts in entries):
                sub_map: dict[str, list[int]] = defaultdict(list)
                for j, parts in entries:
                    sub_map[f"{top}.{parts[1]}"].append(j)
                if all(len(v) >= 2 for v in sub_map.values()):
                    for sname, sidxs in sub_map.items():
                        family_groups[sname] = sidxs
                    continue
            family_groups[top] = [j for j, _ in entries]

    return resolved, family_groups


@dataclass(frozen=True)
class VariableSpec:
    """Discovered Stan variable metadata across parameters, transformed parameters, and generated quantities."""

    name: str
    block: str
    shape: tuple[int, ...]
    dims: tuple[str, ...]
    flat_indices: tuple[int, ...]


@dataclass(frozen=True)
class StanModelSchema:
    """Automatic parameter, shape, dimension, and label metadata for a BridgeStan model."""

    variables: tuple[VariableSpec, ...]
    coords: dict[str, tuple[str, ...]]
    raw_names: tuple[str, ...]
    labels: tuple[str, ...]

    def label_map(self) -> dict[str, str]:
        return dict(zip(self.raw_names, self.labels))


def _infer_coords_from_source_and_data(
    stan_source: str | None,
    data: Mapping | None,
    user_coords: Mapping[str, Sequence[str]] | None,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Infer coordinate labels and variable dim assignments from Stan source, data, and optional overrides."""
    coords: dict[str, tuple[str, ...]] = {}
    var_dims: dict[str, tuple[str, ...]] = {}

    if data:
        if "N_participants" in data and 1 <= int(data["N_participants"]) <= 26:
            n_p = int(data["N_participants"])
            coords.setdefault("subject", tuple(chr(ord("A") + k) for k in range(n_p)))

    if stan_source:
        # Parse optional `@coords name: a, b, c` or `coords[name]: a, b, c` annotations in comments.
        for m in re.finditer(r"(?:@coords\s+(\w+)|coords\[(\w+)\])\s*:?\s*([^\n]+)", stan_source):
            cname = m.group(1) or m.group(2)
            if cname:
                vals = tuple(tok.strip() for tok in m.group(3).split(",") if tok.strip())
                if vals:
                    coords[cname] = vals

    if user_coords:
        for k, v in user_coords.items():
            coords[str(k)] = tuple(str(x) for x in v)

    # Automatically derive subset & slice coordinate axes from Stan `transformed data` index arrays
    # (e.g., `array[9] int F = {1, 8, ...};` or `M[2:5]`, `M[6:7]`) whenever a base coordinate axis matches length L.
    if stan_source and coords:
        clean_src = strip_stan_comments(stan_source)
        int_consts: dict[str, int] = {}
        for m in re.finditer(r"\bint\s+(\w+)\s*=\s*(\d+)\s*;", clean_src):
            int_consts[m.group(1)] = int(m.group(2))
        base_by_len = {len(v): (k, v) for k, v in coords.items()}
        for m in re.finditer(r"\barray\[\d+\]\s+int\s+(\w+)\s*=\s*\{([\d,\s]+)\}\s*;", clean_src):
            idx_name = m.group(1)
            idxs = [int(tok.strip()) - 1 for tok in m.group(2).split(",") if tok.strip()]
            if idxs:
                max_i = max(idxs) + 1
                cand = next(
                    ((bk, bv) for blen, (bk, bv) in base_by_len.items() if blen >= max_i and bk != "subject"),
                    None,
                )
                if cand is not None:
                    _, bvals = cand
                    sub_key = f"_idx_{idx_name}"
                    coords.setdefault(sub_key, tuple(bvals[i] for i in idxs))

    return coords, var_dims


def discover_stan_schema(
    stan_model,
    *,
    include_tp: bool = True,
    include_gq: bool = True,
    stan_source: str | Path | None = None,
    data: Mapping | None = None,
    coords: Mapping[str, Sequence[str]] | None = None,
    dims: Mapping[str, Sequence[str]] | None = None,
    one_based: bool = True,
) -> StanModelSchema:
    """Automatically discover variable blocks, array shapes, and formatted parameter labels."""
    p_names = set(stan_model.param_names(include_tp=False, include_gq=False))
    tp_names = set(stan_model.param_names(include_tp=True, include_gq=False)) - p_names
    all_raw = list(stan_model.param_names(include_tp=include_tp, include_gq=include_gq))

    src_text: str | None = None
    if isinstance(stan_source, Path) and stan_source.is_file():
        src_text = stan_source.read_text()
    elif isinstance(stan_source, str):
        src_text = Path(stan_source).read_text() if stan_source.endswith(".stan") and Path(stan_source).is_file() else stan_source

    inferred_coords, inferred_dims = _infer_coords_from_source_and_data(src_text, data, coords)
    if dims:
        for k, v in dims.items():
            inferred_dims[str(k)] = tuple(str(x) for x in v)

    grouped: dict[str, list[tuple[int, tuple[int, ...]]]] = defaultdict(list)
    order: list[str] = []
    for flat_idx, raw in enumerate(all_raw):
        parts = raw.split(".")
        base = parts[0]
        if base not in grouped:
            order.append(base)
        idx_zero = tuple(int(p) - 1 for p in parts[1:]) if len(parts) > 1 else ()
        grouped[base].append((flat_idx, idx_zero))

    variables: list[VariableSpec] = []
    labels = [""] * len(all_raw)

    for base in order:
        entries = grouped[base]
        first_raw = all_raw[entries[0][0]]
        if first_raw in p_names:
            blk = "parameters"
        elif first_raw in tp_names:
            blk = "transformed_parameters"
        else:
            blk = "generated_quantities"

        if entries[0][1] == ():
            shape: tuple[int, ...] = ()
        else:
            ndim = len(entries[0][1])
            shape = tuple(max(idx[d] for _, idx in entries) + 1 for d in range(ndim))

        if base in inferred_dims and len(inferred_dims[base]) == len(shape):
            vdims = inferred_dims[base]
        else:
            auto_dims: list[str] = []
            for ax, sz in enumerate(shape):
                matched = None
                if "subject" in inferred_coords and len(inferred_coords["subject"]) == sz and ax == 0 and len(shape) >= 1:
                    # Prefer subject axis on leading dimension of subject-indexed arrays/vectors (e.g. theta, psi_*).
                    if base.startswith(("theta", "psi", "z_liv", "z_subj")) and base not in ("theta_pop", "theta_new"):
                        matched = "subject"
                if matched is None:
                    matched = next(
                        (
                            ck
                            for ck, cv in inferred_coords.items()
                            if len(cv) == sz and ck != "subject"
                        ),
                        None,
                    )
                if matched is None and "subject" in inferred_coords and len(inferred_coords["subject"]) == sz:
                    matched = "subject"
                auto_dims.append(matched if matched else f"dim_{ax}")
            vdims = tuple(auto_dims)

        variables.append(
            VariableSpec(
                name=base,
                block=blk,
                shape=shape,
                dims=vdims,
                flat_indices=tuple(fi for fi, _ in entries),
            )
        )

        for fi, idx_zero in entries:
            if not idx_zero:
                labels[fi] = base
            else:
                parts_lbl: list[str] = []
                for d_name, i0 in zip(vdims, idx_zero):
                    if d_name in inferred_coords and 0 <= i0 < len(inferred_coords[d_name]):
                        parts_lbl.append(inferred_coords[d_name][i0])
                    else:
                        parts_lbl.append(str(i0 + 1 if one_based else i0))
                labels[fi] = f"{base}[{','.join(parts_lbl)}]"

    return StanModelSchema(
        variables=tuple(variables),
        coords=inferred_coords,
        raw_names=tuple(all_raw),
        labels=tuple(labels),
    )


def extract_structured_draws(schema: StanModelSchema, flat_draws: np.ndarray) -> dict[str, np.ndarray]:
    """Reshape 2D ``(draws, P)`` or 3D ``(chains, draws, P)`` flat constrained columns into named Stan arrays."""
    arr = np.asarray(flat_draws, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError("flat_draws must have shape (draws, params) or (chains, draws, params)")
    lead_shape = arr.shape[:-1]
    out: dict[str, np.ndarray] = {}
    for var in schema.variables:
        cols = arr[..., list(var.flat_indices)]
        if var.shape == ():
            out[var.name] = cols[..., 0]
        else:
            # Stan / BridgeStan flatten multi-dimensional variables in Fortran (column-major) order:
            # theta.1.1, theta.2.1, ..., theta.1.2, theta.2.2 -> reshape(..., *var.shape, order="F")
            expected = int(np.prod(var.shape))
            if cols.shape[-1] == expected:
                flat_lead = int(np.prod(lead_shape))
                reshaped = np.reshape(cols.reshape(flat_lead, expected), (flat_lead, *var.shape), order="F")
                out[var.name] = reshaped.reshape(*lead_shape, *var.shape)
            else:
                out[var.name] = cols
    return out


def _default_superchain_ids(n_chains: int) -> np.ndarray | None:
    """Choose K in {16, 8, 4} equal-sized superchains of >= 2 subchains for nested R-hat when n_chains >= 16."""
    if n_chains < 16:
        return None
    for k_super in (16, 8, 4):
        if n_chains % k_super == 0 and (n_chains // k_super) >= 2:
            return np.repeat(np.arange(k_super, dtype=np.int64), n_chains // k_super)
    return None


def _split_chains_2d(col_chains: np.ndarray) -> np.ndarray:
    c, n = col_chains.shape
    half = n // 2
    if half < 2:
        return col_chains
    return np.vstack([col_chains[:, :half], col_chains[:, n - half :]])


def _z_scale_2d(ary: np.ndarray) -> np.ndarray:
    flat = ary.ravel()
    s = len(flat)
    ranks = rankdata(flat, method="average")
    u = np.clip((ranks - 0.375) / (float(s) + 0.25), 1e-12, 1.0 - 1e-12)
    return ndtri(u).reshape(ary.shape)


def _numpy_rhat_split(ary_split_z: np.ndarray) -> float:
    m, n = ary_split_z.shape
    if m < 2 or n < 2:
        return float("nan")
    chain_means = np.mean(ary_split_z, axis=1)
    chain_vars = np.var(ary_split_z, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    if w <= 0.0:
        return 1.0
    b_over_n = float(np.var(chain_means, ddof=1))
    var_plus = ((n - 1.0) / n) * w + b_over_n
    return float(np.sqrt(var_plus / w))


def _numpy_rhat_nested_raw(ary: np.ndarray, superchain_ids: np.ndarray) -> float:
    """Exact nested R-hat (Margossian, Hoffman, Sountris, Zhang & Carpenter 2024, Eq. 4-8)."""
    _, n = ary.shape
    superchains = np.unique(superchain_ids)
    m_per = len(superchain_ids) // len(superchains)
    chain_mean = np.mean(ary, axis=1)
    chain_var = np.var(ary, axis=1, ddof=1) if n > 1 else np.zeros(len(ary))
    super_mean = np.array([np.mean(chain_mean[superchain_ids == k]) for k in superchains])
    b_within = (
        np.zeros(len(superchains))
        if m_per <= 1
        else np.array([np.var(chain_mean[superchain_ids == k], ddof=1) for k in superchains])
    )
    w_within = (
        np.zeros(len(superchains))
        if n <= 1
        else np.array([np.mean(chain_var[superchain_ids == k]) for k in superchains])
    )
    b_super = float(np.var(super_mean, ddof=1))
    w_super = float(np.mean(w_within + b_within))
    if w_super <= 0.0:
        return 1.0
    return float(np.sqrt(1.0 + b_super / w_super))


def _numpy_ess_1d_chains(ary_split_z: np.ndarray) -> float:
    """Geyer's initial positive sequence bulk/tail ESS on split rank-normalized chains."""
    m, n = ary_split_z.shape
    if m < 1 or n < 4:
        return float(m * n)
    chain_vars = np.var(ary_split_z, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    if w <= 1e-30:
        return float(m * n)
    b_over_n = float(np.var(np.mean(ary_split_z, axis=1), ddof=1)) if m > 1 else 0.0
    var_plus = ((n - 1.0) / n) * w + b_over_n
    centered = ary_split_z - np.mean(ary_split_z, axis=1, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(max(2 * n, 4))))
    spec = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, :n]
    acov /= np.arange(n, 0, -1, dtype=np.float64)[None, :]
    # Unbiased sample scaling (n / (n - 1)) on lag-0 matches ddof=1 variance
    mean_acov = np.mean(acov, axis=0) * (float(n) / max(float(n - 1), 1.0))
    rho_hat = 1.0 - (w - mean_acov) / max(var_plus, 1e-30)
    max_pairs = n // 2
    if max_pairs < 1:
        return float(m * n)
    p_sum = rho_hat[0 : 2 * max_pairs : 2] + rho_hat[1 : 2 * max_pairs : 2]
    pos_pairs: list[float] = []
    for val in p_sum:
        if val <= 0.0:
            break
        pos_pairs.append(float(val))
    for k in range(1, len(pos_pairs)):
        if pos_pairs[k] > pos_pairs[k - 1]:
            pos_pairs[k] = pos_pairs[k - 1]
    tau_hat = -1.0 + 2.0 * sum(pos_pairs)
    tau_hat = max(tau_hat, 1.0 / (1.0 + np.log10(max(m * n, 2))))
    return float(min(m * n, (m * n) / tau_hat))


def summarize_draws(
    draws: np.ndarray,
    names: Sequence[str],
    *,
    ci_prob: float = 0.89,
    psis_ess: float | None = None,
    superchain_ids: Sequence[int] | None = None,
) -> list[dict]:
    """Compute posterior summary rows for 2D VI ``(draws, params)`` or 3D MCMC ``(chains, draws, params)``."""
    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim == 2:
        arr3 = arr[None, :, :]
        is_mcmc = False
    elif arr.ndim == 3:
        arr3 = arr
        is_mcmc = arr.shape[0] >= 2
    else:
        raise ValueError("draws must have shape (draws, params) or (chains, draws, params)")

    n_chains, n_draws, n_params = arr3.shape
    if len(names) != n_params:
        raise ValueError(f"Expected {n_params} parameter names, got {len(names)}")

    eff_super = (
        np.asarray(superchain_ids, dtype=np.int64)
        if superchain_ids is not None
        else (_default_superchain_ids(n_chains) if is_mcmc else None)
    )

    alpha = 0.5 * (1.0 - float(ci_prob))
    q_lo, q_hi = alpha, 1.0 - alpha
    flat = arr3.reshape(n_chains * n_draws, n_params)

    try:
        from arviz_stats.base import array_stats as az_stats
    except ImportError:
        az_stats = None

    rows: list[dict] = []
    for j, name in enumerate(names):
        col_flat = flat[:, j]
        col_chains = arr3[:, :, j]
        mean = float(np.mean(col_flat))
        sd = float(np.std(col_flat, ddof=1)) if len(col_flat) > 1 else 0.0
        lb, med, ub = (float(v) for v in np.quantile(col_flat, [q_lo, 0.5, q_hi]))

        ess_bulk: float | None = None
        ess_tail: float | None = None
        r_hat: float | None = None
        r_hat_nested: float | None = None
        mcse_mean: float | None = None
        mcse_sd: float | None = None

        if is_mcmc and n_draws >= 4:
            if float(np.ptp(col_flat)) == 0.0:
                ess_bulk = float(n_chains * n_draws)
                ess_tail = float(n_chains * n_draws)
                r_hat = 1.0
                r_hat_nested = 1.0 if eff_super is not None else None
                mcse_mean = 0.0
                mcse_sd = 0.0
            elif az_stats is not None:
                ess_bulk = float(az_stats.ess(col_chains, method="bulk"))
                ess_tail = float(az_stats.ess(col_chains, method="tail", prob=0.90))
                r_hat = float(az_stats.rhat(col_chains))
                if eff_super is not None:
                    r_hat_nested = float(az_stats.rhat_nested(col_chains, superchain_ids=eff_super))
                mcse_mean = float(az_stats.mcse(col_chains, method="mean"))
                mcse_sd = float(az_stats.mcse(col_chains, method="sd"))
            else:
                split_c = _split_chains_2d(col_chains)
                z_bulk = _z_scale_2d(split_c)
                z_fold = _z_scale_2d(np.abs(split_c - np.median(split_c)))
                ess_bulk = _numpy_ess_1d_chains(z_bulk)
                q05, q95 = np.quantile(split_c, [0.05, 0.95])
                ess_tail = min(
                    _numpy_ess_1d_chains((split_c <= q05).astype(np.float64)),
                    _numpy_ess_1d_chains((split_c >= q95).astype(np.float64)),
                )
                r_hat = max(_numpy_rhat_split(z_bulk), _numpy_rhat_split(z_fold))
                if eff_super is not None:
                    sup_split = np.hstack([eff_super, eff_super]) if len(split_c) == 2 * len(eff_super) else eff_super
                    r_hat_nested = max(
                        _numpy_rhat_nested_raw(z_bulk, sup_split),
                        _numpy_rhat_nested_raw(z_fold, sup_split),
                    )
                mcse_mean = sd / np.sqrt(max(ess_bulk, 1.0))
                mcse_sd = sd / np.sqrt(max(2.0 * (ess_bulk - 1.0), 1.0))
        elif psis_ess is not None and psis_ess > 1.0:
            eff_n = float(psis_ess)
            ess_bulk = eff_n
            mcse_mean = sd / np.sqrt(eff_n)
            mcse_sd = sd / np.sqrt(max(2.0 * (eff_n - 1.0), 1.0))

        rows.append(
            {
                "name": str(name),
                "mean": mean,
                "sd": sd,
                "eti_lb": lb,
                "median": med,
                "eti_ub": ub,
                "ess_bulk": ess_bulk,
                "ess_tail": ess_tail,
                "r_hat": r_hat,
                "r_hat_nested": r_hat_nested,
                "mcse_mean": mcse_mean,
                "mcse_sd": mcse_sd,
            }
        )
    return rows


def format_summary_table(
    rows: Sequence[Mapping],
    *,
    ci_prob: float = 0.89,
    digits: int = 3,
    include_mcmc_cols: bool | None = None,
) -> str:
    """Format summary rows from ``summarize_draws`` into an aligned plain-text table."""
    if not rows:
        return "(no parameters)"
    pct = int(round(100 * ci_prob))
    lb_hdr = f"eti{pct}_lb"
    ub_hdr = f"eti{pct}_ub"

    has_mcmc = (
        include_mcmc_cols
        if include_mcmc_cols is not None
        else any(r.get("r_hat") is not None for r in rows)
    )
    has_nested = has_mcmc and any(r.get("r_hat_nested") is not None for r in rows)
    width = max(max(len(str(r["name"])) for r in rows), 12)
    fmt = lambda v: f"{float(v):.{digits}g}" if v is not None and np.isfinite(v) else "    n/a"

    if has_mcmc:
        nest_hdr = f" {'rhat_nest':>9}" if has_nested else ""
        header = (
            f"{'':<{width}} {'mean':>8} {'sd':>8} {lb_hdr:>8} {ub_hdr:>8} "
            f"{'ess_bulk':>8} {'ess_tail':>8} {'r_hat':>6}{nest_hdr} {'mcse_mean':>9} {'mcse_sd':>8}"
        )
        lines = [header]
        for r in rows:
            eb = f"{int(round(r['ess_bulk'])):d}" if r.get("ess_bulk") is not None and np.isfinite(r["ess_bulk"]) else "n/a"
            et = f"{int(round(r['ess_tail'])):d}" if r.get("ess_tail") is not None and np.isfinite(r["ess_tail"]) else "n/a"
            rh = f"{float(r['r_hat']):.3f}" if r.get("r_hat") is not None and np.isfinite(r["r_hat"]) else "  n/a"
            rn = (
                f" {float(r['r_hat_nested']):>9.3f}"
                if has_nested and r.get("r_hat_nested") is not None and np.isfinite(r["r_hat_nested"])
                else ("       n/a" if has_nested else "")
            )
            lines.append(
                f"{str(r['name']):<{width}} {fmt(r['mean']):>8} {fmt(r['sd']):>8} "
                f"{fmt(r['eti_lb']):>8} {fmt(r['eti_ub']):>8} "
                f"{eb:>8} {et:>8} {rh:>6}{rn} {fmt(r.get('mcse_mean')):>9} {fmt(r.get('mcse_sd')):>8}"
            )
        return "\n".join(lines)

    header = f"{'Parameter':<{width}}  {'Mean':>10}  {'SD':>10}  {lb_hdr:>10}  {'50%':>10}  {ub_hdr:>10}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{str(r['name']):<{width}}  {fmt(r['mean']):>10}  {fmt(r['sd']):>10}  "
            f"{fmt(r['eti_lb']):>10}  {fmt(r['median']):>10}  {fmt(r['eti_ub']):>10}"
        )
    return "\n".join(lines)


def write_draws_table_csv(path: str | Path, names: Sequence[str], draws: np.ndarray) -> Path:
    """Write 2D ``(draws, params)`` or 3D ``(chains, draws, params)`` array to CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(draws, dtype=np.float64)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        if arr.ndim == 2:
            writer.writerow(["draw", *names])
            for i, row in enumerate(arr):
                writer.writerow([i, *row.tolist()])
        elif arr.ndim == 3:
            writer.writerow(["chain", "draw", *names])
            for c in range(arr.shape[0]):
                for i in range(arr.shape[1]):
                    writer.writerow([c, i, *arr[c, i].tolist()])
        else:
            raise ValueError("draws must be 2D or 3D")
    return out_path
