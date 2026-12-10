"""Subprocess bridge invoked by the R 'weftmc' package."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import weftmc


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return value


def _run_vi(cfg: dict) -> dict:
    kwargs: dict = {
        "data": cfg["data"],
        "draws": int(cfg["draws"]),
        "refine": cfg["refine"],
        "transport": cfg["transport"],
        "threads": cfg["threads"],
        "seed": int(cfg["seed"]),
        "warn_unreliable": False,
    }
    if cfg.get("rank") is not None:
        kwargs["rank"] = int(cfg["rank"])
    if cfg.get("user_header") is not None:
        kwargs["user_header"] = cfg["user_header"]
    if cfg.get("refine_k_threshold") is not None:
        kwargs["refine_k_threshold"] = float(cfg["refine_k_threshold"])

    res = weftmc.fit_vi(cfg["model"], **kwargs)
    outputs = bool(cfg.get("outputs", True))
    seed = int(cfg["seed"])

    if res.ensemble_draws_3d is not None:
        from weftmc.stan_io import write_draws_table_csv

        p_chains, r_steps, d_dim = res.ensemble_draws_3d.shape
        flat_ens = res.ensemble_draws_3d.reshape(-1, d_dim)
        if res._stan_target is not None:
            flat_con = res._stan_target.transform(flat_ens, outputs=outputs, seed=seed)
            arr_3d = flat_con.reshape(p_chains, r_steps, -1)
            names = res.parameter_labels(outputs=outputs)
        else:
            arr_3d = res.ensemble_draws_3d
            names = list(res.insights.parameter_names)
        write_draws_table_csv(cfg["draws_csv"], names, arr_3d)
        has_chains = True
    else:
        res.save_csv(cfg["draws_csv"], outputs=outputs, seed=seed)
        has_chains = False

    diag = res.diagnostics
    return {
        "has_chains": has_chains,
        "selected_kind": diag.get("selected_kind"),
        "wall_seconds": diag.get("wall_seconds"),
        "compile_seconds": diag.get("compile_seconds"),
        "gradient_calls": diag.get("gradient_calls"),
        "log_density_calls": diag.get("log_density_calls"),
        "psis": res.psis,
        "reliability": res.reliability(),
        "refined": bool((diag.get("ensemble_refinement") or {}).get("enabled", False)),
        "ebl": diag.get("ebl"),
        "symmetry_orbit": diag.get("symmetry_orbit"),
        "table": res.format_posterior_table(outputs=outputs, seed=seed),
        "insights_summary": res.insights.summary(),
    }


def _run_diagnose(cfg: dict) -> dict:
    kwargs: dict = {
        "data": cfg["data"],
        "draws": int(cfg["draws"]),
        "threads": cfg["threads"],
        "seed": int(cfg["seed"]),
    }
    if cfg.get("user_header") is not None:
        kwargs["user_header"] = cfg["user_header"]
    ins = weftmc.diagnose(cfg["model"], **kwargs)
    return {
        "summary": ins.summary(),
        "parameter_names": list(ins.parameter_names),
        "ridge_ratios": np.asarray(ins.ridge_ratios, dtype=np.float64),
        "marginal_scales": np.asarray(ins.marginal_scales, dtype=np.float64),
        "conditional_scales": np.asarray(ins.conditional_scales, dtype=np.float64),
        "psis": {
            "k_hat": ins.psis_k_hat,
            "ess_fraction": ins.psis_ess_fraction,
        },
        "transport_kind": ins.transport_kind,
    }


def _run_reparam(cfg: dict) -> dict:
    ins = None
    if bool(cfg.get("guided", True)):
        kwargs: dict = {
            "data": cfg["data"],
            "threads": cfg["threads"],
            "seed": int(cfg["seed"]),
        }
        if cfg.get("user_header") is not None:
            kwargs["user_header"] = cfg["user_header"]
        ins = weftmc.diagnose(cfg["model"], **kwargs)
    rep = weftmc.reparameterize_stan(
        cfg["model"],
        insights=ins,
        output_path=cfg.get("output_path"),
    )
    return {
        "stan_code": rep.stan_code,
        "summary": rep.summary(),
        "applied": [
            {
                "kind": a.kind,
                "target_params": list(a.target_params),
                "description": getattr(a, "description", ""),
            }
            for a in rep.applied
        ],
    }


def _run_sample(cfg: dict, ensemble: bool) -> dict:
    fn = weftmc.sample_ensemble if ensemble else weftmc.sample_stan
    kwargs: dict = {
        "data": cfg["data"],
        "chains": int(cfg["chains"]),
        "draws": int(cfg["draws"]),
        "threads": cfg["threads"],
        "seed": int(cfg["seed"]),
        "outputs": bool(cfg.get("outputs", True)),
    }
    if cfg.get("warmup") is not None:
        kwargs["warmup"] = int(cfg["warmup"])
    if cfg.get("user_header") is not None:
        kwargs["user_header"] = cfg["user_header"]
    res = fn(cfg["model"], **kwargs)
    res.save_csv(cfg["draws_csv"], outputs=bool(cfg.get("outputs", True)))
    return {
        "has_chains": True,
        "wall_seconds": res.wall_seconds,
        "compile_seconds": res.diagnostics.get("compile_seconds"),
        "production_kernel": res.diagnostics.get("production_kernel"),
        "gradient_calls": res.diagnostics.get("gradient_calls"),
        "health": res.health(),
        "table": res.summary(outputs=bool(cfg.get("outputs", True))),
    }


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cmd = str(cfg["command"])
    if cmd == "vi":
        meta = _run_vi(cfg)
    elif cmd == "diagnose":
        meta = _run_diagnose(cfg)
    elif cmd == "reparam":
        meta = _run_reparam(cfg)
    elif cmd == "sample":
        meta = _run_sample(cfg, ensemble=False)
    elif cmd == "sample_ensemble":
        meta = _run_sample(cfg, ensemble=True)
    else:
        raise ValueError(f"Unknown weftmc R bridge command: {cmd}")
    Path(cfg["meta_json"]).write_text(json.dumps(_clean(meta)), encoding="utf-8")


if __name__ == "__main__":
    main()
