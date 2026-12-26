#!/usr/bin/env python3
"""LIBERO-plus evaluation for LS-JEPA (routed / ensembled) policies.

Modes
-----
--plan    : enumerate a suite's tasks, map each to its original LIBERO task via
            prefix match against the route keys, group task indices by route spec,
            write <output_dir>/plan.json.
--worker  : evaluate a subset (stride) of one spec group's task indices; append
            per-task records to <output_dir>/parts/<spechash>_w<id>.jsonl.
--merge   : merge parts into <output_dir>/success_rates.json with per-category
            breakdown (from LIBERO-plus task_classification.json).

Environment required (set by run_plus_eval.py):
    LIBERO_HOME=/path/to/LIBERO-plus
    LIBERO_CONFIG_PATH=/path/to/libero_plus_config
    PYTHONPATH=<repo>:/path/to/LIBERO-plus
    MUJOCO_GL=egl TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

MAX_STEPS = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
LIBERO_HOME = os.environ.get("LIBERO_HOME", os.path.expanduser("~/LIBERO"))
CLASSIFICATION = os.path.join(
    LIBERO_HOME, "libero", "libero", "benchmark", "task_classification.json"
)


def resolve_orig(plus_name, route_keys):
    cands = [t for t in route_keys if plus_name == t or plus_name.startswith(t)]
    if not cands:
        raise KeyError(f"no route key matches {plus_name}")
    # longest prefix wins; if tie identical key
    cands.sort(key=len, reverse=True)
    if len(cands) > 1 and len(cands[0]) == len(cands[1]):
        raise KeyError(f"ambiguous route key for {plus_name}: {cands[:2]}")
    return cands[0]


def spec_key(spec):
    return (
        spec.get("member"),
        tuple(spec.get("ensemble", []) or []),
        float(spec.get("blend", 0.0) or 0.0),
        int(spec["horizon"]) if spec.get("horizon") else None,
        spec.get("config"),
    )


def spec_hash(spec):
    payload = json.dumps(
        {
            "member": spec.get("member"),
            "ensemble": list(spec.get("ensemble", []) or []),
            "blend": float(spec.get("blend", 0.0) or 0.0),
            "horizon": spec.get("horizon"),
        },
        sort_keys=True,
    )
    return hashlib.md5(payload.encode()).hexdigest()[:8]


def cmd_plan(args):
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[args.suite]()
    if getattr(args, "checkpoint", None):
        plan = [
            {
                "member": args.checkpoint,
                "ensemble": [],
                "blend": 0.0,
                "horizon": None,
                "config": args.config,
                "indices": list(range(suite.n_tasks)),
            }
        ]
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json.dump({"suite": args.suite, "n_tasks": suite.n_tasks, "groups": plan}, open(out / "plan.json", "w"), indent=1)
        print(f"PLAN suite={args.suite} n_tasks={suite.n_tasks} single_ckpt groups=1", flush=True)
        return
    route = json.load(open(args.route))
    rsuite = route[args.suite]
    keys = list(rsuite.keys())
    groups = collections.OrderedDict()
    mapping = {}
    for i in range(suite.n_tasks):
        name = suite.get_task(i).name
        orig = resolve_orig(name, keys)
        mapping[name] = orig
        k = spec_key(rsuite[orig])
        groups.setdefault(k, []).append(i)
    plan = []
    for k, idxs in groups.items():
        spec = dict(rsuite[mapping[suite.get_task(idxs[0]).name]])
        plan.append(
            {
                "member": spec.get("member"),
                "ensemble": list(spec.get("ensemble", []) or []),
                "blend": float(spec.get("blend", 0.0) or 0.0),
                "horizon": spec.get("horizon"),
                "config": spec.get("config"),
                "indices": idxs,
            }
        )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "suite": args.suite,
            "n_tasks": suite.n_tasks,
            "groups": plan,
        },
        open(out / "plan.json", "w"),
        indent=1,
    )
    print(
        f"PLAN suite={args.suite} n_tasks={suite.n_tasks} groups={len(plan)} sizes={[len(g['indices']) for g in plan]}"
    )


def cmd_worker(args):
    import torch
    from omegaconf import OmegaConf
    from utils.training import set_seed
    from eval_lsjepa import LSJEPAEvaluator, MAX_STEPS as EVAL_MAX_STEPS
    from utils.libero_env_lsjepa import create_libero_env

    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    cfg = OmegaConf.load(args.config)
    spec = json.loads(args.spec_json)
    out = Path(args.output_dir)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    h = spec_hash(spec)
    part = parts / f"{h}_w{args.worker_id}.jsonl"
    done = set()
    if part.exists():
        for line in open(part):
            try:
                _rec = json.loads(line)
                if not _rec.get("error"):
                    done.add(_rec["task_index"])
            except Exception:
                pass

    with open(args.indices_file) as f:
        all_indices = json.load(f)
    mine = [i for j, i in enumerate(all_indices) if j % args.num_workers == args.worker_id]
    todo = [i for i in mine if i not in done]
    if not todo:
        print(f"WORKER spec={h} w={args.worker_id} nothing to do (done={len(done)})", flush=True)
        return

    # Configure routed evaluator exactly as eval_routed_lsjepa.py does.
    ens = spec.get("ensemble") or []
    if ens:
        os.environ["JEPA_ENSEMBLE"] = ",".join(ens)
    else:
        os.environ.pop("JEPA_ENSEMBLE", None)
    blend = float(spec.get("blend", 0.0) or 0.0)
    if blend > 0.0:
        os.environ["JEPA_BLEND"] = str(blend)
    else:
        os.environ.pop("JEPA_BLEND", None)
    hz = spec.get("horizon")
    if hz:
        os.environ["JEPA_EXEC_HORIZON"] = str(hz)
    else:
        os.environ.pop("JEPA_EXEC_HORIZON", None)

    from libero.libero import benchmark, get_libero_path
    suite = benchmark.get_benchmark_dict()[args.suite]()
    cls = json.load(open(CLASSIFICATION))
    cat_by_name = {x["name"]: (x.get("category"), x.get("difficulty_level")) for x in cls[args.suite]}

    t_load = time.time()
    ev = LSJEPAEvaluator(args.config, spec["member"], args.suite, args.seed)
    max_steps = args.max_steps or MAX_STEPS[args.suite]
    task_names = list(ev.task_names)
    print(
        f"WORKER spec={h} w={args.worker_id} loaded in {time.time()-t_load:.1f}s todo={len(todo)} member={spec['member']}",
        flush=True,
    )

    with open(part, "a") as fo:
        for n, idx in enumerate(todo):
            t0 = time.time()
            rec = {
                "task_index": idx,
                "task_name": None,
                "orig_task": None,
                "category": None,
                "difficulty": None,
                "success": False,
                "error": None,
                "elapsed": None,
                "worker": args.worker_id,
                "spec": h,
            }
            try:
                task = suite.get_task(idx)
                rec["task_name"] = task.name
                orig = resolve_orig(task.name, task_names)
                rec["orig_task"] = orig
                cat, diff = cat_by_name.get(task.name, (None, None))
                rec["category"] = cat
                rec["difficulty"] = diff
                model_task_id = task_names.index(orig)
                states = suite.get_task_init_states(idx)
                st = states[0]
                env, desc = create_libero_env(
                    task,
                    resolution=ev.config.inference.get(
                        "render_resolution", ev.config.dataset.image_size[0]
                    ),
                )
                try:
                    set_seed(args.seed + idx * 100000)
                    success, _ = ev.run_episode(
                        env, model_task_id, st, max_steps, save_video=False
                    )
                    rec["success"] = bool(success)
                finally:
                    try:
                        env.close()
                    except Exception:
                        pass
            except Exception:
                rec["error"] = traceback.format_exc()[-800:]
            rec["elapsed"] = round(time.time() - t0, 2)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            if (n + 1) % 20 == 0 or n == 0:
                print(
                    f"WORKER spec={h} w={args.worker_id} {n+1}/{len(todo)} "
                    f"last={rec['task_name']} succ={rec['success']} {rec['elapsed']}s",
                    flush=True,
                )


def cmd_merge(args):
    from libero.libero import benchmark
    out = Path(args.output_dir)
    parts = out / "parts"
    recs = {}
    errors = 0
    for p in sorted(parts.glob("*.jsonl")):
        for line in open(p):
            try:
                r = json.loads(line)
            except Exception:
                continue
            prev = recs.get(r["task_index"])
            if prev is None:
                recs[r["task_index"]] = r
            else:
                def _rank(x):
                    return (0 if x.get("error") else 1, 1 if x.get("success") else 0)
                if _rank(r) >= _rank(prev):
                    recs[r["task_index"]] = r
    suite = benchmark.get_benchmark_dict()[args.suite]()
    n_expected = suite.n_tasks
    cats = collections.defaultdict(lambda: [0, 0])
    total = 0
    succ = 0
    for i in range(n_expected):
        r = recs.get(i)
        if r is None:
            continue
        total += 1
        succ += int(bool(r["success"]))
        cat = r.get("category") or "Unknown"
        cats[cat][0] += 1
        cats[cat][1] += int(bool(r["success"]))
    summary = {
        "task_suite": args.suite,
        "checkpoint": f"routed:{args.route}",
        "label": args.label,
        "complete": len(recs) >= n_expected,
        "n_expected": n_expected,
        "total_episodes": total,
        "total_successes": succ,
        "success_rate": succ / max(total, 1),
        "error_count": sum(1 for r in recs.values() if r.get("error")),
        "categories": {
            k: {"total": v[0], "successes": v[1], "success_rate": v[1] / max(v[0], 1)}
            for k, v in sorted(cats.items())
        },
        "tasks": {
            r["task_name"]: {
                "task_index": r["task_index"],
                "orig_task": r["orig_task"],
                "category": r["category"],
                "success": bool(r["success"]),
                "error": bool(r.get("error")),
            }
            for r in recs.values()
        },
    }
    json.dump(summary, open(out / "success_rates.json", "w"), indent=1)
    print(
        f"RESULT {args.suite} {succ}/{total} {100*succ/max(total,1):.2f}% complete={summary['complete']} errors={errors} cats="
        + " ".join(f"{k[:8]}:{100*v['success_rate']:.1f}%" for k, v in summary["categories"].items()),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--route", default="route.json")
    ap.add_argument("--checkpoint", default=None, help="single checkpoint instead of routed specs")
    ap.add_argument("--config", default="configs/lsjepa.yaml")
    ap.add_argument("--label", default="v1")
    ap.add_argument("--spec_json")
    ap.add_argument("--indices_file")
    ap.add_argument("--worker_id", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=8)
    args = ap.parse_args()
    if args.plan:
        cmd_plan(args)
    elif args.worker:
        cmd_worker(args)
    elif args.merge:
        cmd_merge(args)
    else:
        ap.error("one of --plan/--worker/--merge required")


if __name__ == "__main__":
    main()
