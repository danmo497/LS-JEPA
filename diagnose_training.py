"""Offline diagnosis for Fast MultiScale JEPA training and evaluation.

Example:
    python diagnose_training.py --run-dir /path/to/checkpoint/run --success 0.48
    python diagnose_training.py --loss-csv four_losses.csv \
        --eval-results pusht_results.txt
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
from pathlib import Path


LOSSES = (
    "short_prediction", "long_prediction", "short_action", "long_action"
)


def _finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def load_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        rows = []
        for raw in csv.DictReader(handle):
            row = {"epoch": int(raw["epoch"])}
            row.update({k: _finite(v) for k, v in raw.items() if k != "epoch"})
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def _active_values(rows, loss):
    weight = f"{loss}_weight"
    return [
        (r["epoch"], r.get(loss)) for r in rows
        if r.get(loss) is not None and (r.get(weight) or 0) > 0
    ]


def loss_stats(rows, loss):
    values = _active_values(rows, loss)
    if not values:
        return {"status": "inactive"}
    first, last = values[0][1], values[-1][1]
    improvement = (first - last) / max(abs(first), 1e-12)
    tail = values[-min(3, len(values)):]
    if len(tail) > 1:
        slope = (tail[-1][1] - tail[0][1]) / (tail[-1][0] - tail[0][0])
        tail_mean = sum(v for _, v in tail) / len(tail)
        tail_range = max(v for _, v in tail) - min(v for _, v in tail)
        volatility = tail_range / max(abs(tail_mean), 1e-12)
    else:
        slope, volatility = 0.0, 0.0
    return {
        "status": "active", "first": first, "last": last,
        "improvement": improvement, "tail_slope": slope,
        "tail_relative_slope": slope / max(abs(last), 1e-12),
        "tail_volatility": volatility,
    }


def parse_success(results_path):
    text = Path(results_path).read_text(encoding="utf-8", errors="replace")
    metric_lines = re.findall(r"metrics:\s*(\{.*?\})", text)
    candidates = []
    for line in metric_lines:
        try:
            obj = ast.literal_eval(line)
        except (ValueError, SyntaxError):
            continue
        stack = [obj]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                for key, value in item.items():
                    if "success" in str(key).lower() and _finite(value) is not None:
                        candidates.append(float(value))
                    elif isinstance(value, (dict, list, tuple)):
                        stack.append(value)
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
    return candidates[-1] if candidates else None


def diagnose(rows, success=None):
    stats = {name: loss_stats(rows, name) for name in LOSSES}
    findings = []
    latent = [r.get("latent_feature_std") for r in rows]
    latent = [v for v in latent if v is not None]
    if latent and (latent[-1] < 1e-3 or latent[-1] < 0.1 * latent[0]):
        findings.append(("critical", "疑似表征坍塌：latent feature std过低或下降超过90%。"))

    short_action = stats["short_action"]
    long_action = stats["long_action"]
    short_pred = stats["short_prediction"]
    long_pred = stats["long_prediction"]
    if short_action.get("improvement", 1) < 0.10:
        findings.append(("high", "短动作loss下降不足10%：先检查动作归一化、时序对齐和decoder梯度。"))
    if long_action.get("improvement", 1) < 0.05:
        findings.append(("high", "长动作loss几乎不下降：可能存在路径多解、frameskip过粗或长decoder未学会条件。"))
    if long_pred.get("improvement", 1) < 0.10:
        findings.append(("high", "长预测loss下降不足10%：规划跨度内的rollout尚未形成。"))
    for name, stat in stats.items():
        if stat.get("tail_relative_slope", 0) < -0.02:
            findings.append(("medium", f"{name}末三轮仍明显下降：10轮时大概率尚未收敛。"))
        if stat.get("tail_volatility", 0) > 0.30:
            findings.append(("medium", f"{name}末三轮波动超过30%：学习率或损失权重可能偏大。"))

    pred_good = (
        short_pred.get("improvement", 0) > 0.20
        and long_pred.get("improvement", 0) > 0.15
    )
    action_good = (
        short_action.get("improvement", 0) > 0.20
        and long_action.get("improvement", 0) > 0.10
    )
    if success is not None and success < 0.60 and pred_good and action_good:
        findings.append(("high", "四项训练目标均改善但成功率低于60%：优先怀疑latent距离与CEM动作排序不一致，而非单纯训练不足。"))
    if success is not None and success < 0.60 and not pred_good:
        findings.append(("high", "成功率偏低且预测目标未充分下降：世界模型/训练收敛是首要瓶颈。"))
    if not findings:
        findings.append(("low", "未发现明显训练异常；下一步应增加种子并检查规划预算敏感性。"))
    return stats, findings


def write_report(path, rows, stats, findings, success, run_status="completed"):
    lines = ["# Fast MultiScale JEPA 训练后诊断", ""]
    lines.append(f"- 运行状态：{run_status}")
    lines.append(f"- 已记录轮数：{rows[-1]['epoch']}")
    lines.append(f"- 评估成功率：{'未提供' if success is None else f'{100*success:.1f}%'}")
    lines.extend(["", "## 四项损失", "", "| 损失 | 初值 | 末值 | 下降率 | 末段相对斜率 |", "|---|---:|---:|---:|---:|"])
    for name in LOSSES:
        s = stats[name]
        if s.get("status") != "active":
            lines.append(f"| {name} | 未启用 | - | - | - |")
        else:
            lines.append(
                f"| {name} | {s['first']:.6g} | {s['last']:.6g} | "
                f"{100*s['improvement']:.1f}% | {100*s['tail_relative_slope']:.1f}%/epoch |"
            )
    lines.extend(["", "## 诊断结论", ""])
    for severity, message in findings:
        lines.append(f"- [{severity.upper()}] {message}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_plot(path, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, name in zip(axes.flat, LOSSES):
        points = _active_values(rows, name)
        ax.plot([x for x, _ in points], [y for _, y in points], marker="o")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Raw loss")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--loss-csv", type=Path)
    parser.add_argument("--eval-results", type=Path)
    parser.add_argument("--success", type=float, help="Success rate in [0,1] or [0,100].")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    loss_csv = args.loss_csv or (args.run_dir / "loss_curves/four_losses.csv" if args.run_dir else None)
    if loss_csv is None:
        parser.error("Provide --run-dir or --loss-csv")
    success = args.success
    if success is not None and success > 1:
        success /= 100.0
    if success is None and args.eval_results:
        success = parse_success(args.eval_results)
    rows = load_rows(loss_csv)
    stats, findings = diagnose(rows, success)
    output_dir = args.output_dir or loss_csv.parent / "diagnosis"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_report(output_dir / "diagnosis.md", rows, stats, findings, success)
    make_plot(output_dir / "diagnosis.png", rows)
    payload = {"success": success, "stats": stats, "findings": findings}
    (output_dir / "diagnosis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Diagnosis written to: {output_dir}")
    for severity, message in findings:
        print(f"[{severity.upper()}] {message}")


if __name__ == "__main__":
    main()
