from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from config import build_config
from device import Backend, add_backend_arg, bench_meta_note

_STAGE_STEMS = (
    ("kernel", "kernel_results"),
    ("e2e", "e2e_results"),
    ("phase2", "phase2_pp_ep_results"),
    ("phase3", "phase3_fsdp_results"),
    ("phase4", "phase4_moe_results"),
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _discover_card_counts(output_dir: Path) -> list[int]:
    found: set[int] = set()
    for p in output_dir.glob("kernel_results_*c.json"):
        m = re.fullmatch(r"kernel_results_(\d+)c\.json", p.name)
        if m:
            found.add(int(m.group(1)))
    plain = output_dir / "kernel_results.json"
    if plain.exists():
        k = _load_json(plain)
        if k.get("cards") is not None:
            found.add(int(k["cards"]))
    return sorted(found)


def _resolve_stage_path(output_dir: Path, stem: str, cards: int) -> Path | None:
    suffixed = output_dir / f"{stem}_{cards}c.json"
    if suffixed.exists():
        return suffixed
    plain = output_dir / f"{stem}.json"
    if not plain.exists():
        return None
    data = _load_json(plain)
    if stem.startswith("kernel") or stem.startswith("phase"):
        if int(data.get("cards", -1)) == cards:
            return plain
        return None
    # e2e：无 cards 字段，默认 json 视为当前机器最近一次（通常等于最大卡数配置）
    if not list(output_dir.glob(f"{stem}_*c.json")):
        return plain
    discovered = _discover_card_counts(output_dir)
    if discovered and cards == discovered[-1]:
        return plain
    return None


def _count_workload_from_sections(*sections: dict[str, Any]) -> tuple[int, float]:
    command_count = 0
    total_elapsed = 0.0
    for data in sections:
        if not data:
            continue
        for case in data.get("cases") or []:
            if case.get("command"):
                command_count += 1
            total_elapsed += float(case.get("duration_s") or 0.0)
    return command_count, total_elapsed


def _e2e_tokens_note(e2e_data: dict[str, Any]) -> str | None:
    es = e2e_data.get("summary") or {}
    if es.get("best_tokens_per_s") is not None:
        return None
    cases = e2e_data.get("cases") or []
    if not cases:
        return None
    if all((c.get("note") or "").lower().startswith("skipped") for c in cases):
        return "SKIP"
    if any(not c.get("ok") for c in cases if not (c.get("note") or "").lower().startswith("skipped")):
        return "FAIL"
    return None


def _refresh_multi_card_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从各卡数 e2e 结果文件刷新 tokens/s，避免 results.json 里矩阵数据过期。"""
    refreshed: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        e2e_path = (item.get("artifacts") or {}).get("e2e")
        if e2e_path:
            e2e = _load_json(Path(e2e_path))
            es = e2e.get("summary") or {}
            item["e2e_best_tokens_per_s"] = es.get("best_tokens_per_s")
            item["e2e_tokens_note"] = _e2e_tokens_note(e2e)
        refreshed.append(item)
    return refreshed


def _build_multi_card_row(
    output_dir: Path,
    cards: int,
) -> dict[str, Any] | None:
    paths: dict[str, Path | None] = {}
    sections: dict[str, dict[str, Any]] = {}
    for key, stem in _STAGE_STEMS:
        paths[key] = _resolve_stage_path(output_dir, stem, cards)
        sections[key] = _load_json(paths[key]) if paths[key] else {}

    if not sections["kernel"].get("cases"):
        return None

    ks = sections["kernel"].get("summary") or {}
    es = sections["e2e"].get("summary") or {}
    p2s = sections["phase2"].get("summary") or {}
    p3s = sections["phase3"].get("summary") or {}
    p4s = sections["phase4"].get("summary") or {}
    _, elapsed = _count_workload_from_sections(*sections.values())

    return {
        "cards": cards,
        "kernel_passed": ks.get("passed", 0),
        "kernel_total": ks.get("total", 0),
        "e2e_best_tokens_per_s": es.get("best_tokens_per_s"),
        "e2e_tokens_note": _e2e_tokens_note(sections["e2e"]),
        "phase2_passed": p2s.get("passed", 0),
        "phase2_total": p2s.get("total", 0),
        "phase3_passed": p3s.get("passed", 0),
        "phase3_total": p3s.get("total", 0),
        "phase4_passed": p4s.get("passed", 0),
        "phase4_total": p4s.get("total", 0),
        "phase4_nan_total": p4s.get("nan_total", 0.0),
        "elapsed_s": round(elapsed, 3),
        "artifacts": {k: str(p) for k, p in paths.items() if p},
    }


def _ensure_multi_card(
    output_dir: Path,
    multi_card_data: dict[str, Any],
    kernel_data: dict[str, Any],
    e2e_data: dict[str, Any],
    phase2_data: dict[str, Any],
    phase3_data: dict[str, Any],
    phase4_data: dict[str, Any],
    backend: str,
) -> dict[str, Any]:
    if multi_card_data.get("rows"):
        rows = _refresh_multi_card_rows(multi_card_data["rows"])
        multi_card_data["rows"] = rows
        multi_card_data["cards_list"] = [r["cards"] for r in rows]
        wl = multi_card_data.get("workload") or {}
        notes = str(wl.get("notes") or "")
        if not wl or "自动汇总" in notes or "补全" in notes:
            multi_card_data["workload"] = {
                "command_count": len(rows) * 5,
                "suite_count": len(rows),
                "total_elapsed_s": round(
                    sum(float(r.get("elapsed_s") or 0.0) for r in rows), 3
                ),
                "notes": notes or "由 multi_card_results 行数据汇总 workload",
            }
        return multi_card_data

    card_list = _discover_card_counts(output_dir)
    if not card_list and kernel_data.get("cards"):
        card_list = [int(kernel_data["cards"])]

    rows: list[dict[str, Any]] = []
    for cards in card_list:
        row = _build_multi_card_row(output_dir, cards)
        if row:
            rows.append(row)

    if not rows and kernel_data.get("cases"):
        cmd, elapsed = _count_workload_from_sections(
            kernel_data, e2e_data, phase2_data, phase3_data, phase4_data
        )
        cards = int(kernel_data.get("cards") or 0)
        ks = kernel_data.get("summary") or {}
        es = e2e_data.get("summary") or {}
        p2s = phase2_data.get("summary") or {}
        p3s = phase3_data.get("summary") or {}
        p4s = phase4_data.get("summary") or {}
        rows.append(
            {
                "cards": cards,
                "kernel_passed": ks.get("passed", 0),
                "kernel_total": ks.get("total", 0),
                "e2e_best_tokens_per_s": es.get("best_tokens_per_s"),
                "phase2_passed": p2s.get("passed", 0),
                "phase2_total": p2s.get("total", 0),
                "phase3_passed": p3s.get("passed", 0),
                "phase3_total": p3s.get("total", 0),
                "phase4_passed": p4s.get("passed", 0),
                "phase4_total": p4s.get("total", 0),
                "phase4_nan_total": p4s.get("nan_total", 0.0),
                "elapsed_s": round(elapsed, 3),
                "artifacts": {},
            }
        )

    rows = _refresh_multi_card_rows(rows)
    return {
        "kind": "multi_card",
        "backend": backend,
        "timestamp": int(time.time()),
        "cards_list": [r["cards"] for r in rows],
        "rows": rows,
        "workload": {
            "command_count": len(rows) * 5,
            "suite_count": len(rows),
            "total_elapsed_s": round(sum(float(r.get("elapsed_s") or 0.0) for r in rows), 3),
            "notes": "由分项测试结果自动汇总（每张卡数含 kernel+e2e+phase2/3/4 共 5 组；未跑 run_multi_card_bench.py 时生成）",
        },
    }

def _phase_status_kernel_e2e(kernel: dict[str, Any], e2e: dict[str, Any]) -> str:
    ks = (kernel or {}).get("summary") or {}
    es = (e2e or {}).get("summary") or {}
    if ks.get("total", 0) and ks.get("failed", 0) == 0 and es.get("total", 0) and es.get("failed", 0) == 0:
        return "done"
    if ks.get("total", 0) or es.get("total", 0):
        return "in_progress"
    return "planned"

def _phase_status_from_summary(section: dict[str, Any]) -> str:
    if not section:
        return "planned"
    s = section.get("summary") or {}
    if s.get("total", 0) and s.get("failed", 0) == 0:
        return "done"
    if s.get("total", 0):
        return "in_progress"
    return "planned"

def _safe_ratio(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return num / den

def _build_default_targets() -> dict[str, dict[str, Any]]:
    return {
        "kernel_pass_rate": {
            "target": 1.0,
            "operator": ">=",
            "unit": "%",
            "fmt": "percent",
            "source": "工程验收标准（基础通信用例应全部通过）",
        },
        "e2e_best_tokens": {
            "target": 150.0,
            "operator": ">=",
            "unit": "tokens/s",
            "fmt": "float2",
            "source": "阶段性性能目标（4卡 TP 可用吞吐下限）",
        },
        "phase2_pass_rate": {
            "target": 1.0,
            "operator": ">=",
            "unit": "%",
            "fmt": "percent",
            "source": "阶段验收标准（PP/EP 用例应全部通过）",
        },
        "phase3_pass_rate": {
            "target": 1.0,
            "operator": ">=",
            "unit": "%",
            "fmt": "percent",
            "source": "阶段验收标准（FSDP smoke 用例应通过）",
        },
        "phase4_nan_total": {
            "target": 0.0,
            "operator": "==",
            "unit": "count",
            "fmt": "int",
            "source": "稳定性标准（压测过程不应出现 NaN/Inf）",
        },
        "phase4_duration": {
            "target": 60.0,
            "operator": "<=",
            "unit": "s",
            "fmt": "float3",
            "source": "答辩演示约束（单次压测建议 1 分钟内）",
        },
    }

def _load_targets(path: Path) -> dict[str, dict[str, Any]]:
    defaults = _build_default_targets()
    if not path.exists():
        return defaults
    try:
        user_data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return defaults
    if not isinstance(user_data, dict):
        return defaults
    merged = dict(defaults)
    for metric_id, cfg in user_data.items():
        if metric_id in merged and isinstance(cfg, dict):
            merged[metric_id] = {**merged[metric_id], **cfg}
    return merged


def _phase_goals(profile) -> list[dict[str, Any]]:
    chip = profile.label
    data_prefix = (
        "dashboard/data/moore"
        if profile.backend == Backend.MOORE
        else "dashboard/data"
    )
    return [
        {
            "id": "phase1",
            "title": "阶段1：TP 通信正确性 + vLLM TP e2e",
            "goals": [
                f"验证 InfiniCCL 在{chip}上的 all_reduce / p2p / all_gatherv 正确性与稳定性",
                "验证 vLLM Tensor Parallel (TP=2/4/8) 在 InfiniCCL 通信接管下可端到端推理",
            ],
            "checks": [
                "Kernel：pytest 用例全部 PASS（fp32 allreduce / fp16 p2p / fp16 all_gatherv）",
                "E2E：tp=2/4 生成成功，记录 tokens/s",
            ],
            "artifacts": [
                f"{data_prefix}/kernel_results.json",
                f"{data_prefix}/e2e_results.json",
                f"{data_prefix}/results.json",
            ],
        },
        {
            "id": "phase2",
            "title": "阶段2：PP（Pipeline Parallel）与 EP（Expert Parallel）流程验证",
            "goals": [
                "补齐并行维度：从 TP 扩展到 PP/EP 组合场景",
                "验证通信拓扑切换与调度不会引入死锁/错数据",
            ],
            "checks": [
                "PP：流水模拟不 hang",
                "EP：all_gatherv + all_reduce 路由模拟正确",
            ],
            "metrics": [
                "阶段间通信耗时（可选）",
                "EP 路由通信耗时（可选）",
            ],
            "artifacts": [f"{data_prefix}/phase2_pp_ep_results.json"],
        },
        {
            "id": "phase3",
            "title": "阶段3：FSDP 训练路径验证（参数分片）",
            "goals": [
                "验证参数分片/聚合训练路径可跑通（至少 smoke test）",
                "确认关键 collective 在训练环节稳定",
            ],
            "checks": [
                "最小训练 step 跑通（不崩溃、数值有限）",
            ],
            "artifacts": [f"{data_prefix}/phase3_fsdp_results.json"],
        },
        {
            "id": "phase4",
            "title": "阶段4：MoE 模型通信稳定性压测",
            "goals": [
                "在更复杂通信模式下进行稳定性验证",
                "覆盖变长 all_gatherv 与高并发 all_reduce",
            ],
            "checks": [
                "长时间运行不 hang、无 NaN/Inf",
            ],
            "artifacts": [f"{data_prefix}/phase4_moe_results.json"],
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge kernel/e2e json into dashboard results")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    profile = cfg.profile

    parser.add_argument("--kernel", type=str, default=str(cfg.output_dir / "kernel_results.json"))
    parser.add_argument("--e2e", type=str, default=str(cfg.output_dir / "e2e_results.json"))
    parser.add_argument("--phase2", type=str, default=str(cfg.output_dir / "phase2_pp_ep_results.json"))
    parser.add_argument("--phase3", type=str, default=str(cfg.output_dir / "phase3_fsdp_results.json"))
    parser.add_argument("--phase4", type=str, default=str(cfg.output_dir / "phase4_moe_results.json"))
    parser.add_argument("--multi-card", type=str, default=str(cfg.output_dir / "multi_card_results.json"))
    parser.add_argument("--author", type=str, default="本科毕设中期答辩")
    parser.add_argument("--project", type=str, default="面向国产芯片的vLLM统一通信库设计与实现")
    parser.add_argument("--output", type=str, default=str(cfg.output_dir / "results.json"))
    args = parser.parse_args()

    kernel_data = _load_json(Path(args.kernel))
    e2e_data = _load_json(Path(args.e2e))
    phase2_data = _load_json(Path(args.phase2))
    phase3_data = _load_json(Path(args.phase3))
    phase4_data = _load_json(Path(args.phase4))
    multi_card_path = Path(args.multi_card)
    multi_card_raw = _load_json(multi_card_path)
    multi_card_data = _ensure_multi_card(
        cfg.output_dir,
        multi_card_raw,
        kernel_data,
        e2e_data,
        phase2_data,
        phase3_data,
        phase4_data,
        profile.backend.value,
    )
    if multi_card_data.get("rows"):
        multi_card_path.parent.mkdir(parents=True, exist_ok=True)
        multi_card_path.write_text(
            json.dumps(multi_card_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if not multi_card_raw.get("rows"):
            print(f"[dashboard-data] synthesized multi-card: {multi_card_path}")
        else:
            print(f"[dashboard-data] refreshed multi-card e2e metrics: {multi_card_path}")

    stage1_status = _phase_status_kernel_e2e(kernel_data, e2e_data)
    stage2_status = _phase_status_from_summary(phase2_data)
    stage3_status = _phase_status_from_summary(phase3_data)
    stage4_status = _phase_status_from_summary(phase4_data)
    ks = (kernel_data or {}).get("summary") or {}
    es = (e2e_data or {}).get("summary") or {}
    p2s = (phase2_data or {}).get("summary") or {}
    p3s = (phase3_data or {}).get("summary") or {}
    p4s = (phase4_data or {}).get("summary") or {}
    phase2_cases = (phase2_data or {}).get("cases") or []
    phase3_cases = (phase3_data or {}).get("cases") or []
    phase4_cases = (phase4_data or {}).get("cases") or []

    kernel_pass_rate = _safe_ratio(float(ks.get("passed", 0)), float(ks.get("total", 0)))
    phase2_pass_rate = _safe_ratio(float(p2s.get("passed", 0)), float(p2s.get("total", 0)))
    phase3_pass_rate = _safe_ratio(float(p3s.get("passed", 0)), float(p3s.get("total", 0)))
    phase4_pass_rate = _safe_ratio(float(p4s.get("passed", 0)), float(p4s.get("total", 0)))

    phase2_duration = sum(float(x.get("duration_s", 0.0) or 0.0) for x in phase2_cases) if phase2_cases else None
    phase3_duration = sum(float(x.get("duration_s", 0.0) or 0.0) for x in phase3_cases) if phase3_cases else None
    phase4_duration = sum(float(x.get("duration_s", 0.0) or 0.0) for x in phase4_cases) if phase4_cases else None
    phase4_nan_total = p4s.get("nan_total", 0.0) if p4s else None
    e2e_cases = (e2e_data or {}).get("cases") or []
    tp4_case = next((x for x in e2e_cases if int(x.get("tp_size", -1)) == 4), None)
    e2e_tp4_tokens = None if tp4_case is None else tp4_case.get("tokens_per_s")
    targets = _load_targets(cfg.output_dir / "benchmark_targets.json")
    cards = int(kernel_data.get("cards") or phase2_data.get("cards") or 4)

    phase_defs = _phase_goals(profile)
    phase_statuses = [stage1_status, stage2_status, stage3_status, stage4_status]
    phases_out = []
    for i, pdef in enumerate(phase_defs):
        phases_out.append({**pdef, "status": phase_statuses[i]})

    payload = {
        "meta": {
            "project": args.project,
            "author": args.author,
            "generated_at": int(time.time()),
            "backend": profile.backend.value,
            "chip": profile.chip_name,
            "platform_label": profile.label,
            "hardware_note": bench_meta_note(profile, cards),
        },
        "kernel": kernel_data,
        "e2e": e2e_data,
        "phase2": phase2_data,
        "phase3": phase3_data,
        "phase4": phase4_data,
        "multi_card": multi_card_data,
        "benchmarks": [
            {
                "id": "kernel_pass_rate",
                "name": "Kernel 用例通过率",
                "target": targets["kernel_pass_rate"]["target"],
                "actual": kernel_pass_rate,
                "unit": targets["kernel_pass_rate"]["unit"],
                "fmt": targets["kernel_pass_rate"]["fmt"],
                "operator": targets["kernel_pass_rate"]["operator"],
                "explanation": "目标是基础通信用例全通过",
                "source": targets["kernel_pass_rate"]["source"],
            },
            {
                "id": "e2e_best_tokens",
                "name": "E2E 最佳 tokens/s（TP=4）",
                "target": targets["e2e_best_tokens"]["target"],
                "actual": e2e_tp4_tokens if e2e_tp4_tokens is not None else es.get("best_tokens_per_s"),
                "unit": targets["e2e_best_tokens"]["unit"],
                "fmt": targets["e2e_best_tokens"]["fmt"],
                "operator": targets["e2e_best_tokens"]["operator"],
                "explanation": "优先统计 TP=4 实测吞吐；若缺失则回退到本轮最佳吞吐",
                "source": targets["e2e_best_tokens"]["source"],
            },
            {
                "id": "phase2_pass_rate",
                "name": "阶段2（PP/EP）通过率",
                "target": targets["phase2_pass_rate"]["target"],
                "actual": phase2_pass_rate,
                "unit": targets["phase2_pass_rate"]["unit"],
                "fmt": targets["phase2_pass_rate"]["fmt"],
                "operator": targets["phase2_pass_rate"]["operator"],
                "explanation": "PP/EP 两类流程均应通过",
                "source": targets["phase2_pass_rate"]["source"],
            },
            {
                "id": "phase3_pass_rate",
                "name": "阶段3（FSDP smoke）通过率",
                "target": targets["phase3_pass_rate"]["target"],
                "actual": phase3_pass_rate,
                "unit": targets["phase3_pass_rate"]["unit"],
                "fmt": targets["phase3_pass_rate"]["fmt"],
                "operator": targets["phase3_pass_rate"]["operator"],
                "explanation": "FSDP 路径 smoke 用例应通过",
                "source": targets["phase3_pass_rate"]["source"],
            },
            {
                "id": "phase4_nan_total",
                "name": "阶段4 NaN/Inf 异常计数",
                "target": targets["phase4_nan_total"]["target"],
                "actual": phase4_nan_total,
                "unit": targets["phase4_nan_total"]["unit"],
                "fmt": targets["phase4_nan_total"]["fmt"],
                "operator": targets["phase4_nan_total"]["operator"],
                "explanation": "压测稳定性目标：异常计数为 0",
                "source": targets["phase4_nan_total"]["source"],
            },
            {
                "id": "phase4_duration",
                "name": "阶段4 压测总耗时",
                "target": targets["phase4_duration"]["target"],
                "actual": phase4_duration,
                "unit": targets["phase4_duration"]["unit"],
                "fmt": targets["phase4_duration"]["fmt"],
                "operator": targets["phase4_duration"]["operator"],
                "explanation": "控制在答辩现场可复现实验时长内",
                "source": targets["phase4_duration"]["source"],
            },
        ],
        "phases": phases_out,
        "roadmap": [
            "阶段1: TP通信正确性验证 (all_reduce/all_gatherv/p2p)",
            "阶段2: PP 与 EP 流程验证",
            "阶段3: FSDP 训练路径验证",
            "阶段4: MOE 模型通信稳定性压测",
        ],
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dashboard-data] wrote: {out}")


if __name__ == "__main__":
    main()
