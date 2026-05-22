# InfiniCCL Benchmark（昇腾 NPU / 摩尔 MUSA）

通过 `--backend ascend|moore`（或环境变量 `INFINICCL_BENCH_BACKEND`）切换平台；`auto` 按当前机器自动探测。

| 平台 | 数据目录 | 看板 |
|------|----------|------|
| 昇腾 | `dashboard/data/` | `dashboard/index.html` |
| 摩尔 | `dashboard/data/moore/` | `dashboard/moore/index.html` |

摩尔与昇腾使用**同一套**测试矩阵（`run_multi_card_bench.py`）：

| 阶段 | 内容 |
|------|------|
| Kernel | all_reduce(fp32) / p2p(fp16) / all_gatherv(fp16) |
| E2E | vLLM TP=1/2/4/8 + InfiniCCL 接管 |
| Phase2 | PP 流水 + EP 路由（all_gatherv + all_reduce） |
| Phase3 | FSDP smoke（all_gather + all_reduce 切片） |
| Phase4 | MoE 压测（变长 all_gatherv + NaN 检测） |

```bash
cd benchmark
# 全量 1/2/4/8 卡（与昇腾答辩一致）
python3 run_full_suite.py --backend moore --cards-list 1,2,4,8
python3 run_full_suite.py --backend ascend --cards-list 1,2,4,8

# 统一看板（页内切换昇腾 / 摩尔）
cd ../dashboard
python3 serve.py --port 8099
# 浏览器 http://127.0.0.1:8099/index.html ，顶部选择芯片平台
```

# Ascend 中期答辩测试脚本（历史标题）

这个目录按你师兄建议拆分了两类测试：

- `kernel`：通信算子层（allreduce / p2p / all_gatherv），尽量排除计算影响；
- `e2e`：vLLM 端到端推理测试，按 TP=1/2/4/8 对比。

## 1. 只看命令（不执行）

```bash
cd infiniccl-python/benchmark
/root/miniconda3/envs/vllm/bin/python run_kernel_bench.py --cards 4 --dry-run
/root/miniconda3/envs/vllm/bin/python run_e2e_vllm_bench.py --tp-list 1,2,4,8 --dry-run
```

## 2. 实际执行（你当前 4 卡）

```bash
cd infiniccl-python/benchmark
/root/miniconda3/envs/vllm/bin/python run_kernel_bench.py --cards 4
/root/miniconda3/envs/vllm/bin/python run_e2e_vllm_bench.py --tp-list 1,2,4
/root/miniconda3/envs/vllm/bin/python build_dashboard_data.py
```

生成文件：

- `../dashboard/data/kernel_results.json`
- `../dashboard/data/e2e_results.json`
- `../dashboard/data/results.json`

## 3. 一键跑

```bash
cd infiniccl-python/benchmark
/root/miniconda3/envs/vllm/bin/python run_all.py --cards 4 --tp-list 1,2,4
```

## 备注

- 你后续上更多卡时，只需要把 `--cards` 或 `--tp-list` 加上 `8`。
- `run_e2e_vllm_bench.py` 里默认执行 `example/test_vllm.py`，你后续可以替换为自己的 vLLM benchmark 命令。
