import os
import multiprocessing as mp

# =================================================================
# 核心修复 1: 必须在所有 vLLM/Torch 导入之前强制设置模式
# =================================================================
try:
    # 强制 vLLM 内部执行器也使用 spawn
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    # 减少 CPU 并行争抢，提升稳定性
    os.environ["OMP_NUM_THREADS"] = "1"
    
    mp.set_start_method('spawn', force=True)
    print("✅ [MUSA 必备] 已强制切换多进程模式为 spawn")
except RuntimeError:
    pass

import argparse
# 注意：infiniccl 的导入建议放在这里，确保它不会在 spawn 之前提前初始化显卡
import infiniccl 
from vllm import LLM, SamplingParams

# Sample prompts.
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

def parse_args():
    parser = argparse.ArgumentParser(description="Simple vLLM e2e test for MUSA/InfiniCCL")
    parser.add_argument("--model", type=str, default="/root/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B")
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--enforce-eager", action="store_true", default=True)
    parser.add_argument(
        "--dist-backend",
        type=str,
        default="mp",
        help="distributed executor backend for vLLM (e.g. mp).",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=args.max_tokens)

    llm_kwargs = dict(
        model=args.model,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        tensor_parallel_size=args.tp_size,
        dtype=args.dtype,
        distributed_executor_backend=args.dist_backend,
        # MUSA + InfiniCCL：关闭 vLLM 自定义 AR，走 GroupCoordinator 劫持路径
        disable_custom_all_reduce=True,
        # 避免 V1 异步调度在 mp 后端下触发 shm_broadcast 长时间阻塞
        async_scheduling=False,
    )

    print(f"🚀 正在启动双卡 S5000 推理，模型路径: {args.model}")
    
    try:
        # 在 MUSA 环境下，初始化 LLM 引擎
        llm = LLM(**llm_kwargs)
    except TypeError:
        for key in ("distributed_executor_backend", "disable_custom_all_reduce", "async_scheduling"):
            llm_kwargs.pop(key, None)
        llm = LLM(**llm_kwargs)

    # 生成文本
    outputs = llm.generate(prompts, sampling_params)

    # 打印结果
    print("\nGenerated Outputs:\n" + "-" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)

if __name__ == "__main__":
    # =================================================================
    # 核心修复 2: 必须在 if __name__ == "__main__" 块里运行，防止 spawn 递归
    # =================================================================
    main()