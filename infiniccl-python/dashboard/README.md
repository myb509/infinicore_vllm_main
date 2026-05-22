# 答辩展示页面

## 1) 准备数据

先跑 benchmark 脚本，生成：

- `dashboard/data/results.json`

如果只是预览页面样式，可以先复制样例数据：

```bash
cp dashboard/data/results.sample.json dashboard/data/results.json
```

## 2) 启动页面

```bash
cd infiniccl-python/dashboard
/root/miniconda3/envs/vllm/bin/python serve.py --port 8099
```

浏览器打开：

- `http://127.0.0.1:8099/index.html`

## 3) 展示建议

- 第一屏看总体指标（卡数、kernel通过率、best tokens/s）。
- 第二屏看 kernel 表格（证明通信正确性与稳定性）。
- 第三屏看 e2e TP 对比（证明扩卡收益）。
- 最后一屏讲 roadmap（TP -> PP/EP -> FSDP -> MOE）。
