# A100 定向补测包

本轮仅离线检查。运行环境沿用已有 A100-SXM4-80GB 档案的 Python 3.12、PyTorch 2.13.0+cu132、NumPy、Transformers、Accelerate 和 safetensors。优先恢复原采集环境，使用包含独立 experts、q_norm 和可按层读取 KV 的原 Qwen3Moe 实现。模型权重与原始 prompt 不随包复制。fixtures.json 列出模型提交号、配置摘要、请求 ID、预期生成序列和路由来源。只读取本地文件。

## 无 GPU 检查

在本目录运行以下命令，最后一条使用已解包的原 evaluation_manifest.jsonl。

```bash
python micro.py
python micro.py --set holdout
python reference.py --manifest "$EVAL_MANIFEST"
```

## 未来单独获准后运行

```bash
python micro.py --execute --out target.jsonl
python micro.py --execute --set holdout --out independent.jsonl
python reference.py --mode steady --manifest "$EVAL_MANIFEST" --checkpoint "$LOCAL_WEIGHTS" --out steady.jsonl
python reference.py --mode sample --manifest "$EVAL_MANIFEST" --checkpoint "$LOCAL_WEIGHTS" --out small.pt
```

可用 --operator ColdInputCast 等单类筛选。输出要求新路径。记录驱动、框架包版本、GPU UUID、频率、温度和独占状态。微测先做精度和 stride 检查，预热 20 次，再记录 100 次事件与同步墙钟，保留原始对、P50/P95 和峰值增量。留出点独立保存，拟合前锁定，不参与调参。每个键的时延只覆盖本算子，勿把相邻 Gather、RoPE、KVExport、通信或 Scatter 重计。

- 派发使用真实第 0 层 Top-8，按 expert、slot、token 压缩非零位置，验证正反置换。每键只有首个代表 batch 的样本，不能推断全部稀疏形态。留出键使用合成选择。
- 位置取真实首步或 Prefill 区间，基数 1000000，按批广播。冷组使用清单中的真实 M 和合成 BF16 值。Router 的两个方向分测。
- KV 输出为每 32 个 token 每头一页，K 连续，V 每 16 个 token 转置。QKV 按请求生成一个 10240 B 包。检查阶段做逆布局对照。
- 稳态每个代表批两轮预热、十轮正式，16 次前向，贪心固定长度，记录 CUDA 与同步墙钟，逐 token 比对。独立小样本只运行 K1-00 第一次 Prefill 和一步 Decode，截取第 0 层一个实际冷专家输入、权重与参考输出，以及旋转后 Q、缓存 K/V、O 投影前结果。保存在本地，供后续 PU 对照，不含真实 PIM 硬件测量。钩子不参与计时。
- GPU 路径尚未经本轮 CUDA 环境验证。若框架接口、序列或配置不匹配，应记录失败并检查环境。无需重采画像或整套评估。
