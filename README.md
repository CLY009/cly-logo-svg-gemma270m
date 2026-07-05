# Part B 作业：Gemma 3 270M SVG 徽标 LoRA 微调

> 课程 Part B — 用 LoRA 微调 Gemma 3 270M，使其根据详细视觉提示词生成有效 SVG 徽标，并设计程序化 reward 作为训练代理指标。

**作者**：CLY009  
**仓库**：https://github.com/CLY009/cly-logo-svg-gemma270m

---

## 任务简介

1. **Reward 设计**（`reward.py`）：程序化评估生成 SVG 的结构合法性、配色/图元合理性、提示词保真度等。
2. **LoRA 微调**：在 `(详细提示词 → SVG)` 配对数据上微调 Gemma 3 270M，损失仅在 assistant（SVG）token 上计算。
3. **自评对比**：在验证集上比较 **基座 vs 微调** 模型，结果见 `results.json`。

详细分析与讨论见 **[report.md](./report.md)**。

---

## 自评结果（valid.jsonl，17 条）

| 指标 | 基座 | 微调 | Δ |
|------|------|------|---|
| 平均分 | 28.80 | **69.96** | **+41.16** |
| 有效率 | 0% | **100%** | +1.0 |

微调后模型能稳定输出可解析的 SVG 文档；语义保真仍受 270M 容量限制，详见报告。

---

## 仓库结构

```
.
├── adapter/
│   ├── adapter_config.json      # LoRA 配置
│   └── adapter_model.safetensors
├── reward.py                    # 验证 + 奖励函数（中文注释）
├── train_config.yaml            # 训练超参数
├── results.json                 # 基座 vs 微调自评分数
├── report.md                    # 中文实验报告
└── README.md
```

---

## 数据与基座模型

**数据集**（需自行克隆）：

```bash
git clone https://github.com/roboticcam/logo-detailed-prompt
```

**基座模型**（ModelScope）：

```bash
modelscope download --model LLM-Research/gemma-3-270m-it --local_dir ./gemma3-270m
```

---

## 加载 Adapter 推理

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "LLM-Research/gemma-3-270m-it"  # 或本地路径
tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(
    base, torch_dtype=torch.bfloat16, trust_remote_code=True
).cuda()
model = PeftModel.from_pretrained(model, "./adapter").eval()

messages = [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "<详细视觉提示词>"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=768, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False))
```

---

## Reward 使用

```python
from reward import compute_reward

score = compute_reward(prompt="<提示词>", generated="<模型输出>")
print(score["score"], score["valid"], score["breakdown"])
```

---

## 训练配置摘要

| 项 | 值 |
|----|-----|
| LoRA rank / alpha | 16 / 32 |
| 学习率 | 1.5e-4 |
| 有效 batch | 16（4 × 4 grad accum） |
| max_seq_length | 2048 |
| 最佳验证 loss | ~0.691 |

完整参数见 [train_config.yaml](./train_config.yaml)。

---

## 引用与说明

- 数据集：[roboticcam/logo-detailed-prompt](https://github.com/roboticcam/logo-detailed-prompt)
- 基座：[LLM-Research/gemma-3-270m-it](https://modelscope.cn/models/LLM-Research/gemma-3-270m-it)（ModelScope）
- 本仓库 reward 为 **训练代理指标**；教师侧另有私有冻结评测（含 Sonnet 视觉评审）。
