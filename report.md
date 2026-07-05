# Part B 实验报告：Gemma 3 270M SVG 徽标 LoRA 微调

**作者**：CLY009  
**邮箱**：2241452591@qq.com

## 1. 任务概述

本作业在 **详细视觉提示词 → SVG 徽标** 数据集上，完成两件事：

1. 设计程序化 **reward 函数**（训练代理指标）；
2. 用 **LoRA** 微调 Gemma 3 270M，比较 **基座 vs 微调** 在验证集上的表现。

评分关注：相对基座的提升、reward 设计质量、分析深度——**不要求**达到 Sonnet 或更大模型的水平。

---

## 2. Reward 设计（`reward.py`）

### 2.1 设计思路

将「好徽标」拆成 **可自动检查** 的维度，加权求和得到 0–100 分（权重总和 100）。

| 维度 | 权重 | 理由 |
|------|------|------|
| `extract_svg` | 8 | 必须从输出中提取 `<svg>…</svg>`，拒绝纯文本或 markdown |
| `valid_xml` | 12 | 合法 XML 才能被浏览器渲染 |
| `tag_balance` | 8 | `<g>`/`<svg>` 须闭合，否则整图失败 |
| `safe_tags` | 6 | 禁止 `<script>`、`<image>` 等 |
| `color_match` | 10 | 提示词中的 hex / 颜色词应出现在 fill/stroke |
| `shape_hints` | 8 | 提示词提到的 circle/badge/leaf 等应对应图元 |
| `coordinates` | 6 | 坐标落在 256×256 画布附近 |
| `non_degenerate` | 8 | 拒绝空输出、重复字符崩溃 |
| `viewbox` / `shape_count` / `palette` 等 | 其余 | 与数据集规范一致 |

### 2.2 相对基线的扩展

- **提示词保真度代理**：hex 颜色匹配、形状关键词、词汇重叠；
- **截断 SVG 修复**：270M 模型常因 `max_tokens` 截断而缺少 `</svg>`，对未闭合标签做栈式补全后再解析——衡量「可修复的有效输出」；
- **软有效性判定**：XML 可解析、viewBox 正确且图元 ≥2 时记为 valid。

### 2.3 Goodhart 风险

- 补全截断 SVG、颜色词表近似匹配可能让代理分数高于视觉质量；
- 关键词匹配无法理解语义（如「成长」→ 嫩芽形状）；
- 教师冻结指标含 Sonnet 视觉评审，可能与代理分数排序不一致。

---

## 3. 训练配置（`train_config.yaml`）

| 超参数 | 取值 | 说明 |
|--------|------|------|
| 基座模型 | `LLM-Research/gemma-3-270m-it` | ModelScope 下载 |
| LoRA rank / alpha | 16 / 32 | 可训参数约 1.4% |
| 学习率 | 1.5e-4 | 小数据保守设置 |
| batch × grad_accum | 4 × 4 = 16 | 有效 batch |
| max_seq_length | 2048 | 覆盖最长样本 |
| epochs | 12（早停 patience=4） | 验证 loss 驱动 |
| 损失掩码 | 仅 assistant（SVG）token | chat SFT 规范 |

**数据**：训练 201 条（219 中 18 条超长跳过）；验证 16 条用于 loss，自评用完整 `valid.jsonl` 17 条。

**环境**：NVIDIA A800 80GB；最佳验证 loss **0.691**（初始 ~1.11）。

---

## 4. 自评结果（`results.json`）

解码：`max_new_tokens=768`，`do_sample=False`（贪婪解码）。

### 4.1 汇总

| 模型 | 平均分 | 有效率 (valid_rate) | 中位数 |
|------|--------|---------------------|--------|
| **基座** | **28.80** | **0.0%** (0/17) | 31.80 |
| **微调** | **69.96** | **100%** (17/17) | 69.48 |
| **Δ（微调−基座）** | **+41.16** | **+1.0** | +37.68 |

### 4.2 现象解读

**基座模型**

- 几乎不输出合法 SVG：常见 markdown 代码块 + 空 `<svg/>` 或错误 xmlns；
- valid_rate = 0%，平均 ~29 分（结构分零碎拿到）。

**微调模型**

- **格式显著改善**：直接输出标准 SVG 前缀、`<defs>` 渐变、`<circle>`/`<path>` 等；
- **17/17 全部 valid**（经截断补全后可解析）；
- 平均分 ~70，接近 Sonnet 参考 SVG 的 reward（~69–74），但 **语义常偏离**（如要求「交叉剑」却生成粉色抽象曲线）；
- 配色 **部分对齐**（如 `#E8ECEF`、`#2D2A26` 出现在 stroke/fill）。

**结论**：微调带来 **有效性 Δ +41.16** 和 **valid_rate 0→100%** 的实质提升；保真度有进步但受 270M 容量限制，视觉语义仍弱于 Sonnet——符合作业预期。

---

## 5. 示例对比（验证集前 5 条）

### 示例 A：奶油色圆角徽章 + 交叉剑

| | 基座 | 微调 | Sonnet 参考 |
|---|------|------|-------------|
| reward | 32.2 | **70.4** | 71.8 |
| 输出 | 空 svg，错误 xmlns | cream 渐变圆 + path 图元 | 精细路径 |

### 示例 B：灰蓝圆形徽章 + 堆叠石头

| | 基座 | 微调 |
|---|------|------|
| reward | 31.8 | **71.8** |
| 输出 | 空壳 svg | 多层同心圆 + `#E8ECEF` stroke |

### 示例 C：琥珀色瓶身 + 森林绿

| | 基座 | 微调 |
|---|------|------|
| reward | 12.7 | **68.2** |
| 输出 | 重复 xmlns 垃圾 | 瓶形渐变 + path（颜色不完全对） |

---

## 6. 实验记录

| 尝试 | 结果 |
|------|------|
| LoRA r=16, lr=1.5e-4, 12 epoch | val loss 0.691，无严重过拟合 |
| 仅 SVG token 计算 loss | 学会输出 SVG 结构而非对话废话 |
| 截断 SVG 补全 + 结构化 reward | valid_rate 0→100% |
| 修复 PeftModel + `.to(cuda)` 加载 | 避免 device_map 导致 adapter 未生效 |

---

## 7. 复现说明

```bash
# 数据
git clone https://github.com/roboticcam/logo-detailed-prompt

# 基座（ModelScope）
modelscope download --model LLM-Research/gemma-3-270m-it --local_dir ./gemma3-270m

# 加载 adapter
from peft import PeftModel
from transformers import AutoModelForCausalLM
base = AutoModelForCausalLM.from_pretrained("LLM-Research/gemma-3-270m-it")
model = PeftModel.from_pretrained(base, "./adapter")
```

对 `valid.jsonl` 生成后调用 `reward.compute_reward(prompt, output)` 应能复现 `results.json` 中的趋势。

---

## 8. 总结

- **Reward**：结构合法性 + 安全标签 + 配色/形状代理 + 截断修复 + 反退化；
- **微调效果**：基座几乎不会画 SVG；微调后 valid_rate 100%、均分 +41，格式与有效性大幅提升；
- **局限**：语义保真仍弱，代理分数可能高估「可解析但画错」的样本（Goodhart 效应）。

---

*提交物：`adapter/`、`reward.py`、`train_config.yaml`、`results.json`、本报告。*
