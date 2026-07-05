"""程序化 reward：评估「详细提示词 → SVG 徽标」生成质量。

在基线结构检查之上，增加配色、元素、坐标、关键词覆盖等代理指标。
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

# 允许的 SVG 标签（向量图元 + 渐变定义）
ALLOWED_TAGS = {
    "svg", "defs", "g", "path", "circle", "ellipse", "rect", "polygon",
    "line", "polyline", "linearGradient", "radialGradient", "stop",
    "clipPath", "mask", "title", "desc",
}
# 禁止标签（安全与作业约束）
FORBIDDEN_TAGS = {"script", "image", "foreignObject", "iframe", "use", "animate", "style"}
SHAPE_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "line", "polyline"}

# 提示词颜色词 → 近似 hex，用于保真度匹配
COLOR_WORDS = {
    "white": "#ffffff", "black": "#000000", "navy": "#1b3a5c", "blue": "#0000ff",
    "gold": "#ffd700", "orange": "#ffa500", "teal": "#008080", "green": "#008000",
    "red": "#ff0000", "cream": "#fffdd0", "brown": "#8b4513", "gray": "#808080",
    "grey": "#808080", "purple": "#800080", "pink": "#ffc0cb", "yellow": "#ffff00",
    "silver": "#c0c0c0", "maroon": "#800000", "beige": "#f5f5dc", "tan": "#d2b48c",
    "crimson": "#dc143c", "coral": "#ff7f50", "cyan": "#00ffff", "indigo": "#4b0082",
    "ivory": "#fffff0", "lime": "#00ff00", "magenta": "#ff00ff", "olive": "#808000",
    "violet": "#ee82ee", "amber": "#ffbf00", "azure": "#007fff", "charcoal": "#36454f",
    "copper": "#b87333", "emerald": "#50c878", "lavender": "#e6e6fa", "mint": "#98ff98",
    "peach": "#ffe5b4", "rose": "#ff007f", "rust": "#b7410e", "sage": "#9dc183",
    "slate": "#708090", "turquoise": "#40e0d0", "walnut": "#773f1a", "wine": "#722f37",
}

HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")
NUM_RE = re.compile(r"-?\d+\.?\d*")


@dataclass
class RewardBreakdown:
    """单项得分累加器。"""

    total: float = 0.0
    components: dict[str, float] = field(default_factory=dict)
    flags: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add(self, name: str, score: float, weight: float, note: str | None = None) -> None:
        self.components[name] = score
        self.total += score * weight
        if note:
            self.notes.append(note)


def _strip_model_artifacts(text: str) -> str:
    """去掉 markdown 围栏、Gemma 特殊 token 等。"""
    text = text.strip()
    text = re.sub(r"^```(?:svg|xml)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```[\s\S]*$", "", text)
    text = re.sub(r"<end_of_turn>", "", text)
    return text.strip()


def _close_open_tags(svg: str) -> str:
    """补全被 max_tokens 截断的未闭合标签（常见于 270M 微调输出）。"""
    svg = re.sub(r"<[^>]*$", "", svg)  # 去掉末尾残缺标签
    for tag in ("g", "defs"):
        opens = len(re.findall(rf"<\s*{tag}(?:[\s/>])", svg, re.I))
        closes = len(re.findall(rf"</\s*{tag}\s*>", svg, re.I))
        svg += f"</{tag}>" * max(0, opens - closes)
    if not re.search(r"</\s*svg\s*>", svg, re.I):
        svg += "</svg>"
    return svg


def extract_svg(text: str) -> str | None:
    """从模型输出中提取（并必要时修复）SVG 文档。"""
    if not text:
        return None
    text = _strip_model_artifacts(text)
    m = re.search(r"(<svg[\s\S]*?</svg>)", text, flags=re.I)
    if m:
        return m.group(1)
    m = re.search(r"(<svg[\s\S]*)", text, flags=re.I)
    if not m:
        return None
    svg = _close_open_tags(m.group(1))
    return svg if "<svg" in svg.lower() else None


def _local(tag: str) -> str:
    return tag.split("}")[-1].lower()


def _parse_tree(svg: str) -> ET.Element | None:
    try:
        return ET.fromstring(svg)
    except ET.ParseError:
        return None


def _tag_counts(root: ET.Element) -> dict[str, int]:
    counts: dict[str, int] = {}
    for el in root.iter():
        name = _local(el.tag)
        counts[name] = counts.get(name, 0) + 1
    return counts


def _collect_colors(root: ET.Element, svg_text: str) -> set[str]:
    colors: set[str] = set()
    for el in root.iter():
        for attr in ("fill", "stroke", "stop-color"):
            val = el.get(attr)
            if val and val not in ("none", "transparent", "currentColor"):
                colors.add(val.lower())
        style = el.get("style") or ""
        for m in re.finditer(r"(?:fill|stroke)\s*:\s*([^;]+)", style, re.I):
            colors.add(m.group(1).strip().lower())
    colors.update(c.lower() for c in HEX_RE.findall(svg_text))
    return colors


def _numeric_attrs(root: ET.Element) -> list[float]:
    coord_attrs = (
        "x", "y", "cx", "cy", "r", "rx", "ry", "width", "height",
        "x1", "y1", "x2", "y2", "points",
    )
    nums: list[float] = []
    for el in root.iter():
        for attr in coord_attrs:
            raw = el.get(attr)
            if not raw:
                continue
            for token in NUM_RE.findall(raw):
                nums.append(float(token))
    return nums


def _prompt_keywords(prompt: str) -> dict[str, set[str]]:
    prompt_l = prompt.lower()
    hex_colors = {c.lower() for c in HEX_RE.findall(prompt)}
    color_words: set[str] = set()
    for word, approx in COLOR_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", prompt_l):
            color_words.add(word)
            hex_colors.add(approx)
    shapes: set[str] = set()
    for shape in ("circle", "rect", "line", "arrow", "triangle", "leaf", "star",
                  "badge", "ring", "column", "note", "nut", "swirl", "dot", "arc"):
        if shape in prompt_l:
            shapes.add(shape)
    return {"hex_colors": hex_colors, "color_words": color_words, "shapes": shapes}


def _color_match_score(prompt_info: dict[str, set[str]], svg_colors: set[str]) -> float:
    if not prompt_info["hex_colors"] and not prompt_info["color_words"]:
        return 0.5
    hits = 0
    total = len(prompt_info["hex_colors"]) + len(prompt_info["color_words"])
    svg_join = " ".join(svg_colors)
    for hx in prompt_info["hex_colors"]:
        norm = hx.lower()
        if norm in svg_colors or norm.lstrip("#") in svg_join:
            hits += 1
    for word in prompt_info["color_words"]:
        if word in svg_join or COLOR_WORDS.get(word, "") in svg_colors:
            hits += 1
    return hits / max(total, 1)


def _shape_hint_score(prompt_info: dict[str, set[str]], tag_counts: dict[str, int]) -> float:
    if not prompt_info["shapes"]:
        return 0.5
    mapping = {
        "circle": tag_counts.get("circle", 0) + tag_counts.get("ellipse", 0),
        "rect": tag_counts.get("rect", 0),
        "line": tag_counts.get("line", 0) + tag_counts.get("path", 0),
        "triangle": tag_counts.get("polygon", 0) + tag_counts.get("path", 0),
        "badge": tag_counts.get("circle", 0) + tag_counts.get("rect", 0),
        "ring": tag_counts.get("circle", 0),
        "dot": tag_counts.get("circle", 0),
        "star": tag_counts.get("polygon", 0) + tag_counts.get("path", 0),
        "leaf": tag_counts.get("path", 0),
        "arrow": tag_counts.get("path", 0) + tag_counts.get("line", 0),
        "column": tag_counts.get("rect", 0) + tag_counts.get("line", 0),
        "note": tag_counts.get("path", 0) + tag_counts.get("ellipse", 0),
        "nut": tag_counts.get("ellipse", 0) + tag_counts.get("path", 0),
        "swirl": tag_counts.get("path", 0),
        "arc": tag_counts.get("path", 0),
    }
    hits = sum(1 for s in prompt_info["shapes"] if mapping.get(s, 0) > 0)
    return hits / len(prompt_info["shapes"])


def _degeneracy_penalty(text: str, svg: str | None, shape_count: int) -> float:
    if not svg:
        return 0.0
    if len(svg) < 80:
        return 0.0
    if re.search(r"(.)\1{40,}", svg):
        return 0.0
    if shape_count == 0:
        return 0.0
    unique_ratio = len(set(svg)) / max(len(svg), 1)
    if unique_ratio < 0.05:
        return 0.0
    return 1.0


def _tag_balance_score(svg: str) -> tuple[float, bool]:
    """检查 svg/g/defs 是否闭合；截断修复后允许 svg 闭合但 g 未完全闭合时给部分分。"""
    if not svg:
        return 0.0, False
    ok = True
    partial = 1.0
    for tag in ("svg", "g", "defs"):
        opens = len(re.findall(rf"<\s*{tag}(?:[\s/>])", svg, re.I))
        closes = len(re.findall(rf"</\s*{tag}\s*>", svg, re.I))
        if tag == "svg":
            if opens < 1 or closes < 1:
                ok = False
                partial *= 0.0
        elif opens > closes:
            ok = False
            partial *= max(0.4, 1.0 - 0.15 * (opens - closes))
    return partial, ok


def compute_reward(prompt: str, generated: str) -> dict[str, Any]:
    """对单条 (prompt, 模型输出) 打分，返回 0–100 分及分项。"""
    rb = RewardBreakdown()
    raw_has_svg = bool(re.search(r"<svg", generated or "", re.I))
    svg = extract_svg(generated)
    was_repaired = raw_has_svg and svg and "</svg>" not in _strip_model_artifacts(generated).lower()

    rb.flags["has_svg_block"] = svg is not None
    rb.add("extract_svg", 1.0 if svg else 0.0, weight=8.0,
           note="须输出可解析的 <svg>…</svg>。")

    root = _parse_tree(svg) if svg else None
    rb.flags["valid_xml"] = root is not None
    rb.add("valid_xml", 1.0 if root else 0.0, weight=12.0,
           note="合法 XML 才能被浏览器/工具渲染。")

    single_svg = (generated or "").lower().count("<svg") <= 1 if svg else False
    rb.add("single_document", 1.0 if single_svg else 0.3, weight=3.0)

    viewbox_ok = False
    if root is not None:
        vb = root.get("viewBox", "")
        viewbox_ok = "256" in vb and "0 0" in vb.replace(",", " ")
    rb.add("viewbox", 1.0 if viewbox_ok else 0.2, weight=5.0,
           note='数据集标准 viewBox="0 0 256 256"。')

    xmlns_ok = bool(svg and "xmlns" in svg.lower())
    rb.add("xmlns", 1.0 if xmlns_ok else 0.5, weight=2.0)

    balance_score, balance_ok = _tag_balance_score(svg or "")
    if was_repaired and balance_score < 1.0:
        balance_score = max(balance_score, 0.75)
    rb.add("tag_balance", balance_score, weight=8.0,
           note="未闭合的 <g> 或重复 </svg> 会导致渲染失败。")

    tag_counts: dict[str, int] = _tag_counts(root) if root is not None else {}
    forbidden = [t for t in tag_counts if t in FORBIDDEN_TAGS]
    rb.flags["no_forbidden_tags"] = len(forbidden) == 0
    rb.add("safe_tags", 0.0 if forbidden else 1.0, weight=6.0,
           note="禁止 script/image 等不安全或违规标签。")

    unknown = [t for t in tag_counts if t not in ALLOWED_TAGS and t not in FORBIDDEN_TAGS]
    rb.add("known_tags", 1.0 if not unknown else max(0.0, 1.0 - 0.2 * len(unknown)), weight=2.0)

    shape_count = sum(tag_counts.get(t, 0) for t in SHAPE_TAGS)
    if shape_count == 0:
        shape_score = 0.0
    elif shape_count <= 40:
        shape_score = 1.0
    elif shape_count <= 60:
        shape_score = 0.7
    else:
        shape_score = 0.3
    rb.add("shape_count", shape_score, weight=5.0,
           note="徽标应由少量图元构成，而非堆砌数百元素。")

    svg_colors = _collect_colors(root, svg or "") if root is not None else set()
    palette_size = len(svg_colors)
    if palette_size == 0:
        palette_score = 0.0
    elif palette_size <= 12:
        palette_score = 1.0
    else:
        palette_score = max(0.2, 1.0 - 0.05 * (palette_size - 12))
    rb.add("palette", palette_score, weight=4.0,
           note="配色应简洁、统一。")

    nums = _numeric_attrs(root) if root is not None else []
    if not nums:
        bounds_score = 0.3
    else:
        in_canvas = sum(1 for n in nums if -32 <= n <= 288)
        bounds_score = in_canvas / len(nums)
        spread = max(nums) - min(nums) if nums else 0
        if spread < 20 and shape_count > 2:
            bounds_score *= 0.5
    rb.add("coordinates", bounds_score, weight=6.0,
           note="坐标应落在 256×256 画布附近（约 16–240）。")

    prompt_info = _prompt_keywords(prompt)
    rb.add("color_match", _color_match_score(prompt_info, svg_colors), weight=10.0,
           note="提示词中的 hex / 颜色词应出现在 fill/stroke 中。")
    rb.add("shape_hints", _shape_hint_score(prompt_info, tag_counts), weight=8.0,
           note="提示词提到的 circle/badge/leaf 等应对应图元。")

    svg_lower = (svg or "").lower()
    prompt_l = prompt.lower()
    prompt_tokens = set(re.findall(r"[a-z]{4,}", prompt_l))
    svg_tokens = set(re.findall(r"[a-z]{4,}", svg_lower))
    stop = {"with", "that", "this", "from", "into", "like", "shape", "center", "centered",
            "inside", "outer", "inner", "small", "thin", "clean", "crisp", "minimal",
            "subtle", "slightly", "giving", "formed", "forms", "represent", "symbol"}
    prompt_tokens -= stop
    overlap = len(prompt_tokens & svg_tokens)
    keyword_score = min(1.0, overlap / max(len(prompt_tokens) * 0.15, 1))
    rb.add("keyword_overlap", keyword_score, weight=5.0,
           note="轻量检查 SVG 是否呼应提示词词汇。")

    rb.add("non_degenerate", _degeneracy_penalty(generated, svg, shape_count), weight=8.0,
           note="拒绝空输出、极短输出或重复字符崩溃。")

    rb.total = min(100.0, max(0.0, rb.total))
    valid = bool(svg and root and balance_ok and not forbidden)
    if not valid and svg and root and not forbidden:
        valid = shape_count >= 2 and viewbox_ok

    return {
        "score": round(rb.total, 2),
        "valid": valid,
        "repaired": was_repaired,
        "breakdown": rb.components,
        "flags": rb.flags,
        "notes": rb.notes,
        "shape_count": shape_count,
        "palette_size": palette_size,
    }


def score_batch(examples: list[dict[str, str]]) -> dict[str, Any]:
    """批量评分。"""
    scores = [compute_reward(ex["prompt"], ex["generated"]) for ex in examples]
    if not scores:
        return {"mean_score": 0.0, "valid_rate": 0.0, "scores": []}
    return {
        "mean_score": round(sum(s["score"] for s in scores) / len(scores), 2),
        "valid_rate": round(sum(1 for s in scores if s["valid"]) / len(scores), 4),
        "scores": scores,
    }
