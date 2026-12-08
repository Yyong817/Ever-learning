"""Pure-Python/PyTorch preprocessing, BPE tokenizer, Valen shared-state compiler & response decoder.

Official sources:
- Tokenizer & Chat Template:
  - checkpoint/Valen-Decision-1.5-2B/tokenizer.json
  - checkpoint/Valen-Decision-1.5-2B/chat_template.jinja
- Image Processor:
  - checkpoint/Valen-Decision-1.5-2B/processor_config.json (Qwen2VLImageProcessor)
  - checkpoint/Valen-Decision-1.5-2B/config.json :: valen_media_kwargs.images_kwargs
- Valen Compiler & Contract:
  - checkpoint/Valen-Decision-1.5-2B/compiler.py  :: Compiler._compile_shared
  - checkpoint/Valen-Decision-1.5-2B/decisions.py :: to_internal, to_public
  - checkpoint/Valen-Decision-1.5-2B/schema.py    :: candidates, fold_noul_criteria
  - checkpoint/Valen-Decision-1.5-2B/responses.py :: answer

Zero dependency on `transformers` or `tokenizers` (uses only stdlib + `regex` + `PIL` + `numpy` + `torch`).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import unicodedata

import numpy as np
from PIL import Image
import regex as re
import torch


# =============================================================================
# 1. Pure-Python Qwen3.5 Byte-Level BPE Tokenizer (from tokenizer.json)
# =============================================================================

def _bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 / Qwen byte-to-unicode bijective table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class QwenBPETokenizer:
    """Minimal Byte-Level BPE tokenizer compatible with Qwen3.5 `tokenizer.json`."""

    def __init__(self, tokenizer_json_path: str | Path):
        data = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = data["model"]["vocab"]
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, pair in enumerate(data["model"]["merges"]):
            if isinstance(pair, str):
                a, b = pair.split(" ", 1)
            else:
                a, b = pair[0], pair[1]
            self.bpe_ranks[(a, b)] = rank

        self.added_tokens: dict[str, int] = {}
        self.special_tokens: set[str] = set()
        for tok in data.get("added_tokens", []):
            self.added_tokens[tok["content"]] = tok["id"]
            if tok.get("special", False):
                self.special_tokens.add(tok["content"])

        # Pre-tokenizer regex from tokenizer.json
        pattern = data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        self.pat = re.compile(pattern)

        # Longest-first regex for added/special tokens
        if self.added_tokens:
            escaped = sorted((re.escape(t) for t in self.added_tokens), key=len, reverse=True)
            self.special_pat = re.compile("(" + "|".join(escaped) + ")")
        else:
            self.special_pat = None

        self.byte_encoder = _bytes_to_unicode()
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            res = tuple(word)
            self._bpe_cache[token] = res
            return res

        while len(word) > 1:
            best_rank = 10**18
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        res = tuple(word)
        self._bpe_cache[token] = res
        return res

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode `text` and return `(token_ids, offset_mapping)` matching HF tokenizers."""
        text = unicodedata.normalize("NFC", text)
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []

        # Split by added/special tokens while preserving exact char positions
        segments: list[tuple[str, int, bool]] = []
        if self.special_pat is not None:
            pos = 0
            for m in self.special_pat.finditer(text):
                if m.start() > pos:
                    segments.append((text[pos : m.start()], pos, False))
                segments.append((m.group(0), m.start(), True))
                pos = m.end()
            if pos < len(text):
                segments.append((text[pos:], pos, False))
        else:
            segments.append((text, 0, False))

        for seg_text, seg_offset, is_added in segments:
            if is_added:
                ids.append(self.added_tokens[seg_text])
                offsets.append((seg_offset, seg_offset + len(seg_text)))
                continue

            for m in self.pat.finditer(seg_text):
                piece = m.group(0)
                piece_char_start = seg_offset + m.start()

                # Map each UTF-8 byte index in `piece` back to its (char_start, char_end) in `text`
                byte_to_char_start: list[int] = []
                byte_to_char_end: list[int] = []
                piece_bytes_list: list[int] = []
                for idx_in_piece, ch in enumerate(piece):
                    cb = ch.encode("utf-8")
                    c_start = piece_char_start + idx_in_piece
                    c_end = c_start + 1
                    for b in cb:
                        piece_bytes_list.append(b)
                        byte_to_char_start.append(c_start)
                        byte_to_char_end.append(c_end)

                encoded_str = "".join(self.byte_encoder[b] for b in piece_bytes_list)
                bpe_tokens = self._bpe(encoded_str)

                byte_cursor = 0
                for bt in bpe_tokens:
                    bt_len = len(bt)  # 1 byte-unicode char == 1 UTF-8 byte
                    c_s = byte_to_char_start[byte_cursor]
                    c_e = byte_to_char_end[byte_cursor + bt_len - 1]
                    ids.append(self.vocab[bt])
                    offsets.append((c_s, c_e))
                    byte_cursor += bt_len

        return ids, offsets

    def encode(self, text: str) -> list[int]:
        ids, _ = self.encode_with_offsets(text)
        return ids


# =============================================================================
# 2. Pure-PyTorch/PIL Qwen2VL Image Preprocessor
#    Official: processor_config.json + config.json (valen_media_kwargs)
# =============================================================================

def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 1638400,
) -> tuple[int, int]:
    """Official Qwen2VLImageProcessor.smart_resize (factor = patch_size * merge_size = 32)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"Absolute aspect ratio must be <= 200, got {height}x{width}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def preprocess_image(
    image: str | Path | Image.Image,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    min_pixels: int = 65536,
    max_pixels: int = 1638400,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert an RGB image into Qwen3.5 `pixel_values` [N_patches, 1536] and `image_grid_thw` [1, 3].

    Official: Qwen2VLImageProcessor._preprocess
    - Bicubic resize (`resample=3`) to `(resized_h, resized_w)` divisible by `patch_size * merge_size = 32`
    - Rescale `[0, 255] -> [0, 1]`, normalize `(x - 0.5) / 0.5 -> [-1, 1]`
    - Repeat single frame to `temporal_patch_size = 2`
    - Reorder patches in 2x2 spatial-merge-block order:
        [grid_t, grid_h//2, grid_w//2, 2, 2, C=3, T_p=2, P=16, P=16] -> [N, 1536]
    """
    img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
    orig_w, orig_h = img.size
    factor = patch_size * merge_size
    resized_h, resized_w = smart_resize(orig_h, orig_w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    img = img.resize((resized_w, resized_h), resample=Image.Resampling.BICUBIC)

    arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)          # [H, W, 3]
    arr = (arr - 0.5) / 0.5                                          # [H, W, 3] in [-1, 1]
    arr = arr.transpose(2, 0, 1)                                     # [3, H, W]

    # Single image -> repeat along temporal axis to match temporal_patch_size=2
    frames = np.repeat(arr[None, ...], temporal_patch_size, axis=0)  # [2, 3, H, W]
    grid_t = frames.shape[0] // temporal_patch_size                  # 1
    grid_h = resized_h // patch_size
    grid_w = resized_w // patch_size

    # Reshape & permute into spatial-merge-block order
    patches = frames.reshape(
        grid_t,
        temporal_patch_size,
        3,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # -> [grid_t, grid_h//m, grid_w//m, m, m, C, T_p, P, P]
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    pixel_values = torch.from_numpy(
        np.ascontiguousarray(patches.reshape(grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size))
    )                                                                # [N_patches, 1536]
    grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)  # [1, 3]
    return pixel_values, grid_thw


# =============================================================================
# 3. Valen Shared-State Compiler & Response Decoder
#    Official: compiler.py, decisions.py, schema.py, responses.py
# =============================================================================

@dataclass
class CompiledQuestion:
    qid: str
    kind: str                                         # "noul" | "choice" | "score" | "bbox"
    keys: list[str]
    descriptions: list[str]
    context_span: tuple[int, int]
    instruction_span: tuple[int, int]
    candidate_spans: list[tuple[int, int]]
    decision_position: int
    image_positions: torch.Tensor | None = None       # [N_img_tokens] for bbox
    image_grid: tuple[int, int] | None = None         # (rows, cols) for bbox


@dataclass
class CompiledState:
    questions: list[CompiledQuestion]
    inputs: dict[str, torch.Tensor]
    segments: torch.Tensor                            # [L] (-1=prefix, 0=glue, 1..Q=question block)
    bbox_segments: tuple[int, ...]
    num_tokens: int


def _candidates(question: dict[str, Any]) -> list[tuple[str, str]]:
    """Official: schema.py :: candidates."""
    kind = question["type"]
    if kind == "bbox":
        return []
    if kind == "noul":
        return [("true", "True / 是：满足问题中的条件。"), ("false", "False / 否：不满足问题中的条件。")]
    if kind == "choice":
        return list(question["criteria"].items())
    if kind == "score":
        return [(str(i), text) for i, text in enumerate(question["criteria"])]
    raise ValueError(f"Unsupported question type: {kind}")


def to_internal(body: dict[str, Any]) -> dict[str, Any]:
    """Official: decisions.py :: to_internal (public Decisions API -> internal compiler schema)."""
    source = body["input"]
    if isinstance(source, str):
        state: Any = source
    else:
        messages = deepcopy(source)
        for msg in messages:
            content = msg["content"]
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "input_text":
                        part["type"] = "text"
                    elif part.get("type") == "input_image":
                        part["type"] = "image_url"
                        part["image_url"] = {"url": part["image_url"]}
        state = {"messages": messages}

    questions: dict[str, Any] = {}
    for idx, q in enumerate(body["questions"]):
        name = q.get("name", str(idx))
        kind = q["type"]
        item: dict[str, Any] = {"type": "noul" if kind == "predicate" else kind, "instructions": q["instructions"]}
        if kind == "choice":
            used = {e["value"] for e in q["choices"] if isinstance(e["value"], str)}
            criteria: dict[str, str] = {}
            for e in q["choices"]:
                val = e["value"]
                key = val if isinstance(val, str) else str(val).lower()
                if isinstance(val, bool):
                    while key in used:
                        key = "bool:" + key
                    used.add(key)
                criteria[key] = e["description"]
            item["criteria"] = criteria
        elif kind == "score":
            item["criteria"] = [e["description"] for e in q["levels"]]
        elif kind == "bbox":
            item["image"] = q.get("image", 0)
        questions[name] = item
    return {"state": state, "questions": questions}


class ValenCompiler:
    """Official: compiler.py :: Compiler (shared_state mode, text + images)."""

    def __init__(self, checkpoint_dir: str | Path):
        ckpt_dir = Path(checkpoint_dir)
        cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = QwenBPETokenizer(ckpt_dir / "tokenizer.json")
        self.image_token_id: int = cfg["image_token_id"]
        self.merge_size: int = cfg["vision_config"]["spatial_merge_size"]
        self.patch_size: int = cfg["vision_config"]["patch_size"]
        self.temporal_patch_size: int = cfg["vision_config"]["temporal_patch_size"]
        self.max_length: int = cfg.get("valen_max_length", 16384)
        img_size = cfg.get("valen_media_kwargs", {}).get("images_kwargs", {}).get("size", {})
        self.min_pixels: int = img_size.get("shortest_edge", 65536)
        self.max_pixels: int = img_size.get("longest_edge", 1638400)

    def _compile_state_prefix(
        self, state: str | dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], list[tuple[torch.Tensor, tuple[int, int]]]]:
        """Render Qwen3.5 chat template for `state` (Official: chat_template.jinja + Qwen3VLProcessor)."""
        messages = [{"role": "user", "content": state}] if isinstance(state, str) else deepcopy(state["messages"])

        pixel_values_list: list[torch.Tensor] = []
        grid_thw_list: list[torch.Tensor] = []
        image_token_counts: list[int] = []
        image_grids: list[tuple[int, int]] = []

        # Build chat-template text (matching chat_template.jinja with add_generation_prompt=False)
        rendered_parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str):
                text_str = content.strip()
            else:
                chunks: list[str] = []
                for item in content:
                    if item["type"] == "text":
                        chunks.append(item["text"])
                    elif item["type"] in ("image_url", "image"):
                        img_src = item["image_url"]["url"] if item["type"] == "image_url" else item["path"]
                        pv, thw = preprocess_image(
                            img_src,
                            patch_size=self.patch_size,
                            merge_size=self.merge_size,
                            temporal_patch_size=self.temporal_patch_size,
                            min_pixels=self.min_pixels,
                            max_pixels=self.max_pixels,
                        )
                        pixel_values_list.append(pv)
                        grid_thw_list.append(thw)
                        t, h, w = thw[0].tolist()
                        rows, cols = h // self.merge_size, w // self.merge_size
                        n_img_toks = t * rows * cols
                        image_token_counts.append(n_img_toks)
                        image_grids.append((rows, cols))
                        chunks.append("<|vision_start|>" + "<|image_pad|>" * n_img_toks + "<|vision_end|>")
                    else:
                        raise ValueError(f"Unsupported content type: {item['type']}")
                text_str = "".join(chunks).strip()
            rendered_parts.append(f"<|im_start|>{role}\n{text_str}<|im_end|>\n")

        full_prefix = "".join(rendered_parts)
        prefix_ids = self.tokenizer.encode(full_prefix)
        input_ids = torch.tensor([prefix_ids], dtype=torch.long)     # [1, L_prefix]
        attention_mask = torch.ones_like(input_ids)                  # [1, L_prefix]

        base: dict[str, torch.Tensor] = {"input_ids": input_ids, "attention_mask": attention_mask}
        images_info: list[tuple[torch.Tensor, tuple[int, int]]] = []

        if pixel_values_list:
            base["pixel_values"] = torch.cat(pixel_values_list, dim=0)
            base["image_grid_thw"] = torch.cat(grid_thw_list, dim=0)
            mm_types = torch.zeros_like(input_ids)
            mm_types[input_ids == self.image_token_id] = 1
            base["mm_token_type_ids"] = mm_types

            positions = (input_ids[0] == self.image_token_id).nonzero().flatten()
            offset = 0
            for n_toks, grid in zip(image_token_counts, image_grids):
                images_info.append((positions[offset : offset + n_toks], grid))
                offset += n_toks

        return base, images_info

    def compile(self, request: dict[str, Any]) -> CompiledState:
        """Compile a public or internal Valen request into `CompiledState` (shared_state mode)."""
        internal = to_internal(request) if "input" in request else request
        base, images = self._compile_state_prefix(internal["state"])
        base_length = base["input_ids"].shape[1]

        suffix: list[int] = []
        segments: list[int] = []
        compiled_questions: list[CompiledQuestion] = []

        def append(text: str, char_span: tuple[int, int] | None = None, segment: int = 0) -> tuple[int, int] | None:
            start = base_length + len(suffix)
            if char_span is None:
                ids = self.tokenizer.encode(text)
                suffix.extend(ids)
                segments.extend([segment] * len(ids))
                return None
            ids, offsets = self.tokenizer.encode_with_offsets(text)
            suffix.extend(ids)
            segments.extend([segment] * len(ids))
            indices = [i for i, (a, b) in enumerate(offsets) if a < char_span[1] and b > char_span[0]]
            if not indices:
                raise ValueError(f"Empty token span for text={text!r}, char_span={char_span}")
            return (start + indices[0], start + indices[-1] + 1)

        append("<|im_start|>user\n", segment=0)
        for index, (qid, q) in enumerate(internal["questions"].items()):
            block = index + 1
            kind = q["type"]
            pairs = _candidates(q)
            prefix = f"Question {index + 1}\nTask: {kind}\nQuestion: "
            cand_spans: list[tuple[int, int]] = []
            img_pos, img_grid = None, None

            if kind == "bbox":
                img_idx = q.get("image", 0)
                if img_idx >= len(images):
                    raise ValueError(f"{qid}: bbox refers to image {img_idx}, state has {len(images)}")
                inst_span = append(
                    prefix + q["instructions"] + f"\nImage: {img_idx + 1}\n",
                    (len(prefix), len(prefix) + len(q["instructions"])),
                    segment=block,
                )
                img_pos, img_grid = images[img_idx]
            else:
                inst_span = append(
                    prefix + q["instructions"] + "\nCandidates:\n",
                    (len(prefix), len(prefix) + len(q["instructions"])),
                    segment=block,
                )
                for key, desc in pairs:
                    c_prefix = key + ": " if kind != "score" else ""
                    sp = append(c_prefix + desc, (len(c_prefix), len(c_prefix) + len(desc)), segment=block)
                    assert sp is not None
                    cand_spans.append(sp)
                    append("\n", segment=block)

            assert inst_span is not None
            compiled_questions.append(
                CompiledQuestion(
                    qid=qid,
                    kind=kind,
                    keys=[k for k, _ in pairs],
                    descriptions=[d for _, d in pairs],
                    context_span=(0, base_length),
                    instruction_span=inst_span,
                    candidate_spans=cand_spans,
                    decision_position=-1,
                    image_positions=img_pos,
                    image_grid=img_grid,
                )
            )

        append("<|im_end|>\n<|im_start|>assistant\n", segment=0)
        for index, cq in enumerate(compiled_questions):
            append(f"Question {index + 1} Decision:", segment=index + 1)
            cq.decision_position = base_length + len(suffix) - 1
            append("\n", segment=index + 1)

        total_len = base_length + len(suffix)
        if total_len > self.max_length:
            raise ValueError(f"Sequence length {total_len} exceeds max_length={self.max_length}")

        inputs = dict(base)
        inputs["input_ids"] = torch.cat([base["input_ids"], torch.tensor([suffix], dtype=torch.long)], dim=1)
        inputs["attention_mask"] = torch.cat([base["attention_mask"], torch.ones((1, len(suffix)), dtype=torch.long)], dim=1)
        if "mm_token_type_ids" in base:
            inputs["mm_token_type_ids"] = torch.cat(
                [base["mm_token_type_ids"], torch.zeros((1, len(suffix)), dtype=torch.long)], dim=1
            )

        row_segments = torch.tensor([-1] * base_length + segments, dtype=torch.long)
        bbox_segments = tuple(i + 1 for i, cq in enumerate(compiled_questions) if cq.kind == "bbox")
        return CompiledState(
            questions=compiled_questions,
            inputs=inputs,
            segments=row_segments,
            bbox_segments=bbox_segments,
            num_tokens=total_len,
        )


def decode_answer(question: CompiledQuestion, raw_output: Any, temperature: float = 1.0) -> dict[str, Any]:
    """Official: responses.py :: answer."""
    if question.kind == "bbox":
        return {"type": "bbox", **raw_output.decode()}

    scores = raw_output.double()
    probs = ((scores - scores.max()) / temperature).softmax(dim=-1).detach().cpu().tolist()
    total = sum(probs)
    probs = [p / total for p in probs]

    if question.kind == "noul":
        return {"type": "predicate", "probability": probs[question.keys.index("true")]}

    prob_map = dict(zip(question.keys, probs))
    mode = max(range(len(probs)), key=probs.__getitem__)
    if question.kind == "choice":
        conf = 1.0 if len(probs) == 1 else max(0.0, (max(probs) - 1 / len(probs)) / (1 - 1 / len(probs)))
        return {"type": "choice", "choice": question.keys[mode], "probabilities": prob_map, "confidence": conf}

    # score
    score_val = sum(i * p for i, p in enumerate(probs))
    dist = sum(p * abs(i - mode) for i, p in enumerate(probs))
    uniform_mad = sum(abs(i - (len(probs) - 1) / 2) for i in range(len(probs))) / len(probs)
    conf = max(0.0, 1.0 - dist / uniform_mad)
    return {"type": "score", "score": score_val, "probabilities": prob_map, "confidence": conf}
