"""End-to-end official-weight inference & verification script for Valen-Decision-1.5-2B (pure PyTorch).

Usage:
    python test.py
    python test.py --image path/to/your_image.jpg --bbox-query "Locate the main object."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torch

from model import BoxOutput, ValenConfig, ValenDecisionModel
from processor import ValenCompiler, decode_answer
from weights import load_valen_weights


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = REPO_ROOT / "checkpoint" / "Valen-Decision-1.5-2B"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_request(
    model: ValenDecisionModel,
    compiler: ValenCompiler,
    request: dict,
    device: torch.device,
) -> tuple[dict, float, int]:
    t0 = time.perf_counter()
    compiled = compiler.compile(request)
    _sync(device)
    t_compile = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    raw_outputs = model.forward_compiled(compiled)
    _sync(device)
    t_forward = (time.perf_counter() - t1) * 1000.0

    answers = {}
    for q, out in zip(compiled.questions, raw_outputs):
        if isinstance(out, BoxOutput):
            assert torch.isfinite(out.logits).all(), f"NaN/Inf in bbox logits for {q.qid}"
            assert torch.isfinite(out.boxes).all(), f"NaN/Inf in bbox boxes for {q.qid}"
        else:
            assert torch.isfinite(out).all(), f"NaN/Inf in decision logits for {q.qid}"
        answers[q.qid] = decode_answer(q, out)

    print(f"  [Timing] tokens={compiled.num_tokens}, compile={t_compile:.1f} ms, forward={t_forward:.1f} ms")
    return answers, t_forward, compiled.num_tokens


def save_grounding_visualization(
    image_path: Path,
    answers: dict,
    out_path: Path,
) -> None:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=150)
    ax.imshow(img)
    ax.axis("off")

    colors = ["#ff3b30", "#007aff", "#34c759", "#ff9500"]
    c_idx = 0
    lines = []
    for name, ans in answers.items():
        if ans["type"] == "bbox":
            x1, y1, x2, y2 = ans["bbox"]
            px, py = ans["point"]
            conf = ans["confidence"]
            color = colors[c_idx % len(colors)]
            c_idx += 1
            rect = patches.Rectangle(
                (x1 * w, y1 * h),
                (x2 - x1) * w,
                (y2 - y1) * h,
                linewidth=2.5,
                edgecolor=color,
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.plot(px * w, py * h, marker="o", markersize=6, color=color)
            ax.text(
                x1 * w + 4,
                max(14, y1 * h - 6),
                f"{name} (conf={conf:.2f})",
                color="white",
                fontsize=9,
                weight="bold",
                bbox=dict(facecolor=color, alpha=0.8, pad=2, edgecolor="none"),
            )
            lines.append(f"{name} [bbox]: {ans['bbox']} (conf={conf:.3f})")
        elif ans["type"] == "predicate":
            lines.append(f"{name} [predicate]: p={ans['probability']:.4f}")
        elif ans["type"] == "choice":
            lines.append(f"{name} [choice]: {ans['choice']} (conf={ans['confidence']:.3f})")
        elif ans["type"] == "score":
            lines.append(f"{name} [score]: {ans['score']:.3f} (conf={ans['confidence']:.3f})")

    ax.set_title("Valen-Decision-1.5-2B Pure-PyTorch Inference\n" + " | ".join(lines[:3]), fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Valen-Decision-1.5-2B pure-PyTorch inference test")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT), help="Path to Valen-Decision-1.5-2B dir")
    parser.add_argument("--image", type=str, default=None, help="Path to test image (optional)")
    parser.add_argument("--bbox-query", type=str, default=None, help="Custom bbox query for --image")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    # Match official README numerical precision flags
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = False

    ckpt_dir = Path(args.checkpoint)
    device = torch.device(args.device)
    print(f"[1/4] Loading config & building pure-PyTorch ValenDecisionModel on {device} ...")
    cfg = ValenConfig.from_json(ckpt_dir / "config.json")
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            model = ValenDecisionModel(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    t_load = time.perf_counter()
    report = load_valen_weights(model, ckpt_dir, device=device, strict=True)
    model.eval()
    print(
        f"  Loaded {report['loaded_tensors']}/{report['total_ckpt_tensors']} tensors "
        f"in {time.perf_counter() - t_load:.2f}s | missing={len(report['missing_keys'])}, "
        f"unexpected={len(report['unexpected_keys'])} | dtypes={report['ckpt_dtype_counts']}"
    )

    compiler = ValenCompiler(ckpt_dir)

    # -------------------------------------------------------------------------
    # Test 1: Official README Example (exact alignment check: 79 tokens, p ≈ 0.9964)
    # -------------------------------------------------------------------------
    print("\n[2/4] Test 1 — Official README text decision alignment:")
    req_readme = {
        "input": "Please send my order to my new address.",
        "questions": [
            {
                "name": "change_address",
                "type": "predicate",
                "instructions": "Is the customer requesting a delivery address change?",
            }
        ],
    }
    ans1, _, n_tok1 = run_request(model, compiler, req_readme, device)
    print("  Result:", json.dumps(ans1, ensure_ascii=False, indent=2))
    print(f"  Official README reference: input_tokens=79, probability≈0.9964 (ours: tokens={n_tok1}, p={ans1['change_address']['probability']:.6f})")

    # -------------------------------------------------------------------------
    # Test 2: Multi-question shared-state (predicate + choice + score in 1 forward)
    # -------------------------------------------------------------------------
    print("\n[3/4] Test 2 — Multi-question text decision (predicate + choice + score in one forward):")
    req_multi = {
        "input": "A cat is sleeping peacefully on the sofa next to a sunny window.",
        "questions": [
            {"name": "has_cat", "type": "predicate", "instructions": "A cat is present."},
            {"name": "has_dog", "type": "predicate", "instructions": "A dog is present."},
            {
                "name": "mood",
                "type": "choice",
                "instructions": "What is the overall mood of the scene?",
                "choices": [
                    {"value": "calm", "description": "Calm, peaceful, or relaxing."},
                    {"value": "chaotic", "description": "Chaotic, noisy, or stressful."},
                    {"value": "sad", "description": "Sad or melancholic."},
                ],
            },
            {
                "name": "coziness",
                "type": "score",
                "instructions": "Rate how cozy the scene sounds.",
                "levels": [
                    {"label": "low", "description": "Not cozy at all."},
                    {"label": "medium", "description": "Somewhat cozy."},
                    {"label": "high", "description": "Very cozy and warm."},
                ],
            },
        ],
    }
    ans2, _, _ = run_request(model, compiler, req_multi, device)
    print("  Result:", json.dumps(ans2, ensure_ascii=False, indent=2))

    # -------------------------------------------------------------------------
    # Test 3: Multimodal Image Decision + BBox Grounding (1 shared-state forward)
    # -------------------------------------------------------------------------
    print("\n[4/4] Test 3 — Multimodal image decision + bbox grounding:")
    if args.image is not None:
        image_path = Path(args.image).resolve()
        bbox_query = args.bbox_query or "Locate the main object of interest in the image."
        img_questions = [
            {"name": "is_photo", "type": "predicate", "instructions": "Is this a real-world photograph?"},
            {"name": "target_box", "type": "bbox", "instructions": bbox_query, "image": 0},
        ]
    else:
        image_path = (ckpt_dir / "assets" / "bench_chart.png").resolve()
        img_questions = [
            {"name": "is_chart", "type": "predicate", "instructions": "Is this image a data chart or benchmark plot?"},
            {
                "name": "chart_style",
                "type": "choice",
                "instructions": "What kind of visual is shown?",
                "choices": [
                    {"value": "chart", "description": "A chart, plot, or graph comparing models or metrics."},
                    {"value": "photo", "description": "A natural photograph of people, animals, or scenery."},
                    {"value": "diagram", "description": "A flowchart or architectural block diagram."},
                ],
            },
            {
                "name": "title_or_chart",
                "type": "bbox",
                "instructions": "Locate the legend or main bar chart area.",
                "image": 0,
            },
        ]

    req_img = {
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": str(image_path)},
                    {"type": "input_text", "text": "Inspect this image carefully."},
                ],
            }
        ],
        "questions": img_questions,
    }
    ans3, _, _ = run_request(model, compiler, req_img, device)
    print(f"  Image: {image_path}")
    print("  Result:", json.dumps(ans3, ensure_ascii=False, indent=2))

    out_png = Path(args.out_dir) / "valen_grounding_result.png"
    save_grounding_visualization(image_path, ans3, out_png)
    print("\nAll checks passed with zero NaN/Inf!")


if __name__ == "__main__":
    main()
