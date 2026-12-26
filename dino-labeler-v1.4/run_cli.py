"""Command-line batch auto-labeler & GT benchmark tool for DINO-Labeler.

Examples:
1) 1-shot benchmark on D:\\front-1014-2 (using ONLY Frame 0 bboxes from ISAT JSON):
   python run_cli.py --image-dir D:\\front-1014-2 --ref-from-isat --eval-gt --formats isat vis

2) Explicit bounding boxes on a reference image (format: category:x1,y1,x2,y2):
   python run_cli.py --image-dir D:\\my_lanes ^
     --box front_line:144,0,162,233 ^
     --box exit:74,66,97,98 ^
     --formats isat yolo_seg vis

3) Interactive OpenCV box drawing on the first image:
   python run_cli.py --image-dir D:\\my_lanes --interactive --categories front_line side_line stop_line exit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
from tqdm import tqdm

from dinolabeler import (
    DINOAutoLabeler,
    DINOBackbone,
    LabelerConfig,
    PromptBox,
    bootstrap_runtime_env,
    build_category_colors,
    evaluate_against_isat_dir,
    export_coco,
    export_labelme,
    export_voc_xml,
    export_yolo_det,
    export_yolo_seg,
    get_default_model,
    imread_unicode,
    imwrite_unicode,
    list_images_in_dir,
    load_isat_json,
    load_isat_yaml,
    render_annotation_overlay_bgr,
    save_isat_annotations,
)

bootstrap_runtime_env(auto_mirror=True)


def _parse_box_spec(spec: str) -> PromptBox:
    if ":" not in spec:
        raise ValueError(f"--box 格式应为 'category:x1,y1,x2,y2'，收到: {spec}")
    cat, coords = spec.split(":", 1)
    parts = [float(x.strip()) for x in coords.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--box 坐标需要 4 个数值 (x1,y1,x2,y2)，收到: {spec}")
    x1, y1, x2, y2 = parts
    return PromptBox(category=cat.strip(), bbox=(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))


def _interactive_select_boxes(image_path: Path, categories: List[str]) -> List[PromptBox]:
    img = imread_unicode(image_path)
    if img is None:
        raise RuntimeError(f"无法读取参考图: {image_path}")
    prompts: List[PromptBox] = []
    print(f"\n[交互框选] 参考图: {image_path.name}")
    print("请在弹窗中依次按类别拖动鼠标框选目标，按 Enter/Space 确认当前框，按 c/Esc 跳过当前类别。")
    for cat in categories:
        while True:
            win = f"DINO-Labeler - Select '{cat}' (Enter=confirm, Esc=next class)"
            x, y, w, h = cv2.selectROI(win, img, fromCenter=False, showCrosshair=True)
            cv2.destroyWindow(win)
            if w >= 4 and h >= 4:
                prompts.append(
                    PromptBox(category=cat, bbox=(float(x), float(y), float(x + w), float(y + h)))
                )
                print(f"  + 已添加 [{cat}] box=({x}, {y}, {x + w}, {y + h})")
                ans = input(f"  是否继续为类别 '{cat}' 添加更多框？[y/N]: ").strip().lower()
                if ans != "y":
                    break
            else:
                break
    return prompts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DINO-Labeler: 单图框选全目录自动打标命令行工具")
    p.add_argument("--image-dir", required=True, help="待自动打标的图片目录路径")
    p.add_argument("--out-dir", default="", help="输出目录（默认：<image-dir>_autolabeled）")
    p.add_argument("--in-place", action="store_true", help="直接把 ISAT JSON 写回原图目录（注意：会覆盖同名 JSON）")
    p.add_argument("--ref-image", default="", help="参考图文件名或索引（默认：目录第 0 张）")
    p.add_argument("--box", action="append", default=[], help="参考图选框，格式 category:x1,y1,x2,y2（可多次传入）")
    p.add_argument("--ref-from-isat", action="store_true", help="从参考图同目录已有 ISAT JSON 仅读取外接框作为提示")
    p.add_argument("--interactive", action="store_true", help="弹出 OpenCV 窗口手动框选参考图")
    p.add_argument("--categories", nargs="+", default=[], help="交互模式下的候选类别列表")

    p.add_argument(
        "--model",
        default=get_default_model(),
        help="DINO 预设名 / HF Repo ID / 本地目录（默认读取 .env 中的 DEFAULT_MODEL）",
    )
    p.add_argument("--hf-token", default="", help="可选 Hugging Face Token（用于 DINOv3）")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="推理设备")
    p.add_argument("--no-fp16", action="store_true", help="禁用 CUDA 半精度加速")

    p.add_argument(
        "--task",
        default="segmentation",
        choices=["segmentation", "detection"],
        help="任务模式：segmentation（多边形分割）或 detection（普通拉框检测）",
    )
    p.add_argument("--input-size", type=int, default=672, help="DINO 输入分辨率长边")
    p.add_argument("--refinement", default="grabcut", choices=["grabcut", "guided", "raw"], help="边缘细化模式")
    p.add_argument("--score-threshold", type=float, default=0.40, help="检出综合置信度阈值")
    p.add_argument("--min-fg-sim", type=float, default=0.42, help="最低前景余弦相似度阈值")
    p.add_argument("--mask-threshold", type=float, default=0.40, help="掩码二值化阈值")
    p.add_argument("--min-area", type=int, default=36, help="最小目标像素面积")
    p.add_argument("--max-instances", type=int, default=0, help="每类最多实例数（0=不限）")
    p.add_argument("--polygon-epsilon", type=float, default=1.2, help="多边形简化精度 (px)")
    p.add_argument("--box-merge-gap", type=int, default=0, help="拉框模式：相邻同类碎片框合并距离 (px)")
    p.add_argument("--no-purify-ref", action="store_true", help="关闭参考框内自动抠图精修")
    p.add_argument("--sequential-memory", action="store_true", help="开启连续帧自适应记忆库")
    p.add_argument("--spatial-prior", type=float, default=0.0, help="固定机位空间位置先验权重 [0..0.6]")
    p.add_argument("--max-images", type=int, default=0, help="最多处理图片数（0=全目录）")

    p.add_argument(
        "--formats",
        nargs="+",
        default=None,
        choices=["isat", "yolo_seg", "yolo_det", "voc", "labelme", "coco", "vis"],
        help="导出标注格式列表（默认：分割模式导出 isat，拉框模式导出 yolo_det voc vis）",
    )
    p.add_argument("--eval-gt", action="store_true", help="与原目录（或 --gt-dir）中的 ISAT GT 对比评测")
    p.add_argument("--gt-dir", default="", help="可选：自定义 GT ISAT JSON 目录（默认等于 --image-dir）")
    p.add_argument("--metrics-out", default="", help="将评测指标 JSON 保存到指定路径")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    img_dir = Path(args.image_dir)
    img_paths = list_images_in_dir(img_dir)
    if not img_paths:
        print(f"[错误] 目录中未找到图片: {img_dir}", file=sys.stderr)
        return 1

    if (
        args.in_place
        and args.eval_gt
        and (not args.gt_dir or Path(args.gt_dir).resolve() == img_dir.resolve())
    ):
        raise ValueError("原地保存前请指定独立 GT 目录，防止评测读回预测结果。")
    yaml_cats, color_map = load_isat_yaml(img_dir)

    # Resolve reference image
    ref_path = img_paths[0]
    if args.ref_image:
        if args.ref_image.isdigit():
            idx = max(0, min(int(args.ref_image), len(img_paths) - 1))
            ref_path = img_paths[idx]
        else:
            cand = next((p for p in img_paths if p.name == args.ref_image), None)
            if cand is None:
                print(f"[错误] 参考图不在目录中: {args.ref_image}", file=sys.stderr)
                return 1
            ref_path = cand

    prompts: List[PromptBox] = []
    if args.box:
        prompts.extend(_parse_box_spec(b) for b in args.box)
    elif args.ref_from_isat:
        jpath = ref_path.with_suffix(".json")
        data = load_isat_json(jpath)
        if not data or not data.get("objects"):
            print(f"[错误] 参考图对应的 ISAT JSON 不存在或为空: {jpath}", file=sys.stderr)
            return 1
        for o in data["objects"]:
            c = str(o.get("category", "")).strip()
            bb = o.get("bbox")
            if c and bb and len(bb) == 4:
                prompts.append(
                    PromptBox(category=c, bbox=(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
                )
    elif args.interactive:
        cats = args.categories or yaml_cats
        prompts = _interactive_select_boxes(ref_path, cats)
    else:
        print("[错误] 请通过 --box、--ref-from-isat 或 --interactive 指定至少 1 个参考框。", file=sys.stderr)
        return 1

    if not prompts:
        print("[错误] 未获得任何有效参考框。", file=sys.stderr)
        return 1

    print(
        f"[参考帧] {ref_path.name} ({len(prompts)} 个框): "
        + ", ".join(f"{p.category}{[round(x,1) for x in p.bbox]}" for p in prompts)
    )
    backbone = DINOBackbone(
        model_name=args.model,
        device=args.device,
        use_fp16=not args.no_fp16,
        hf_token=args.hf_token or None,
    )
    print(f"[模型] {backbone.info}")

    cfg = LabelerConfig(
        task_mode=args.task,
        input_size=args.input_size,
        refinement_mode=args.refinement,
        score_threshold=args.score_threshold,
        min_fg_sim=args.min_fg_sim,
        mask_threshold=args.mask_threshold,
        min_area=args.min_area,
        max_instances_per_class=args.max_instances,
        polygon_epsilon=args.polygon_epsilon,
        box_merge_gap=args.box_merge_gap,
        purify_reference_boxes=not args.no_purify_ref,
        sequential_memory=args.sequential_memory,
        spatial_prior_weight=args.spatial_prior,
    )
    labeler = DINOAutoLabeler(backbone, cfg)

    total_target = args.max_images if args.max_images > 0 else len(img_paths)
    pbar = tqdm(total=min(total_target, len(img_paths)), desc="DINO Auto-Labeling", unit="img")
    t0 = time.perf_counter()

    def _on_step(done: int, total: int, ann) -> None:
        pbar.update(1)
        pbar.set_postfix(objs=len(ann.objects), conf=f"{ann.min_confidence:.2f}")

    annotations = labeler.label_directory(
        image_dir=img_dir,
        reference_prompts_by_name={ref_path.name: prompts},
        max_images=args.max_images,
        progress_cb=_on_step,
    )
    pbar.close()
    elapsed = time.perf_counter() - t0

    out_root = (
        img_dir
        if args.in_place
        else (Path(args.out_dir) if args.out_dir else img_dir.parent / f"{img_dir.name}_autolabeled")
    )
    if (out_root / ".dinolabeler.sqlite3").exists():
        raise ValueError("该目录是网页工作台项目，请为 CLI 选择独立输出目录。")
    out_root.mkdir(parents=True, exist_ok=True)

    all_cats = list(args.categories or (yaml_cats if (img_dir / "isat.yaml").exists() else []))
    for c in labeler.categories:
        if c not in all_cats:
            all_cats.append(c)
    all_colors = build_category_colors(all_cats, color_map)

    fmts = set(
        args.formats
        if args.formats is not None
        else (["yolo_det", "voc", "vis"] if args.task == "detection" else ["isat"])
    )
    if "isat" in fmts:
        isat_dir = out_root if args.in_place else (out_root / "isat")
        save_isat_annotations(annotations, isat_dir, all_cats, all_colors, source_folder_hint=str(img_dir))
        print(f"[导出] ISAT JSON + isat.yaml -> {isat_dir}")
    if "yolo_seg" in fmts:
        export_yolo_seg(annotations, out_root / "yolo_seg", all_cats)
        print(f"[导出] YOLO-Seg -> {out_root / 'yolo_seg'}")
    if "yolo_det" in fmts:
        export_yolo_det(annotations, out_root / "yolo_det", all_cats)
        print(f"[导出] YOLO-Det -> {out_root / 'yolo_det'}")
    if "voc" in fmts:
        export_voc_xml(annotations, out_root / "voc", folder_name=img_dir.name)
        print(f"[导出] Pascal VOC XML -> {out_root / 'voc'}")
    if "labelme" in fmts:
        export_labelme(annotations, out_root / "labelme")
        print(f"[导出] LabelMe -> {out_root / 'labelme'}")
    if "coco" in fmts:
        coco_p = export_coco(annotations, out_root / "coco", all_cats)
        print(f"[导出] COCO -> {coco_p}")
    if "vis" in fmts:
        vis_dir = out_root / "vis_preview"
        vis_dir.mkdir(parents=True, exist_ok=True)
        for ann in annotations:
            b = imread_unicode(ann.image_path)
            if b is not None:
                ov = render_annotation_overlay_bgr(b, ann, color_map=all_colors)
                imwrite_unicode(vis_dir / f"{Path(ann.image_name).stem}_vis.jpg", ov)
        print(f"[导出] 可视化预览图 -> {vis_dir}")

    auto_n = sum(1 for a in annotations if not a.is_reference)
    print(
        f"\n[完成] 处理 {len(annotations)} 张图（自动标注 {auto_n} 张），耗时 {elapsed:.2f}s ({auto_n / max(elapsed, 1e-3):.2f} img/s)"
    )

    if args.eval_gt:
        gt_dir = Path(args.gt_dir) if args.gt_dir else img_dir
        report = evaluate_against_isat_dir(annotations, gt_dir, task=args.task)
        if report is not None:
            print("\n" + report.to_markdown())
            if args.metrics_out:
                mpath = Path(args.metrics_out)
                mpath.parent.mkdir(parents=True, exist_ok=True)
                mpath.write_text(
                    json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"[评测] 指标 JSON 已保存到: {mpath}")
        else:
            print(f"[提示] 在 {gt_dir} 中未找到可用于评测的 ISAT GT JSON 文件。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
