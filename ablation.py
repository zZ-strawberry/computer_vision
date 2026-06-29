"""
消融实验 — 自动化运行脚本
==========================
依次运行所有对比实验变体，验证每项改进的独立贡献。
所有结果保存到 ablation_results/ 目录下。

消融实验（Ablation Study）的核心思想：
  以"完全体改进版"为基线（实验 02），每次仅关闭一项改进，
  通过对比差异直接归因于该项改进的贡献。
  类比医学消融术——切掉某块组织，观察功能是否受损。

用法：
    python ablation.py                    # 运行全部消融实验（512px，约 15-20 分钟）
    python ablation.py --quick            # 快速模式（256px，约 5 分钟）
"""

import os
import sys
import time
import subprocess
import argparse
from pathlib import Path

# ======================== 实验配置 ========================

# 共用参数：所有实验使用相同的内容图和风格图，确保可比性
CONTENT = "images/content_cat.jpg"
STYLE = "images/style_starry_night.jpg"

# 8 组实验配置
# 每组 = (实验名称, 传给 improved.py 的额外参数, 说明)
#
# 实验设计逻辑：
#   01 vs 02 → 原论文 vs 完全体 → 整体改进幅度
#   02 vs 03 → 完全体 vs 去掉多尺度 → 多尺度的独立贡献
#   02 vs 04 → 完全体 vs 去掉 AMP → 混合精度的加速贡献
#   02 vs 05 → 完全体 vs 去掉色彩保留 → 色彩保留的质量贡献
#   02 vs 06 → 完全体 vs 去掉 TV → TV 正则的平滑贡献
#   02 vs 07 → 完全体 vs L-BFGS 完全体 → Adam vs L-BFGS 优化器对比
#   02 vs 08 → 完全体 vs Adam 单尺度 → 多尺度在 Adam 下的效果

EXPERIMENTS = [
    ("01_original_paper",
     "--optimizer lbfgs --no-multiscale --no-amp --no-color-preserve --tv-weight 0",
     "原论文复现（LBFGS，无改进）—— 基线参照"),

    ("02_improved_full",
     "",
     "完全体改进版（全部改进开启）—— 改进上限"),

    ("03_no_multiscale",
     "--no-multiscale",
     "消融：去掉多尺度 → 验证多尺度的贡献"),

    ("04_no_amp",
     "--no-amp",
     "消融：去掉混合精度 → 验证 AMP 的加速贡献"),

    ("05_no_color_preserve",
     "--no-color-preserve",
     "消融：去掉色彩保留 → 验证色彩保留的质量贡献"),

    ("06_no_tv",
     "--tv-weight 0",
     "消融：去掉 TV 正则 → 验证平滑效果"),

    ("07_lbfgs_full",
     "--optimizer lbfgs --no-amp",
     "对比：LBFGS + 色彩保留 + 多尺度 → Adam vs LBFGS 优化器对比"),

    ("08_adam_single_scale",
     "--no-multiscale",
     "对比：Adam 单尺度 → 仅去掉多尺度（与 03 相同参数，验证可复现性）"),
]


def run_experiment(name, extra_args, output_dir, image_size, description):
    """运行单个消融实验。

    工作原理：
    调用 improved.py 并通过命令行参数开启/关闭特定改进。
    例如去掉色彩保留 = 传入 --no-color-preserve，其他参数保持默认（完全体配置）。

    Args:
        name: 实验名称，也用作子目录名（如 "05_no_color_preserve"）
        extra_args: 传给 improved.py 的额外命令行参数字符串
        output_dir: 输出根目录（实验结果保存在 output_dir/name/ 下）
        image_size: 输出图像尺寸（256 或 512）
        description: 实验说明（打印到日志）
    """
    exp_dir = os.path.join(output_dir, name)
    os.makedirs(exp_dir, exist_ok=True)

    # 构建命令：python improved.py --content ... --style ... --size ... --output-dir ... [额外参数]
    cmd = [
        sys.executable, "improved.py",
        "--content", CONTENT,
        "--style", STYLE,
        "--size", str(image_size),
        "--output-dir", exp_dir,
    ]
    if extra_args:
        cmd.extend(extra_args.split())  # 将参数字符串拆分为列表

    print(f"\n{'='*70}")
    print(f"  🔬 {name}")
    print(f"  📝 {description}")
    print(f"  📁 {exp_dir}")
    print(f"  ⚡ {' '.join(cmd)}")
    print(f"{'='*70}\n")

    start = time.time()
    result = subprocess.run(cmd, capture_output=False, text=True)  # 实时输出子进程日志
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"  ❌ 失败！返回码: {result.returncode}")
        return {"name": name, "status": "FAIL", "time": elapsed}
    else:
        print(f"  ✅ 完成！耗时: {elapsed:.1f}s")
        return {"name": name, "status": "OK", "time": elapsed}


def main():
    parser = argparse.ArgumentParser(description="Ablation study for Neural Style Transfer")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 256px（快速验证流程，正式结论请用 512px）")
    parser.add_argument("--content", type=str, default=CONTENT,
                        help="Content image（默认 content_cat.jpg）")
    parser.add_argument("--style", type=str, default=STYLE,
                        help="Style image（默认 style_starry_night.jpg）")
    args = parser.parse_args()

    # 覆盖全局内容/风格图路径
    global CONTENT, STYLE
    CONTENT = args.content
    STYLE = args.style

    # 快速模式 vs 完整模式
    if args.quick:
        image_size = 256
        output_dir = "ablation_results_quick"
        print("⚡ 快速模式：256px")
    else:
        image_size = 512
        output_dir = "ablation_results"
        print("🔬 完整模式：512px")

    print(f"📷 内容图: {CONTENT}")
    print(f"🎨 风格图: {STYLE}")
    print(f"📁 输出目录: {output_dir}/")
    print(f"🧪 实验数量: {len(EXPERIMENTS)}")

    # --- 依次运行所有实验 ---
    total_start = time.time()
    results = []

    for name, extra_args, description in EXPERIMENTS:
        result = run_experiment(name, extra_args, output_dir, image_size, description)
        results.append(result)

    total_elapsed = time.time() - total_start

    # --- 汇总报告 ---
    print(f"\n{'='*70}")
    print(f"  📊 消融实验汇总报告")
    print(f"{'='*70}")
    print(f"{'实验':<28} {'状态':<6} {'耗时':>10}")
    print(f"{'-'*46}")
    for r in results:
        print(f"{r['name']:<28} {r['status']:<6} {r['time']:>8.0f}s")
    print(f"{'-'*46}")
    ok_count = sum(1 for r in results if r['status'] == "OK")
    print(f"  成功: {ok_count}/{len(results)}")
    print(f"  总耗时: {total_elapsed:.0f}s ({total_elapsed/60:.1f}min)")
    print(f"{'='*70}")

    # --- 结果对比指南 ---
    print(f"""
📋 结果对比指南
{'─'*50}
打开以下目录对比结果图像：
""")
    for name, _, desc in EXPERIMENTS:
        print(f"  {output_dir}/{name}/     ← {desc}")

    print(f"""
💡 关键对比（控制变量法）：
  1. 01 vs 02 → 原版 vs 完全体 → 看整体提升幅度
  2. 02 vs 03 → 完全体 vs 去掉多尺度 → 多尺度的独立贡献
  3. 02 vs 05 → 完全体 vs 去掉色彩保留 → 色彩保留的独立贡献
  4. 02 vs 06 → 完全体 vs 去掉 TV → TV 正则的平滑效果
  5. 02 vs 07 → 完全体 vs LBFGS 版 → Adam 的加速效果
""")

    # 快速模式提示
    if args.quick:
        print("⚡ 快速模式提示：256px 仅用于快速验证流程，正式结论请用 512px 模式。\n")


if __name__ == "__main__":
    main()
