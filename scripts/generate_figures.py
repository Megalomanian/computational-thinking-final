#!/usr/bin/env python3
"""
生成朴素学术风格配图（PDF + 300 DPI PNG）
=========================================
低饱和度灰蓝学术配色，无花哨装饰符号：
1. fig1_q1_trace.pdf       : 第一问 12 小时实例执行过程与 DP 表
2. fig2_q2_same_metric.pdf : 第二问与第一问同指标对照
3. fig3_q2_failure_audit.pdf : 第二问失效边界与协议审计
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# 朴素克制的双色/灰度学术配色
C_DARK = "#222222"
C_PRIMARY = "#2B4C7E"
C_SECONDARY = "#6B8E9B"
C_GRAY = "#8C8C8C"
C_LIGHT = "#D9D9D9"
C_ACCENT = "#555555"


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[Generated] {stem}.pdf & {stem}.png")


def make_fig1_q1_trace() -> None:
    data = json.loads((RESULTS_DIR / "q1_trace.json").read_text(encoding="utf-8"))
    tau = data["parameters"]["tau"]
    st1 = data["stage1_trace"]
    st2 = data["stage2_dp"]

    t_arr = np.array([r["t"] for r in st1])
    bar_s = np.array([r["bar_s"] for r in st1])
    win_max = np.array([r["win_max"] for r in st1])
    dp_table = np.array(st2["dp_table"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    ax1.axvspan(4.6, 7.4, color="#EFEFEF", alpha=0.9, label="持续越阈区间 ($d \\geq 2$)")
    ax1.axvspan(8.6, 10.4, color="#EFEFEF", alpha=0.9)

    ax1.bar(
        t_arr, bar_s, width=0.48, color="#B8C7D9", edgecolor=C_DARK,
        linewidth=0.7, label="箱级词典得分 $\\bar{s}_t$", zorder=3
    )
    ax1.plot(
        t_arr, win_max, color=C_DARK, marker="o", markersize=4.2,
        linewidth=1.4, linestyle="-", label="单调队列窗口最大值 ($L=3$)", zorder=4
    )
    ax1.axhline(tau, color=C_ACCENT, linestyle="--", linewidth=1.1, label=f"阈值 $\\tau={tau:.2f}$", zorder=4)

    for e_idx, e_t in enumerate(st2["onsets"], start=1):
        ax1.text(
            e_t, bar_s[e_t - 1] + 0.05, f"$E_{e_idx}$ ($o_{{{e_t}}}=1$)",
            ha="center", va="bottom", fontsize=8.0, color=C_DARK
        )

    online_ts = [r["t"] for r in st1 if r["online_alarm"] == 1]
    for ot in online_ts:
        lbl = "在线越线触发点" if ot == online_ts[0] else None
        ax1.scatter([ot], [-0.07], marker="^", s=48, color=C_GRAY, edgecolor=C_DARK, linewidth=0.6, zorder=6, label=lbl)

    for idx_a, at in enumerate(st2["optimal_alarms"]):
        lbl = "离线 DP 最优报警点 $A^*$" if idx_a == 0 else None
        ax1.scatter([at], [-0.15], marker="s", s=42, color=C_PRIMARY, zorder=6, label=lbl)
        ax1.text(at + 0.25, -0.15, f"$a_{idx_a+1}^*={at}$", fontsize=7.8, color=C_PRIMARY, va="center")

    ax1.set_xlim(0.3, 12.7)
    ax1.set_ylim(-0.23, 1.45)
    ax1.set_xticks(t_arr)
    ax1.set_xlabel("时间箱 $t$（小时）")
    ax1.set_ylabel("风险得分")
    ax1.set_title("(a) 阶段一：词典计分与滑动窗口检测")
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, frameon=True, edgecolor="#CCCCCC", fontsize=7.4)

    im = ax2.imshow(dp_table.T, cmap="Blues", aspect="auto", vmin=0.0, vmax=2.8)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("$DP[t][k]$", fontsize=8.5)

    for t_i in range(12):
        for k_j in range(3):
            val = dp_table[t_i, k_j]
            txt_color = "white" if val >= 1.8 else C_DARK
            ax2.text(t_i, k_j, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=8.0)

    for cx, cy in [(2, 1), (6, 2)]:
        rect = plt.Rectangle((cx - 0.45, cy - 0.43), 0.90, 0.86, fill=False, edgecolor=C_DARK, linewidth=1.5, zorder=5)
        ax2.add_patch(rect)

    arrow1 = FancyArrowPatch((0.0, 0.0), (2.0, 1.0), connectionstyle="arc3,rad=0.18",
                             arrowstyle="->", mutation_scale=10, color=C_DARK, lw=1.2, zorder=6)
    arrow2 = FancyArrowPatch((3.0, 1.0), (6.0, 2.0), connectionstyle="arc3,rad=0.18",
                             arrowstyle="->", mutation_scale=10, color=C_DARK, lw=1.2, zorder=6)
    ax2.add_patch(arrow1)
    ax2.add_patch(arrow2)

    ax2.set_xticks(np.arange(12))
    ax2.set_xticklabels([str(i) for i in range(1, 13)])
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["$k=0$", "$k=1$", "$k=2$"])
    ax2.set_xlabel("决策时间箱 $t$（$C=3,\\ H=3$）")
    ax2.set_ylabel("报警预算上限 $k$")
    ax2.set_title("(b) 阶段二：动态规划表与回溯路径")

    fig.tight_layout()
    save_both(fig, "fig1_q1_trace")


def make_fig2_q2_same_metric() -> None:
    models = [
        "Climatology (常数基率)",
        "Binary Persistence (第一问硬阈值)",
        "Activity LogReg (仅评论量)",
        "XGBoost (108 维树模型)",
        "Current Index (单箱连续分)",
        "Summary LogReg (108 维线性)",
        "AVH-Net (多分支门控对照)",
        "CNN-BiLSTM (第二问时序模型)",
    ]
    aps = [0.2297, 0.2631, 0.2762, 0.2887, 0.3154, 0.3342, 0.3644, 0.3873]
    colors = [C_LIGHT, "#B0BEC5", C_LIGHT, C_LIGHT, "#B0BEC5", C_LIGHT, "#90A4AE", C_PRIMARY]
    sig_mark = [True, True, True, True, True, False, False, False]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.1), gridspec_kw={"width_ratios": [1.1, 1.15]}
    )

    y_pos = np.arange(len(models))
    bars = ax1.barh(y_pos, aps, height=0.58, color=colors, edgecolor=C_DARK, linewidth=0.65)
    ax1.axvline(0.2297, color=C_ACCENT, linestyle="--", linewidth=1.0, label="测试集基准率 (0.2297)")

    for idx, (b, val, is_sig) in enumerate(zip(bars, aps, sig_mark)):
        tag = f" {val:.4f}" + (" *" if is_sig else "")
        fw = "bold" if idx == 7 else "normal"
        ax1.text(val + 0.004, b.get_y() + b.get_height() / 2, tag, va="center", fontsize=8.1, fontweight=fw, color=C_DARK)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=8.1)
    ax1.set_xlim(0.0, 0.455)
    ax1.set_xlabel("窗口级平均精度 AP")
    ax1.set_title("(a) 窗口排序 AP（* 表示配对 95% CI > 0）")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, edgecolor="#CCCCCC")

    cmp_names = [
        "Binary\nPersistence",
        "Activity\nLogReg",
        "XGBoost",
        "Current\nIndex",
        "CNN-BiLSTM",
    ]
    hit_confirm = np.array([0, 15, 20, 24, 28])
    hit_pre_high = np.array([0, 11, 13, 11, 14])
    hit_lead_6h = np.array([0, 8, 8, 8, 10])

    x = np.arange(len(cmp_names))
    w = 0.24
    b1 = ax2.bar(x - w, hit_confirm, width=w, color=C_PRIMARY, edgecolor=C_DARK, lw=0.6, label="确认前检出 (/38)")
    b2 = ax2.bar(x, hit_pre_high, width=w, color="#7FA1C3", edgecolor=C_DARK, lw=0.6, label="早于首高检出 (/38)")
    b3 = ax2.bar(x + w, hit_lead_6h, width=w, color=C_LIGHT, edgecolor=C_DARK, lw=0.6, label="首高前 ≥6h (/38)")

    for bar_group in (b1, b2, b3):
        for rect in bar_group:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.5, f"{int(h)}", ha="center", va="bottom", fontsize=7.8)

    ax2.axhline(38, color=C_ACCENT, linestyle=":", linewidth=0.9, label="总事件数 (38)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cmp_names, fontsize=8.1)
    ax2.set_ylim(0, 42)
    ax2.set_ylabel("检出事件数")
    ax2.set_title("(b) 误报预算 ≤0.30 次/天下的事件检出对比")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, edgecolor="#CCCCCC")

    fig.tight_layout()
    save_both(fig, "fig2_q2_same_metric")


def make_fig3_q2_failure_audit() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.6, 3.7), gridspec_kw={"width_ratios": [1.18, 0.85, 1.05]}
    )

    periods = ["时段 1\n(3事件)", "时段 2\n(8事件)", "时段 3\n(4事件)", "时段 4\n(12事件)"]
    base_rate = [0.0906, 0.2276, 0.1083, 0.2855]
    ap_cnn = [0.1466, 0.3353, 0.2389, 0.2974]
    ap_logreg = [0.0847, 0.2354, 0.2946, 0.3138]
    ap_persist = [0.1051, 0.2372, 0.1308, 0.3120]

    px = np.arange(len(periods))
    ax1.bar(px, base_rate, width=0.44, color="#EBEBEB", edgecolor="#B0B0B0", lw=0.6, label="正例基准率", zorder=2)
    ax1.plot(px, ap_cnn, marker="o", lw=1.6, color=C_PRIMARY, label="CNN-BiLSTM", zorder=5)
    ax1.plot(px, ap_logreg, marker="s", lw=1.3, ls="--", color=C_DARK, label="Summary LogReg", zorder=4)
    ax1.plot(px, ap_persist, marker="^", lw=1.2, ls=":", color=C_GRAY, label="Binary Persistence", zorder=3)

    ax1.set_xticks(px)
    ax1.set_xticklabels(periods, fontsize=8.0)
    ax1.set_ylim(0.0, 0.45)
    ax1.set_ylabel("测试集 AP")
    ax1.set_title("(a) 四个独立时段的基率与 AP")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True, edgecolor="#CCCCCC")

    arch = ["CNN-BiLSTM", "AVH-Net"]
    temporal_ap = [0.3873, 0.3644]
    random_ap = [0.9979, 0.9889]
    rx = np.arange(len(arch))
    rw = 0.30
    r1 = ax2.bar(rx - rw / 2, temporal_ap, width=rw, color=C_PRIMARY, edgecolor=C_DARK, lw=0.6, label="严格时间留出")
    r2 = ax2.bar(rx + rw / 2, random_ap, width=rw, color=C_LIGHT, edgecolor=C_DARK, lw=0.6, hatch="//", label="随机窗口划分")

    for rect in list(r1) + list(r2):
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02,
                 f"{rect.get_height():.4f}", ha="center", va="bottom", fontsize=7.8, color=C_DARK)

    ax2.set_xticks(rx)
    ax2.set_xticklabels(arch, fontsize=8.2)
    ax2.set_ylim(0.0, 1.30)
    ax2.set_ylabel("同目标测试集 AP")
    ax2.set_title("(b) 时间划分与随机划分对比")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True, edgecolor="#CCCCCC")

    segs = ["三年主留出", "独立时段 1", "独立时段 2", "独立时段 3", "独立时段 4"]
    deltas = np.array([-0.0307, -0.0043, -0.0083, -0.0141, -0.0154])
    ci_low = np.array([-0.0442, -0.0193, -0.0175, -0.0345, -0.0370])
    ci_high = np.array([-0.0175, +0.0014, -0.0015, +0.0022, -0.0022])

    sy = np.arange(len(segs))
    ax3.barh(sy, deltas, height=0.50, color="#B8C7D9", edgecolor=C_DARK, lw=0.65)
    ax3.errorbar(deltas, sy, xerr=[deltas - ci_low, ci_high - deltas], fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=3.0)
    ax3.axvline(0.0, color=C_DARK, linestyle="--", linewidth=0.9)

    for i, d_val in enumerate(deltas):
        ax3.text(ci_low[i] - 0.0012, sy[i], f"{d_val:.4f}", ha="right", va="center", fontsize=7.6, color=C_DARK)

    ax3.set_yticks(sy)
    ax3.set_yticklabels(segs, fontsize=8.0)
    ax3.set_xlim(-0.057, 0.009)
    ax3.invert_yaxis()
    ax3.set_xlabel("1 小时输入延迟 $\\Delta$AP")
    ax3.set_title("(c) 1 小时输入延迟的影响")
    ax3.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_both(fig, "fig3_q2_failure_audit")


def main() -> None:
    make_fig1_q1_trace()
    make_fig2_q2_same_metric()
    make_fig3_q2_failure_audit()


if __name__ == "__main__":
    main()
