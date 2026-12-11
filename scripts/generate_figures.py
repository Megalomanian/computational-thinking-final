#!/usr/bin/env python3
"""
生成《计算思维 · 期末大作业》全套高分辨率矢量图（PDF + 300 DPI PNG）
===================================================================
包含：
1. fig1_q1_trace.pdf          : 第一问 12 小时微型实例的单调队列滑动检测与预算约束 DP 最优路径图
2. fig2_q2_same_metric.pdf    : 第二问与第一问在 Hacker News 三年留出集（3,191 窗口、38 事件）上的同指标对照图
3. fig3_q2_failure_audit.pdf  : 第二问智能方法的失效边界（跨期基率漂移、随机划分协议泄漏、1 小时延迟退化）
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 配置中文字体与学术出版级样式
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "MiSans", "SimHei", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.3,
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_NAVY = "#143B6D"
C_BLUE = "#1F77B4"
C_TEAL = "#179E89"
C_ORANGE = "#E67E22"
C_RED = "#C0392B"
C_GRAY = "#7F8C8D"
C_LIGHTGRAY = "#BDC3C7"
C_PURPLE = "#6C5CE7"


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[Generated] {stem}.pdf & {stem}.png")


# ═══ 图 1：第一问 12 小时微型实例执行过程与 DP 状态转移 ═══
def make_fig1_q1_trace() -> None:
    data = json.loads((RESULTS_DIR / "q1_trace.json").read_text(encoding="utf-8"))
    tau = data["parameters"]["tau"]
    st1 = data["stage1_trace"]
    st2 = data["stage2_dp"]

    t_arr = np.array([r["t"] for r in st1])
    bar_s = np.array([r["bar_s"] for r in st1])
    win_max = np.array([r["win_max"] for r in st1])
    dp_table = np.array(st2["dp_table"])  # shape (12, 3)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.38, 1.0]}
    )

    # --- (a) 左图：词典得分、单调队列窗口最大值与两类报警时刻对比 ---
    ax1.axvspan(4.6, 7.4, color="#FADBD8", alpha=0.45, label="持续高冲突区间 ($d \\geq 2$)")
    ax1.axvspan(8.6, 10.4, color="#FADBD8", alpha=0.45)
    ax1.axvspan(1.65, 2.35, color="#FCF3CF", alpha=0.7, label="孤立单小时噪声尖峰 ($t=2$)")

    ax1.bar(
        t_arr, bar_s, width=0.52, color="#5DADE2", edgecolor=C_NAVY,
        linewidth=0.8, alpha=0.85, label="箱级词典得分 $\\bar{s}_t$", zorder=3
    )
    ax1.plot(
        t_arr, win_max, color=C_NAVY, marker="o", markersize=4.8,
        linewidth=1.8, linestyle="-", label="单调队列窗口极值 ($L=3$)", zorder=4
    )
    ax1.axhline(tau, color=C_RED, linestyle="--", linewidth=1.3, label=f"风险阈值 $\\tau={tau:.2f}$", zorder=4)

    # 标注确认事件起始 o_6=1, o_10=1
    for e_idx, e_t in enumerate(st2["onsets"], start=1):
        ax1.scatter([e_t], [bar_s[e_t - 1] + 0.06], marker="*", s=135, color=C_RED, zorder=6)
        ax1.text(
            e_t, bar_s[e_t - 1] + 0.11, f"确认起始 $E_{e_idx}$\n($o_{{{e_t}}}=1$)",
            ha="center", va="bottom", fontsize=8.0, color=C_RED, fontweight="bold"
        )

    # 标注在线越线规则报警 vs 离线精确 DP 最优报警
    online_ts = [r["t"] for r in st1 if r["online_alarm"] == 1]
    for ot in online_ts:
        lbl = "在线越线触发（滞后/误报）" if ot == online_ts[0] else None
        ax1.scatter([ot], [-0.07], marker="^", s=70, color=C_ORANGE, zorder=6, clip_on=False, label=lbl)

    for idx_a, at in enumerate(st2["optimal_alarms"]):
        lbl = "预算 DP 最优决策点 $A^*$" if idx_a == 0 else None
        ax1.scatter([at], [-0.14], marker="D", s=62, color=C_TEAL, zorder=6, clip_on=False, label=lbl)
        ax1.annotate(
            f"$a_{idx_a+1}^*={at}$", (at, -0.14), xytext=(at + 0.32, -0.155),
            fontsize=8.0, color=C_TEAL, fontweight="bold", va="center"
        )

    # 标注 t=4 反讽漏检
    ax1.annotate(
        "反讽评论漏检\n($t=4,\\ \\bar{s}_4=0.375$)",
        xy=(4, 0.385), xytext=(3.35, 0.50),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        fontsize=7.6, color="#333333", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#BDC3C7", lw=0.6, alpha=0.94),
        zorder=7
    )

    ax1.set_xlim(0.3, 12.7)
    ax1.set_ylim(-0.22, 1.62)
    ax1.set_xticks(t_arr)
    ax1.set_xlabel("离散时间箱 $t$（小时）")
    ax1.set_ylabel("冲突风险得分")
    ax1.set_title("(a) 阶段一：词典计分、单调队列极值与事件确认")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2)

    # --- (b) 右图：阶段二 DP[t][k] 状态矩阵与最优回溯路径 ---
    im = ax2.imshow(dp_table.T, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=2.6)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("累计最优预警效用 $DP[t][k]$", fontsize=8.5)

    for t_i in range(12):
        for k_j in range(3):
            val = dp_table[t_i, k_j]
            txt_color = "white" if val >= 1.5 else "#1C2833"
            fw = "bold" if (t_i + 1, k_j) in [(3, 1), (7, 2), (12, 2)] else "normal"
            ax2.text(
                t_i, k_j, f"{val:.1f}", ha="center", va="center",
                color=txt_color, fontsize=8.2, fontweight=fw
            )

    # 绘制最优回溯转移高亮框与箭头: (0,0)->(3,1)->(4..6,1)->(7,2)->(12,2)
    highlight_cells = [(2, 1), (6, 2)]  # 0-based t index for t=3, k=1 and t=7, k=2
    for cx, cy in highlight_cells:
        rect = plt.Rectangle((cx - 0.46, cy - 0.44), 0.92, 0.88, fill=False, edgecolor=C_RED, linewidth=2.0, zorder=5)
        ax2.add_patch(rect)

    arrow1 = FancyArrowPatch((0.0, 0.0), (2.0, 1.0), connectionstyle="arc3,rad=0.2",
                             arrowstyle="->", mutation_scale=12, color=C_RED, lw=1.6, zorder=6)
    arrow2 = FancyArrowPatch((3.0, 1.0), (6.0, 2.0), connectionstyle="arc3,rad=0.2",
                             arrowstyle="->", mutation_scale=12, color=C_RED, lw=1.6, zorder=6)
    ax2.add_patch(arrow1)
    ax2.add_patch(arrow2)

    ax2.set_xticks(np.arange(12))
    ax2.set_xticklabels([str(i) for i in range(1, 13)])
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["$k=0$", "$k=1$", "$k=2$"])
    ax2.set_xlabel("决策时间箱 $t$（冷却期 $C=3$，覆盖跨度 $H=3$）")
    ax2.set_ylabel("已用报警预算上限 $k$")
    ax2.set_title("(b) 阶段二：预算约束动态规划表与最优转移")

    fig.tight_layout()
    save_both(fig, "fig1_q1_trace")


# ═══ 图 2：第二问与第一问在真实全站数据上的同指标对照（r11 冻结数据） ═══
def make_fig2_q2_same_metric() -> None:
    # 数据严格源自 LSTM_paper r11 表 5 与表 9（3,191 测试窗口，38 测试事件，验证预算 <=0.30 次/天）
    models = [
        "气候学常数基线\n(Climatology)",
        "二值阈值持续性*\n(第一问确定性越线规则)",
        "纯活动度逻辑回归\n(Activity LogReg)",
        "梯度提升树\n(XGBoost)",
        "连续当前冲突指数*\n(单时点无记忆打分)",
        "历史摘要逻辑回归\n(Summary LogReg)",
        "多分支门控网络\n(AVH-Net)",
        "卷积-双向长短期记忆\n(CNN-BiLSTM，第二问)",
    ]
    aps = [0.2297, 0.2631, 0.2762, 0.2887, 0.3154, 0.3342, 0.3644, 0.3873]
    colors = [
        C_LIGHTGRAY,
        C_ORANGE,
        "#95A5A6",
        "#7FB3D5",
        "#F39C12",
        "#5499C7",
        "#48C9B0",
        C_NAVY,
    ]
    # CNN-BiLSTM 严格显著占优（24h block bootstrap 95% CI > 0）的对比模型标记
    sig_star = [True, True, True, True, True, False, False, False]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.45), gridspec_kw={"width_ratios": [1.12, 1.18]}
    )

    # --- (a) 窗口级排序指标：平均精度 AP ---
    y_pos = np.arange(len(models))
    bars = ax1.barh(y_pos, aps, height=0.62, color=colors, edgecolor="#2C3E50", linewidth=0.7)
    ax1.axvline(0.2297, color=C_RED, linestyle="--", linewidth=1.1, label="测试集随机基准率 (0.2297)")

    for idx, (b, val, is_sig) in enumerate(zip(bars, aps, sig_star)):
        tag = f" {val:.4f}" + (" ★" if is_sig else "")
        fw = "bold" if idx in (1, 4, 7) else "normal"
        col = C_NAVY if idx == 7 else ("#B95800" if idx in (1, 4) else "#2C3E50")
        ax1.text(val + 0.004, b.get_y() + b.get_height() / 2, tag, va="center", fontsize=8.3, fontweight=fw, color=col)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=8.2)
    ax1.set_xlim(0.0, 0.465)
    ax1.set_xlabel("窗口级平均精度 AP（3,191 个时间留出窗口）")
    ax1.set_title("(a) 同一排序指标对照（★ 表示 CNN-BiLSTM 配对 95% CI > 0）")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # --- (b) 同一误报预算（<=0.30 次/天）下的 38 事件检出与物理提前量分层对照 ---
    cmp_names = [
        "二值阈值持续性\n(第一问硬阈值规则)",
        "纯活动度逻辑回归\n(仅评论量与周期)",
        "XGBoost\n(108 维统计树模型)",
        "连续当前指数\n(单箱无记忆阈值)",
        "CNN-BiLSTM\n(第二问时序智能预警)",
    ]
    # 总确认命中、早于首高命中、早于首高 >=6h 命中（均出自 r11 表 9，总事件数 38）
    hit_confirm = np.array([0, 15, 20, 24, 28])
    hit_pre_high = np.array([0, 11, 13, 11, 14])
    hit_lead_6h = np.array([0, 8, 8, 8, 10])
    far_labels = ["无合法工作点\n(单箱尖峰超预算)", "0.243 次/天\nFAR=0.688", "0.257 次/天\nFAR=0.636", "0.272 次/天\n首高中位 -1.0h", "0.250 次/天\n首高中位 +0.5h"]

    x = np.arange(len(cmp_names))
    w = 0.25
    b1 = ax2.bar(x - w, hit_confirm, width=w, color=C_NAVY, label="确认前总检出 (/38)")
    b2 = ax2.bar(x, hit_pre_high, width=w, color=C_TEAL, label="早于首高小时检出 (/38)")
    b3 = ax2.bar(x + w, hit_lead_6h, width=w, color=C_ORANGE, label="首高前 ≥6h 远期检出 (/38)")

    for bar_group in (b1, b2, b3):
        for rect in bar_group:
            h = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2, h + 0.55, f"{int(h)}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold"
            )

    for i, note in enumerate(far_labels):
        y_note = max(hit_confirm[i], 2) + 4.3 if i > 0 else 4.2
        ax2.text(
            x[i], y_note, note, ha="center", va="bottom", fontsize=7.3,
            color="#34495E", bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8F9F9", edgecolor="#D5D8DC", lw=0.7)
        )

    ax2.axhline(38, color=C_RED, linestyle=":", linewidth=1.0, label="测试集总确认事件数 (38)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cmp_names, fontsize=7.4)
    ax2.set_ylim(0, 43.0)
    ax2.set_ylabel("命中独立冲突事件数（个）")
    ax2.set_title("(b) 同一误报预算（≤0.30 次/天）下的事件检出与提前量")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.tight_layout()
    save_both(fig, "fig2_q2_same_metric")


# ═══ 图 3：第二问失效边界与协议审计（跨期漂移、随机划分泄漏、1h 延迟衰减） ═══
def make_fig3_q2_failure_audit() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.2, 4.05), gridspec_kw={"width_ratios": [1.22, 0.88, 1.08]}
    )

    # --- (a) RQ4 四个独立 9 个月时段的基率漂移与模型表现波动 ---
    periods = ["时段 1\n(20Q3, 3事件)", "时段 2\n(21Q2, 8事件)", "时段 3\n(22Q1, 4事件)", "时段 4\n(22Q4, 12事件)"]
    base_rate = [0.0906, 0.2276, 0.1083, 0.2855]
    ap_cnn = [0.1466, 0.3353, 0.2389, 0.2974]
    ap_logreg = [0.0847, 0.2354, 0.2946, 0.3138]
    ap_persist = [0.1051, 0.2372, 0.1308, 0.3120]

    px = np.arange(len(periods))
    ax1.bar(px, base_rate, width=0.46, color="#EAECEE", edgecolor="#ABB2B9", label="正例基准率（漂移 3.15×）", zorder=2)
    ax1.plot(px, ap_cnn, marker="o", lw=2.0, color=C_NAVY, label="CNN-BiLSTM（宏均 0.2545）", zorder=5)
    ax1.plot(px, ap_logreg, marker="s", lw=1.5, ls="--", color=C_TEAL, label="Summary LogReg（宏均 0.2321）", zorder=4)
    ax1.plot(px, ap_persist, marker="^", lw=1.4, ls=":", color=C_ORANGE, label="二值持续性（宏均 0.1963）", zorder=3)

    ax1.annotate(
        "少事件/高基率时段\n线性模型局部反超",
        xy=(2, 0.2946), xytext=(2.42, 0.372),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
        fontsize=7.4, color="#117864", fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#A3E4D7", lw=0.6, alpha=0.95)
    )
    ax1.set_xticks(px)
    ax1.set_xticklabels(periods, fontsize=8.0)
    ax1.set_ylim(0.0, 0.495)
    ax1.set_ylabel("测试集平均精度 AP")
    ax1.set_title("(a) 概念漂移与跨期基率剧变")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.95)

    # --- (b) RQ5 同目标随机窗口划分泄漏审计 ---
    arch = ["CNN-BiLSTM", "AVH-Net"]
    temporal_ap = [0.3873, 0.3644]
    random_ap = [0.9979, 0.9889]
    rx = np.arange(len(arch))
    rw = 0.32
    r1 = ax2.bar(rx - rw / 2, temporal_ap, width=rw, color=C_NAVY, label="严格时间留出（真实泛化）")
    r2 = ax2.bar(rx + rw / 2, random_ap, width=rw, color=C_RED, alpha=0.88, label="随机窗口划分（重叠泄漏）")

    for rect in r1:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02,
                 f"{rect.get_height():.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)
    for rect in r2:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02,
                 f"{rect.get_height():.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)

    ax2.annotate(
        "重叠窗口记忆\n虚高 +0.6106",
        xy=(0.16, 0.86), xytext=(0.48, 0.58),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
        fontsize=7.5, color=C_RED, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#F5B7B1", lw=0.7, alpha=0.95)
    )
    ax2.set_xticks(rx)
    ax2.set_xticklabels(arch, fontsize=8.5)
    ax2.set_ylim(0.0, 1.25)
    ax2.set_ylabel("同目标测试集 AP")
    ax2.set_title("(b) 随机划分协议泄漏对比")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.95)

    # --- (c) RQ5 1 小时输入延迟退化审计 ---
    segs = ["三年主留出*", "独立时段 1", "独立时段 2*", "独立时段 3", "独立时段 4*"]
    deltas = np.array([-0.0307, -0.0043, -0.0083, -0.0141, -0.0154])
    ci_low = np.array([-0.0442, -0.0193, -0.0175, -0.0345, -0.0370])
    ci_high = np.array([-0.0175, +0.0014, -0.0015, +0.0022, -0.0022])

    sy = np.arange(len(segs))
    bar_cols = [C_RED if hi < 0 else C_ORANGE for hi in ci_high]
    ax3.barh(sy, deltas, height=0.52, color=bar_cols, alpha=0.85, edgecolor="#2C3E50", lw=0.7)
    err_left = deltas - ci_low
    err_right = ci_high - deltas
    ax3.errorbar(deltas, sy, xerr=[err_left, err_right], fmt="none", ecolor="#1C2833", elinewidth=1.2, capsize=3.5)
    ax3.axvline(0.0, color="#2C3E50", linestyle="--", linewidth=1.0)

    for i, d_val in enumerate(deltas):
        ax3.text(ci_low[i] - 0.0012, sy[i], f"{d_val:.4f}", ha="right", va="center", fontsize=7.8, fontweight="bold")

    ax3.set_yticks(sy)
    ax3.set_yticklabels(segs, fontsize=8.2)
    ax3.set_xlim(-0.057, 0.009)
    ax3.invert_yaxis()
    ax3.set_xlabel("1 小时输入延迟导致的 $\\Delta$AP（延迟 $-$ 及时）")
    ax3.set_title("(c) 流式管道 1 小时延迟敏感性")
    ax3.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_both(fig, "fig3_q2_failure_audit")


def main() -> None:
    make_fig1_q1_trace()
    make_fig2_q2_same_metric()
    make_fig3_q2_failure_audit()


if __name__ == "__main__":
    main()
