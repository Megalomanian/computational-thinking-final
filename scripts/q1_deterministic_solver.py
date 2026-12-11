#!/usr/bin/env python3
"""
第一问（让它可计算）：确定性词典计分、单调队列滑动窗口检测与预算约束动态规划最优预警调度
===================================================================================
本脚本实现期末大作业第一问的双阶段精确算法，并在 T=12 小时的微型评论流实例上输出完整执行轨迹（Trace），
将结果保存至 results/q1_trace.json 供论文表格与可视化脚本直接调用，确保所有数值 100% 可复现。
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. 静态冲突词表与固定正权重字典 W: V -> R_{>0}
LEXICON: dict[str, float] = {
    "idiot": 0.45,
    "stupid": 0.35,
    "trash": 0.40,
    "garbage": 0.40,
    "liar": 0.45,
    "fraud": 0.50,
    "toxic": 0.35,
    "hate": 0.35,
    "scam": 0.45,
    "shut_up": 0.45,
    "nonsense": 0.25,
    "ridiculous": 0.20,
    "broken": 0.15,
    "wrong": 0.15,
}

# 2. T=12 小时微型评论流实例（每箱 4 条已分词评论，体现：平稳期、单小时噪声尖峰、两次持续冲突事件、以及反讽漏检案例）
TOY_STREAM: dict[int, list[list[str]]] = {
    1: [
        ["nice", "release", "clean", "code"],
        ["thanks", "for", "sharing", "benchmark"],
        ["minor", "wrong", "typo", "docs"],
        ["good", "latency", "numbers"],
    ],
    2: [
        # t=2: 孤立单小时突发尖峰（如个别刷屏账号攻击，随后平息，不应确认为持续事件）
        ["idiot", "trash", "garbage"],
        ["stupid", "nonsense", "post"],
        ["normal", "discussion", "here"],
        ["agree", "with", "author"],
    ],
    3: [
        ["back", "to", "technical", "details"],
        ["memory", "layout", "looks", "fine"],
        ["broken", "link", "fixed"],
        ["helpful", "explanation"],
    ],
    4: [
        # t=4: 潜伏升温期（表面词频尚未越阈，或含反讽 "brilliant genius breaking everything"）
        ["ridiculous", "claim", "wrong", "data"],
        ["nonsense", "comparison", "broken"],
        ["oh", "brilliant", "genius", "move"],  # 反讽：词典得分为 0（体现第一问舍弃语境的局限）
        ["check", "section", "three"],
    ],
    5: [
        # t=5: 事件 E1 第 1 个高值小时
        ["liar", "fraud", "benchmark"],
        ["stupid", "garbage", "conclusion"],
        ["ridiculous", "nonsense"],
        ["wait", "for", "reproduction"],
    ],
    6: [
        # t=6: 事件 E1 第 2 个连续高值小时 -> d=2 确认事件起始 o_6 = 1！
        ["idiot", "shut_up", "liar"],
        ["toxic", "trash", "thread"],
        ["scam", "fraud", "project"],
        ["moderators", "please", "check"],
    ],
    7: [
        # t=7: 事件 E1 延续高值（z_7=1，非新起始 o_7=0）
        ["garbage", "stupid", "response"],
        ["hate", "toxic", "attitude"],
        ["wrong", "broken", "logic"],
        ["stepping", "away"],
    ],
    8: [
        # t=8: 暂时回落期
        ["thread", "cooled", "down"],
        ["summary", "of", "patch"],
        ["wrong", "flag", "removed"],
        ["thanks", "for", "clarifying"],
    ],
    9: [
        # t=9: 事件 E2 第 1 个高值小时
        ["scam", "liar", "pricing"],
        ["trash", "fraud", "update"],
        ["ridiculous", "policy"],
        ["users", "are", "leaving"],
    ],
    10: [
        # t=10: 事件 E2 第 2 个连续高值小时 -> d=2 确认事件起始 o_10 = 1！
        ["idiot", "stupid", "management"],
        ["garbage", "toxic", "scam"],
        ["hate", "shut_up", "nonsense"],
        ["fork", "the", "repo"],
    ],
    11: [
        ["official", "apology", "posted"],
        ["broken", "migration", "reverted"],
        ["fair", "response"],
        ["issue", "closed"],
    ],
    12: [
        ["clean", "patch", "merged"],
        ["tests", "passing", "now"],
        ["good", "postmortem"],
        ["moving", "on"],
    ],
}


def score_stream_lexicon(
    stream: dict[int, list[list[str]]],
    lexicon: dict[str, float],
    rho: float = 0.50,
) -> list[dict[str, Any]]:
    """
    确定性词典哈希查表计分与高分尾部聚合：
    对每条评论计算 s_{t,i} = min(1.0, sum_{w in x_{t,i}} W(w))，
    取箱内前 m_t = ceil(rho * n_t) 条高分评论的均值作为箱级冲突分 bar_s_t。
    （微型实例每箱 n_t=4，取 rho=0.50 即前 2 条均值以便手算展示；全站实证中 n_t≈353，取 rho=0.15）
    """
    records = []
    for t in sorted(stream.keys()):
        comments = stream[t]
        c_scores = []
        for tokens in comments:
            raw = sum(lexicon.get(tok, 0.0) for tok in tokens)
            c_scores.append(round(min(1.0, raw), 4))
        sorted_scores = sorted(c_scores, reverse=True)
        m_t = max(1, math.ceil(rho * len(sorted_scores)))
        bar_s = round(sum(sorted_scores[:m_t]) / m_t, 4)
        records.append({
            "t": t,
            "n_t": len(comments),
            "comment_scores": c_scores,
            "top_m_scores": sorted_scores[:m_t],
            "bar_s": bar_s,
        })
    return records


def stage1_sliding_detector(
    hourly_scores: list[float],
    tau: float = 0.60,
    L: int = 3,
    d: int = 2,
    C: int = 3,
) -> list[dict[str, Any]]:
    """
    阶段一（在线确定性扫描，时间复杂度 O(T)，空间复杂度 O(L)）：
    1. 使用单调递减双端队列（Monotonic Deque）在 O(1) 均摊时间内维护窗口 [t-L+1, t] 的最大值；
    2. 维护前缀和数组在 O(1) 时间内计算滑动窗口均值；
    3. 维护连续越阈计数器 u_t，精确判定持续高值态 z_t = I[u_t >= d] 与确认事件起始 o_t = z_t * (1 - z_{t-1})；
    4. 同时记录因果在线越线报警规则（当 bar_s_t >= tau 且距上次在线报警 >= C 时立即报警）的行为。
    """
    dq: deque[int] = deque()  # 存储下标 idx (0-based)，保持对应 hourly_scores 单调递减
    prefix = [0.0]
    u_prev = 0
    z_prev = 0
    last_online_alarm = -10**9

    trace = []
    for idx, s_val in enumerate(hourly_scores):
        t = idx + 1
        prefix.append(prefix[-1] + s_val)

        # 弹出滑出左边界 idx - L 的队首元素
        while dq and dq[0] <= idx - L:
            dq.popleft()
        # 弹出队尾所有小于等于当前值 s_val 的元素，维持单调递减性
        while dq and hourly_scores[dq[-1]] <= s_val:
            dq.pop()
        dq.append(idx)

        win_left = max(0, idx - L + 1)
        win_len = idx - win_left + 1
        win_max = round(hourly_scores[dq[0]], 4)
        win_mean = round((prefix[idx + 1] - prefix[win_left]) / win_len, 4)

        b_t = 1 if s_val >= tau else 0
        u_t = (u_prev + 1) if b_t == 1 else 0
        z_t = 1 if u_t >= d else 0
        o_t = 1 if (z_t == 1 and z_prev == 0) else 0

        # 在线确定性阈值触发（带冷却期 C）
        online_alarm = 0
        if b_t == 1 and (t - last_online_alarm >= C):
            online_alarm = 1
            last_online_alarm = t

        trace.append({
            "t": t,
            "bar_s": s_val,
            "deque_indices_1based": [i + 1 for i in dq],
            "win_max": win_max,
            "win_mean": win_mean,
            "b_t": b_t,
            "u_t": u_t,
            "z_t": z_t,
            "o_t": o_t,
            "online_alarm": online_alarm,
        })
        u_prev = u_t
        z_prev = z_t

    return trace


def stage2_exact_budget_dp(
    onsets: list[int],
    T: int,
    H: int = 3,
    C: int = 3,
    K: int = 2,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """
    阶段二（预算与冷却约束下的精确一维动态规划，时间复杂度 O(T * K)）：
    定理保证：当冷却期 C >= 预测期跨度 H 时，任意合法报警序列 a_1 < a_2 < ... < a_k (a_{j+1} - a_j >= C)
    对应的未来有效覆盖区间 (a_j, a_j + H] 两两严格不交，因此局部收益 g(t) 具有精确可加性与无后效性！

    收益定义：在时刻 t 决策（物理报警时刻 t_alarm = t+1，有效预测覆盖区间 e in [t+1, min(T, t+H)]）：
      g(t) = sum_{e in O cap (t, t+H]} (1.0 + alpha * (e - (t + 1)))
    其中整数部分统计命中的确认事件数，小数部分 alpha*(e - t - 1) 在同等命中数下精确最大化物理提前量！
    """
    assert C >= H, "冷却期 C >= H 是覆盖区间两两不交、保证一维 DP 精确最优子结构的充要条件"
    onset_set = set(onsets)

    # 计算每个时刻 t = 1..T 的局部提前预警收益 g(t)
    g = [0.0] * (T + 1)
    covered_by_t: dict[int, list[int]] = {}
    for t in range(1, T + 1):
        hits = [e for e in range(t + 1, min(T, t + H) + 1) if e in onset_set]
        covered_by_t[t] = hits
        g[t] = round(sum(1.0 + alpha * (e - (t + 1)) for e in hits), 4)

    # DP 表：dp[t][k] 表示前 t 个小时箱内最多使用 k 次报警的最大总收益
    dp = [[0.0] * (K + 1) for _ in range(T + 1)]
    take = [[False] * (K + 1) for _ in range(T + 1)]

    for t in range(1, T + 1):
        prev_t = max(0, t - C)
        for k in range(1, K + 1):
            not_fire = dp[t - 1][k]
            fire = round(dp[prev_t][k - 1] + g[t], 4)
            # 严格大于时才触发报警，避免在 g(t)=0 的空白时刻浪费报警预算
            if g[t] > 0 and fire > not_fire + 1e-9:
                dp[t][k] = fire
                take[t][k] = True
            else:
                dp[t][k] = not_fire
                take[t][k] = False

    # 回溯最优报警集合 A*
    alarms: list[int] = []
    curr_t, curr_k = T, K
    while curr_t >= 1 and curr_k >= 1:
        if take[curr_t][curr_k]:
            alarms.append(curr_t)
            curr_t = max(0, curr_t - C)
            curr_k -= 1
        else:
            curr_t -= 1
    alarms.reverse()

    return {
        "T": T,
        "H": H,
        "C": C,
        "K": K,
        "alpha": alpha,
        "onsets": onsets,
        "g": g[1:],
        "covered_by_t": {str(k): v for k, v in covered_by_t.items() if v},
        "dp_table": [row for row in dp[1:]],
        "optimal_alarms": alarms,
        "optimal_value": dp[T][K],
    }


def main() -> None:
    tau = 0.60
    L, d, H, C, K = 3, 2, 3, 3, 2

    scored = score_stream_lexicon(TOY_STREAM, LEXICON, rho=0.50)
    hourly_scores = [r["bar_s"] for r in scored]

    stage1 = stage1_sliding_detector(hourly_scores, tau=tau, L=L, d=d, C=C)
    onsets = [row["t"] for row in stage1 if row["o_t"] == 1]

    stage2 = stage2_exact_budget_dp(onsets=onsets, T=len(hourly_scores), H=H, C=C, K=K, alpha=0.10)

    payload = {
        "parameters": {"tau": tau, "L": L, "d": d, "H": H, "C": C, "K": K, "rho_toy": 0.50},
        "scoring": scored,
        "stage1_trace": stage1,
        "stage2_dp": stage2,
    }
    out_path = OUT_DIR / "q1_trace.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 第一问 12 小时实例执行摘要 ===")
    print(f"参数: tau={tau}, L={L}, d={d}, H={H}, C={C}, K={K}")
    print("各箱得分 bar_s_t:", hourly_scores)
    print("确认持续事件起始时刻 O:", onsets)
    online_alarms = [row["t"] for row in stage1 if row["online_alarm"] == 1]
    print("阶段1 在线越线规则报警时刻:", online_alarms, "(注：t=2 为孤立尖峰误报，t=5/t=9 均为越线后滞后触发)")
    print("阶段2 离线精确 DP 最优报警时刻 A*:", stage2["optimal_alarms"], f"(总效用 = {stage2['optimal_value']})")
    print(f"已保存完整追踪数据至: {out_path}")


if __name__ == "__main__":
    main()
