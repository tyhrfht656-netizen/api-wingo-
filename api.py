"""
WinGo 30S - Bộ API & Thuật Toán Phân Tích 56 Cầu, Nhịp Đơn, Chuỗi Nhịp & Thống Kê
Tách trực tiếp từ giao diện HTML sang Python (Flask + CORS) để chạy trên VPS / Render / GitHub.
Cài đặt: pip install flask flask-cors requests
Chạy: python api_engine.py
"""

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests
from flask import Flask, jsonify, request
from flask_cors import CORS

LON = "LON"
NHO = "NHO"

WINGO_STATE_URL = "https://draw.ar-lottery01.com/WinGo/WinGo_30S.json?ts={ts}"
WINGO_HISTORY_URL = (
    "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json"
    "?pageNo={page_no}&pageSize={page_size}&ts={ts}"
)

STATE_FILE = os.environ.get("WINGO_STATE_FILE", "wingo_learner_state.json")

app = Flask(__name__)
CORS(app)


# ==============================================================================
# QUẢN LÝ TRẠNG THÁI LƯU TRỮ (LỊCH SỬ & TRỌNG SỐ TỰ HỌC)
# ==============================================================================
def create_default_methods() -> Dict[str, Dict[str, Any]]:
    return {
        "roads56": {"w": 1.0, "wins": 0, "total": 0},
        "singleRhythm": {"w": 1.0, "wins": 0, "total": 0},
        "chainStruct": {"w": 1.0, "wins": 0, "total": 0},
        "markov": {"w": 1.0, "wins": 0, "total": 0},
        "momentum": {"w": 1.0, "wins": 0, "total": 0},
        "meanRev": {"w": 1.0, "wins": 0, "total": 0},
        "ngram": {"w": 1.0, "wins": 0, "total": 0},
        "bigEye": {"w": 1.0, "wins": 0, "total": 0},
    }


def create_default_state() -> Dict[str, Any]:
    return {
        "settled_history": [],
        "eval_history": [],
        "last_seen_settled_key": "",
        "active_prediction": None,
        "learner": {
            "roads": {},
            "chains": {},
            "methods": create_default_methods(),
            "lossStreak": 0,
        },
    }


def load_state() -> Dict[str, Any]:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                base = create_default_state()
                base.update(data)
                learner = base.get("learner") or {}
                methods = create_default_methods()
                methods.update(learner.get("methods") or {})
                learner["methods"] = methods
                base["learner"] = learner
                return base
        except Exception:
            pass
    return create_default_state()


def save_state(state: Dict[str, Any]) -> None:
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


APP_STATE = load_state()


# ==============================================================================
# TIỆN ÍCH CHUỖI & KHỐI NHỊP (LỚN / NHỎ)
# ==============================================================================
def encode_blocks(seq: List[str]) -> List[Tuple[str, int]]:
    if not seq:
        return []
    blocks: List[Tuple[str, int]] = []
    cur_side = seq[0]
    cur_len = 1
    for item in seq[1:]:
        if item == cur_side:
            cur_len += 1
        else:
            blocks.append((cur_side, cur_len))
            cur_side = item
            cur_len = 1
    blocks.append((cur_side, cur_len))
    return blocks


def opp(side: str) -> str:
    return NHO if side == LON else LON


def vi(side: str) -> str:
    if side == LON:
        return "Lớn"
    if side == NHO:
        return "Nhỏ"
    return "Chờ"


def short_code(side: str) -> str:
    return "L" if side == LON else "N"


def last_lens(bl: List[Tuple[str, int]], n: int) -> List[int]:
    return [b[1] for b in bl[-n:]]


def calc_sequence_entropy(seq: List[str]) -> float:
    if len(seq) < 4:
        return 0.5
    win = seq[-16:]
    p_l = sum(1 for x in win if x == LON) / len(win)
    p_n = 1.0 - p_l
    h = 0.0
    if p_l > 0:
        h -= p_l * math.log2(p_l)
    if p_n > 0:
        h -= p_n * math.log2(p_n)
    return max(0.0, min(1.0, h))


# ==============================================================================
# PHÂN TÍCH TỪNG NHỊP CẦU (SINGLE ROAD RHYTHM ENGINE)
# ==============================================================================
def analyze_single_road_rhythm(seq: List[str], blocks: List[Tuple[str, int]]) -> Dict[str, Any]:
    if not seq or not blocks:
        return {
            "rhythmCode": "Chờ nhịp",
            "phaseLabel": "Chờ mở nhịp",
            "group": "balanced",
            "side": LON,
            "pLon": 0.5,
            "conf": 0.5,
        }

    cur_side, cur_len = blocks[-1]
    prev1_len = blocks[-2][1] if len(blocks) >= 2 else None
    prev2_len = blocks[-3][1] if len(blocks) >= 3 else None

    same_len_continue = 0
    same_len_break = 0
    for i in range(len(blocks) - 1):
        if blocks[i][1] == cur_len:
            next_block = blocks[i + 1]
            if cur_len == 1:
                if next_block[1] == 1:
                    same_len_continue += 1
                else:
                    same_len_break += 1
            else:
                if blocks[i][1] > cur_len:
                    same_len_continue += 1
                else:
                    same_len_break += 1

    rhythm_code = f"Nhịp {cur_len}"
    phase_label = f"Tay {cur_len}"
    group = "balanced"
    side = cur_side
    strength = 0.56

    if cur_len == 1:
        if prev1_len == 1:
            rhythm_code = "Nhịp 1-1 Đảo"
            phase_label = "Khung 1-1 bền" if prev2_len == 1 else "Vào nhịp 1-1"
            group = "chop"
            side = opp(cur_side)
            strength = 0.625 if prev2_len == 1 else 0.595
        elif prev1_len == 2:
            rhythm_code = "Nhịp Mở Đôi (2->1)"
            phase_label = "Chờ khóa đôi 2-2"
            group = "pattern"
            side = cur_side
            strength = 0.605
        elif prev1_len is not None and prev1_len >= 3:
            rhythm_code = "Nhịp Xả Sau Gãy"
            phase_label = f"Sau nhịp {prev1_len}"
            group = "chop"
            side = opp(cur_side)
            strength = 0.585
        else:
            rhythm_code = "Nhịp Đơn Tay 1"
            phase_label = "Mở nhịp đơn"
            group = "chop"
            side = opp(cur_side)
            strength = 0.57
    elif cur_len == 2:
        if prev1_len == 2:
            rhythm_code = "Nhịp Đôi Chạm Đỉnh (2-2)"
            phase_label = "Chuẩn bị cắt đôi"
            group = "chop"
            side = opp(cur_side)
            strength = 0.61
        elif prev1_len == 1:
            rhythm_code = "Nhịp Nâng Lên 2 (1->2)"
            phase_label = "Nhịp bước 2"
            group = "pattern"
            side = opp(cur_side) if prev2_len == 2 else cur_side
            strength = 0.585
        else:
            rhythm_code = "Nhịp Đôi Khởi Bệt"
            phase_label = "Tay 2/3 bệt"
            group = "trend"
            side = cur_side
            strength = 0.595
    elif cur_len == 3:
        rhythm_code = "Bệt 3 Tay"
        phase_label = "Chớm bệt 3 đẹp"
        group = "trend"
        side = cur_side
        strength = 0.62
    elif cur_len == 4:
        rhythm_code = "Bệt 4 Tay"
        phase_label = "Khung bệt 4 tay"
        group = "trend"
        side = cur_side
        strength = 0.63
    elif 5 <= cur_len <= 6:
        rhythm_code = f"Bệt {cur_len} Tay (Khung 4-6)"
        phase_label = f"Duy trì nhịp {cur_len}"
        group = "trend"
        side = cur_side
        strength = 0.62 if cur_len == 5 else 0.60
    elif 7 <= cur_len <= 9:
        rhythm_code = f"Khuôn Bệt {cur_len} Tay (4-7)"
        phase_label = "Vùng bệt sâu"
        group = "trend"
        side = cur_side
        strength = 0.585
    else:
        rhythm_code = f"Nhịp Đỉnh Rồng ({cur_len} tay)"
        phase_label = "Canh bẻ đỉnh"
        group = "chop"
        side = opp(cur_side)
        strength = 0.595

    total_sample = same_len_continue + same_len_break
    if total_sample >= 3:
        cont_rate = same_len_continue / total_sample
        if cont_rate >= 0.66:
            side = cur_side
            strength = min(0.68, strength + 0.025)
            phase_label += f" • Nối {round(cont_rate * 100)}%"
        elif cont_rate <= 0.34:
            side = opp(cur_side)
            strength = min(0.68, strength + 0.025)
            phase_label += f" • Bẻ {round((1 - cont_rate) * 100)}%"

    return {
        "rhythmCode": rhythm_code,
        "phaseLabel": phase_label,
        "group": group,
        "side": side,
        "pLon": strength if side == LON else (1.0 - strength),
        "conf": strength,
    }


# ==============================================================================
# PHÂN TÍCH TỪNG DẠNG CHUỖI NHỊP (CHAIN STRUCTURE ENGINE)
# ==============================================================================
def analyze_chain_structures(
    seq: List[str], blocks: List[Tuple[str, int]], learner_chains: Dict[str, Any]
) -> Dict[str, Any]:
    if len(seq) < 4 or not blocks:
        return {
            "chainKey": "chain_init",
            "chainName": "Chuỗi Khởi Tạo",
            "rhythmSummary": "Chờ đủ chuỗi",
            "group": "balanced",
            "side": LON,
            "pLon": 0.5,
            "conf": 0.5,
            "entropy": 0.5,
        }

    last_side, streak_len = blocks[-1]
    entropy = calc_sequence_entropy(seq)
    win16 = seq[-16:]
    switches = sum(1 for i in range(1, len(win16)) if win16[i] != win16[i - 1])
    chop_ratio = switches / max(1, len(win16) - 1)
    recent_blocks = blocks[-6:]
    avg_block_len = sum(b[1] for b in recent_blocks) / max(1, len(recent_blocks))

    candidates: List[Dict[str, Any]] = []

    if streak_len >= 3 or (avg_block_len >= 2.6 and chop_ratio <= 0.42):
        is_overextended = streak_len >= 10
        side = opp(last_side) if is_overextended else last_side
        conf = 0.59 if is_overextended else min(0.66, 0.58 + min(0.06, streak_len * 0.01))
        c_name = "Chuỗi Bệt 3 Tay" if streak_len == 3 else ("Chuỗi Bệt 4 Tay" if streak_len == 4 else "Chuỗi Bệt")
        candidates.append({
            "chainKey": "chain_bet",
            "chainName": c_name,
            "rhythmSummary": f"Bệt dài {streak_len} -> Bẻ" if is_overextended else f"Bệt {streak_len} tay ({vi(last_side)})",
            "group": "chop" if is_overextended else "trend",
            "side": side,
            "conf": conf,
            "score": 1.35 if streak_len >= 3 else 1.05,
        })

    ones_in_last5 = sum(1 for b in blocks[-5:] if b[1] == 1)
    if chop_ratio >= 0.68 or ones_in_last5 >= 4:
        is_long_chop = len(blocks) >= 7 and all(b[1] == 1 for b in blocks[-7:])
        side = last_side if is_long_chop else opp(last_side)
        conf = 0.575 if is_long_chop else min(0.65, 0.58 + chop_ratio * 0.06)
        candidates.append({
            "chainKey": "chain_chop_11",
            "chainName": "Chuỗi Đảo 1-1",
            "rhythmSummary": "1-1 dài >=7 -> Đảo" if is_long_chop else f"Đảo 1-1 ({round(chop_ratio * 100)}%)",
            "group": "trend" if is_long_chop else "chop",
            "side": side,
            "conf": conf,
            "score": 1.32 if ones_in_last5 >= 4 else 1.05,
        })

    twos_in_last4 = sum(1 for b in blocks[-4:] if b[1] == 2)
    if twos_in_last4 >= 2 or (len(blocks) >= 2 and blocks[-2][1] == 2 and streak_len <= 2):
        side = last_side if streak_len == 1 else opp(last_side)
        candidates.append({
            "chainKey": "chain_pair_22",
            "chainName": "Chuỗi Đôi 2-2",
            "rhythmSummary": "Nối cặp đôi 2-2" if streak_len == 1 else "Cắt cặp đôi 2-2",
            "group": "pattern",
            "side": side,
            "conf": 0.605,
            "score": 1.28 if twos_in_last4 >= 2 else 1.02,
        })

    if len(blocks) >= 3:
        l3 = last_lens(blocks, 3)
        if l3 in ([1, 2, 1], [2, 1, 2], [1, 3, 1], [3, 1, 3], [1, 2, 2], [2, 2, 1]):
            side = last_side if l3 == [2, 2, 1] else opp(last_side)
            candidates.append({
                "chainKey": "chain_skew",
                "chainName": "Chuỗi Nhịp Lệch",
                "rhythmSummary": f"Nhịp {'-'.join(map(str, l3))}",
                "group": "pattern",
                "side": side,
                "conf": 0.595,
                "score": 1.18,
            })

        ascending = l3[0] < l3[1] and l3[1] <= l3[2]
        descending = l3[0] > l3[1] and l3[1] > l3[2]
        if ascending or descending:
            side = last_side if ascending else opp(last_side)
            candidates.append({
                "chainKey": "chain_wave",
                "chainName": "Chuỗi Bậc Thang" if ascending else "Chuỗi Sóng Lùi",
                "rhythmSummary": f"Dải {'-'.join(map(str, l3))}",
                "group": "trend" if ascending else "chop",
                "side": side,
                "conf": 0.585,
                "score": 1.12,
            })

    if len(blocks) >= 4:
        l4 = last_lens(blocks, 4)
        if l4[0] == l4[3] and l4[1] == l4[2]:
            candidates.append({
                "chainKey": "chain_mirror",
                "chainName": "Khuôn Gương Đối Xứng",
                "rhythmSummary": f"Khuôn {'-'.join(map(str, l4))}",
                "group": "pattern",
                "side": opp(last_side),
                "conf": 0.595,
                "score": 1.16,
            })

    if len(seq) >= 6 and seq[-3:] == seq[-6:-3]:
        candidates.append({
            "chainKey": "chain_cycle",
            "chainName": "Chuỗi Lặp Chu Kỳ",
            "rhythmSummary": "Lặp chu kỳ 3 tay",
            "group": "pattern",
            "side": seq[-3],
            "conf": 0.59,
            "score": 1.14,
        })

    if not candidates:
        tail8 = seq[-8:]
        l8 = sum(1 for x in tail8 if x == LON)
        is_chaotic = entropy >= 0.92 and 0.45 <= chop_ratio <= 0.65
        dom_side = opp(last_side) if is_chaotic else (last_side if l8 == 4 else (LON if l8 > 4 else NHO))
        return {
            "chainKey": "chain_chaotic" if is_chaotic else "chain_mixed",
            "chainName": "Cầu Loạn Biến Động" if is_chaotic else "Chuỗi Hỗn Hợp",
            "rhythmSummary": f"Loạn nhịp (H={entropy:.2f})" if is_chaotic else f"Biên {l8}/8 Lớn",
            "group": "chop" if is_chaotic else "balanced",
            "side": dom_side,
            "pLon": 0.565 if dom_side == LON else 0.435,
            "conf": 0.565,
            "entropy": entropy,
        }

    best = candidates[0]
    best_val = -1.0
    for c in candidates:
        c_mem = learner_chains.get(c["chainKey"])
        c_mult = (
            max(0.65, min(1.5, 0.75 + (c_mem["wins"] / c_mem["total"]) * 0.75))
            if c_mem and c_mem.get("total", 0) > 0
            else 1.0
        )
        val = c["score"] * c["conf"] * c_mult
        if val > best_val:
            best_val = val
            best = c

    noise_penalty = 0.015 if entropy > 0.96 else 0.0
    final_conf = max(0.53, best["conf"] - noise_penalty)

    return {
        "chainKey": best["chainKey"],
        "chainName": best["chainName"],
        "rhythmSummary": best["rhythmSummary"],
        "group": best["group"],
        "side": best["side"],
        "pLon": final_conf if best["side"] == LON else (1.0 - final_conf),
        "conf": final_conf,
        "entropy": entropy,
    }


# ==============================================================================
# KHO 56 MẪU CẦU TOÀN DIỆN
# ==============================================================================
def _match_r11(seq: List[str], bl: List[Tuple[str, int]]) -> bool:
    if len(seq) < 6:
        return False
    s = seq[-6:]
    return sum(1 for i in range(1, len(s)) if s[i] != s[i - 1]) >= 4


def _match_r49(seq: List[str], bl: List[Tuple[str, int]]) -> bool:
    if len(seq) < 7:
        return False
    pat = seq[-3:]
    return any(seq[i : i + 3] == pat for i in range(len(seq) - 6))


def _next_r49(seq: List[str], bl: List[Tuple[str, int]]) -> str:
    pat = seq[-3:]
    v_l, v_n = 0, 0
    for i in range(len(seq) - 3):
        if seq[i : i + 3] == pat:
            if seq[i + 3] == LON:
                v_l += 1
            else:
                v_n += 1
    if v_l == v_n:
        return opp(seq[-1])
    return LON if v_l > v_n else NHO


def _match_r50(seq: List[str], bl: List[Tuple[str, int]]) -> bool:
    if len(seq) < 9:
        return False
    pat = seq[-4:]
    return any(seq[i : i + 4] == pat for i in range(len(seq) - 8))


def _next_r50(seq: List[str], bl: List[Tuple[str, int]]) -> str:
    pat = seq[-4:]
    v_l, v_n = 0, 0
    for i in range(len(seq) - 4):
        if seq[i : i + 4] == pat:
            if seq[i + 4] == LON:
                v_l += 1
            else:
                v_n += 1
    if v_l == v_n:
        return opp(seq[-1])
    return LON if v_l > v_n else NHO


def _match_r55(seq: List[str], bl: List[Tuple[str, int]]) -> bool:
    if len(seq) < 8 or len(bl) < 4:
        return False
    h = calc_sequence_entropy(seq)
    l4 = last_lens(bl, 4)
    return h >= 0.9 and l4 != [1, 1, 1, 1] and any(x >= 2 for x in l4)


ALL_56_ROADS = [
    {"id": "r01_bet_2_to_3", "code": "Bệt Khởi 2->3", "group": "trend", "weight": 0.22, "base_strength": 0.59,
     "match": lambda s, bl: len(bl) >= 2 and bl[-1][1] == 2 and bl[-2][1] != 2, "next_side": lambda s, bl: s[-1]},
    {"id": "r02_bet_3_tay", "code": "Bệt 3 Tay Chuẩn", "group": "trend", "weight": 0.28, "base_strength": 0.62,
     "match": lambda s, bl: len(bl) >= 1 and bl[-1][1] == 3, "next_side": lambda s, bl: s[-1]},
    {"id": "r02b_bet_4_tay", "code": "Bệt 4 Tay Chuẩn", "group": "trend", "weight": 0.30, "base_strength": 0.63,
     "match": lambda s, bl: len(bl) >= 1 and bl[-1][1] == 4, "next_side": lambda s, bl: s[-1]},
    {"id": "r02c_bet_4_6_tay", "code": "Bệt 4-6 Tay Nối Nhịp", "group": "trend", "weight": 0.27, "base_strength": 0.615,
     "match": lambda s, bl: len(bl) >= 1 and 4 <= bl[-1][1] <= 6, "next_side": lambda s, bl: s[-1]},
    {"id": "r03_bet_6", "code": "Bệt Sâu Tay 6", "group": "trend", "weight": 0.22, "base_strength": 0.595,
     "match": lambda s, bl: len(bl) >= 1 and bl[-1][1] == 6, "next_side": lambda s, bl: s[-1]},
    {"id": "r04_bet_7", "code": "Khuôn Bệt Tay 7", "group": "trend", "weight": 0.21, "base_strength": 0.59,
     "match": lambda s, bl: len(bl) >= 1 and bl[-1][1] == 7, "next_side": lambda s, bl: s[-1]},
    {"id": "r05_bet_8_9", "code": "Bệt Rồng 8-9", "group": "trend", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 1 and bl[-1][1] in (8, 9), "next_side": lambda s, bl: s[-1]},
    {"id": "r06_be_bet_10plus", "code": "Bẻ Đỉnh Rồng >=10", "group": "chop", "weight": 0.20, "base_strength": 0.59,
     "match": lambda s, bl: len(bl) >= 1 and bl[-1][1] >= 10, "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r07_bet_kep_doi", "code": "Bệt Song Hành", "group": "trend", "weight": 0.21, "base_strength": 0.59,
     "match": lambda s, bl: len(bl) >= 3 and bl[-3][1] >= 4 and bl[-2][1] == 1 and bl[-1][1] >= 2, "next_side": lambda s, bl: s[-1]},
    {"id": "r08_dao_11_3", "code": "Cầu 1-1 (3 nhịp)", "group": "chop", "weight": 0.25, "base_strength": 0.605,
     "match": lambda s, bl: len(bl) >= 3 and all(b[1] == 1 for b in bl[-3:]), "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r09_dao_11_5", "code": "Cầu 1-1 Dài >=5", "group": "chop", "weight": 0.28, "base_strength": 0.625,
     "match": lambda s, bl: len(bl) >= 5 and all(b[1] == 1 for b in bl[-5:]), "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r10_be_11_sau_7", "code": "Bẻ 1-1 Sau 7 Nhịp", "group": "trend", "weight": 0.17, "base_strength": 0.57,
     "match": lambda s, bl: len(bl) >= 7 and all(b[1] == 1 for b in bl[-7:]), "next_side": lambda s, bl: s[-1]},
    {"id": "r11_dao_don_6", "code": "Đảo Dồn 6 Phiên", "group": "chop", "weight": 0.19, "base_strength": 0.575,
     "match": _match_r11, "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r12_doi_22_open", "code": "Cầu 2-2 (Nối Đôi)", "group": "pattern", "weight": 0.25, "base_strength": 0.605,
     "match": lambda s, bl: len(bl) >= 2 and bl[-2][1] == 2 and bl[-1][1] == 1, "next_side": lambda s, bl: s[-1]},
    {"id": "r13_doi_22_cut", "code": "Cầu 2-2 (Cắt Đôi)", "group": "pattern", "weight": 0.25, "base_strength": 0.605,
     "match": lambda s, bl: len(bl) >= 2 and bl[-2][1] == 2 and bl[-1][1] == 2, "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r14_doi_222", "code": "Cầu 2-2-2 Chuẩn", "group": "pattern", "weight": 0.27, "base_strength": 0.62,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) == [2, 2, 1], "next_side": lambda s, bl: s[-1]},
    {"id": "r15_ba_33", "code": "Cầu Nhịp 3-3", "group": "trend", "weight": 0.22, "base_strength": 0.59,
     "match": lambda s, bl: len(bl) >= 2 and bl[-2][1] == 3 and bl[-1][1] in (1, 2, 3),
     "next_side": lambda s, bl: s[-1] if bl[-1][1] < 3 else opp(s[-1])},
    {"id": "r16_bon_44", "code": "Cầu Nhịp 4-4", "group": "trend", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 2 and bl[-2][1] == 4 and bl[-1][1] in (2, 3, 4),
     "next_side": lambda s, bl: s[-1] if bl[-1][1] < 4 else opp(s[-1])},
    {"id": "r17_nam_55", "code": "Cầu Nhịp 5-5", "group": "trend", "weight": 0.18, "base_strength": 0.58,
     "match": lambda s, bl: len(bl) >= 2 and bl[-2][1] == 5 and bl[-1][1] in (3, 4, 5),
     "next_side": lambda s, bl: s[-1] if bl[-1][1] < 5 else opp(s[-1])},
    {"id": "r18_nhip_12_12", "code": "Cầu Nhịp 1-2-1-2", "group": "pattern", "weight": 0.24, "base_strength": 0.60,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([1, 2, 1], [2, 1, 2]),
     "next_side": lambda s, bl: s[-1] if last_lens(bl, 3) == [1, 2, 1] else opp(s[-1])},
    {"id": "r19_nhip_21_21", "code": "Cầu Nhịp 2-1-2-1", "group": "pattern", "weight": 0.23, "base_strength": 0.595,
     "match": lambda s, bl: len(bl) >= 4 and last_lens(bl, 4) in ([2, 1, 2, 1], [1, 2, 1, 2]),
     "next_side": lambda s, bl: s[-1] if last_lens(bl, 4) == [2, 1, 2, 1] else opp(s[-1])},
    {"id": "r20_nhip_13_13", "code": "Cầu Nhịp 1-3-1-3", "group": "pattern", "weight": 0.21, "base_strength": 0.59,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([1, 3, 1], [3, 1, 3]),
     "next_side": lambda s, bl: s[-1] if last_lens(bl, 3) == [1, 3, 1] else opp(s[-1])},
    {"id": "r21_nhip_31_31", "code": "Cầu Nhịp 3-1-3-1", "group": "pattern", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 4 and last_lens(bl, 4) in ([3, 1, 3, 1], [3, 1, 3, 2]),
     "next_side": lambda s, bl: opp(s[-1]) if last_lens(bl, 4) == [3, 1, 3, 1] else s[-1]},
    {"id": "r22_nhip_14_14", "code": "Cầu Nhịp 1-4-1-4", "group": "pattern", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([1, 4, 1], [4, 1, 4]),
     "next_side": lambda s, bl: s[-1] if last_lens(bl, 3) == [1, 4, 1] else opp(s[-1])},
    {"id": "r23_nhip_23_23", "code": "Cầu Nhịp 2-3-2-3", "group": "pattern", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([2, 3, 2], [3, 2, 3]),
     "next_side": lambda s, bl: s[-1] if last_lens(bl, 3) == [2, 3, 2] else opp(s[-1])},
    {"id": "r24_nhip_24_24", "code": "Cầu Nhịp 2-4-2-4", "group": "pattern", "weight": 0.17, "base_strength": 0.57,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([2, 4, 2], [4, 2, 4]),
     "next_side": lambda s, bl: s[-1] if last_lens(bl, 3) == [2, 4, 2] else opp(s[-1])},
    {"id": "r25_mirror_121", "code": "Gương Ngắn 1-2-1", "group": "chop", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) == [1, 2, 1], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r26_mirror_212", "code": "Gương Ngắn 2-1-2", "group": "chop", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) == [2, 1, 2], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r27_mirror_131", "code": "Chóp Gương 1-3-1", "group": "chop", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) == [1, 3, 1], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r28_mirror_313", "code": "Gương Dài 3-1-3", "group": "chop", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) == [3, 1, 3], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r29_mirror_1221", "code": "Khuôn 4 Khối 1-2-2-1", "group": "pattern", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 4 and last_lens(bl, 4) == [1, 2, 2, 1], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r30_mirror_2112", "code": "Khuôn 4 Khối 2-1-1-2", "group": "pattern", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 4 and last_lens(bl, 4) == [2, 1, 1, 2], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r31_mirror_1331", "code": "Khuôn 4 Khối 1-3-3-1", "group": "pattern", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 4 and last_lens(bl, 4) == [1, 3, 3, 1], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r32_mirror_3223", "code": "Khuôn 4 Khối 3-2-2-3", "group": "pattern", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 4 and last_lens(bl, 4) == [3, 2, 2, 3], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r33_step_up_123", "code": "Bậc Thang Tiến 1-2-3", "group": "trend", "weight": 0.21, "base_strength": 0.59,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([1, 2, 2], [1, 2, 3]),
     "next_side": lambda s, bl: s[-1] if last_lens(bl, 3) == [1, 2, 2] else opp(s[-1])},
    {"id": "r34_step_down_321", "code": "Bậc Thang Lùi 3-2-1", "group": "chop", "weight": 0.19, "base_strength": 0.58,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([3, 2, 1], [4, 3, 2], [4, 2, 1]),
     "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r35_wave_1234", "code": "Khuôn Sóng 4: 1-2-3-4", "group": "trend", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 4 and last_lens(bl, 4) in ([1, 2, 3, 3], [1, 2, 3, 4]),
     "next_side": lambda s, bl: s[-1] if last_lens(bl, 4) == [1, 2, 3, 3] else opp(s[-1])},
    {"id": "r36_wave_4321", "code": "Khuôn Sóng 4: 4-3-2-1", "group": "chop", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 4 and last_lens(bl, 4) == [4, 3, 2, 1], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r37_pyramid_12321", "code": "Khuôn 5 Nhịp 1-2-3-2-1", "group": "chop", "weight": 0.19, "base_strength": 0.58,
     "match": lambda s, bl: len(bl) >= 5 and last_lens(bl, 5) == [1, 2, 3, 2, 1], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r37b_khuon_4_7_tay", "code": "Khuôn Dài 4-7 Tay", "group": "pattern", "weight": 0.21, "base_strength": 0.59,
     "match": lambda s, bl: len(bl) >= 4 and all(1 <= b[1] <= 7 for b in bl[-4:]) and sum(b[1] for b in bl[-4:]) >= 7,
     "next_side": lambda s, bl: opp(s[-1]) if bl[-1][1] >= 4 else s[-1]},
    {"id": "r38_kep_211", "code": "Cầu Kép 2-1-1", "group": "chop", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) == [2, 1, 1], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r39_kep_112", "code": "Cầu Kép 1-1-2", "group": "pattern", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) == [1, 1, 2], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r40_kep_122", "code": "Cầu Kép 1-2-2", "group": "pattern", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) == [1, 2, 2], "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r41_gay_213_312", "code": "Cầu Gãy 2-1-3 / 3-1-2", "group": "pattern", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([2, 1, 3], [3, 1, 2]),
     "next_side": lambda s, bl: opp(s[-1]) if last_lens(bl, 3) == [2, 1, 3] else s[-1]},
    {"id": "r42_kep_141_242", "code": "Cầu Kẹp 1-4-1 / 2-4-2", "group": "pattern", "weight": 0.17, "base_strength": 0.57,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([1, 4, 1], [2, 4, 2]), "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r43_kep_132_231", "code": "Cầu Kẹp 1-3-2 / 2-3-1", "group": "pattern", "weight": 0.17, "base_strength": 0.57,
     "match": lambda s, bl: len(bl) >= 3 and last_lens(bl, 3) in ([1, 3, 2], [2, 3, 1]),
     "next_side": lambda s, bl: opp(s[-1]) if last_lens(bl, 3) == [1, 3, 2] else s[-1]},
    {"id": "r44_rebound_break3", "code": "Hồi Nhịp Sau Gãy >=3", "group": "chop", "weight": 0.19, "base_strength": 0.58,
     "match": lambda s, bl: len(bl) >= 2 and bl[-2][1] >= 3 and bl[-1][1] == 1, "next_side": lambda s, bl: opp(s[-1])},
    {"id": "r45_double_after_break4", "code": "Trả Đôi Sau Bệt >=4", "group": "pattern", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(bl) >= 3 and bl[-3][1] >= 4 and bl[-2][1] == 1 and bl[-1][1] == 1, "next_side": lambda s, bl: s[-1]},
    {"id": "r46_bal_6", "code": "Cân Cửa 6 Phiên", "group": "balance", "weight": 0.16, "base_strength": 0.565,
     "match": lambda s, bl: len(s) >= 6 and abs(sum(1 for x in s[-6:] if x == LON) - 3) >= 2,
     "next_side": lambda s, bl: NHO if sum(1 for x in s[-6:] if x == LON) > 3 else LON},
    {"id": "r47_bal_10", "code": "Cân Cửa 10 Phiên", "group": "balance", "weight": 0.17, "base_strength": 0.565,
     "match": lambda s, bl: len(s) >= 10 and abs(sum(1 for x in s[-10:] if x == LON) - 5) >= 2,
     "next_side": lambda s, bl: NHO if sum(1 for x in s[-10:] if x == LON) > 5 else LON},
    {"id": "r48_bal_16", "code": "Cân Cửa 16 Phiên", "group": "balance", "weight": 0.16, "base_strength": 0.56,
     "match": lambda s, bl: len(s) >= 16 and abs(sum(1 for x in s[-16:] if x == LON) - 8) >= 3,
     "next_side": lambda s, bl: NHO if sum(1 for x in s[-16:] if x == LON) > 8 else LON},
    {"id": "r49_echo_3", "code": "Vọng Chuỗi 3 Tay", "group": "pattern", "weight": 0.19, "base_strength": 0.58,
     "match": _match_r49, "next_side": _next_r49},
    {"id": "r50_echo_4", "code": "Vọng Chuỗi 4 Tay", "group": "pattern", "weight": 0.21, "base_strength": 0.59,
     "match": _match_r50, "next_side": _next_r50},
    {"id": "r51_cycle_period3", "code": "Chu Kỳ Lặp 3 Phiên", "group": "pattern", "weight": 0.18, "base_strength": 0.575,
     "match": lambda s, bl: len(s) >= 6 and s[-3:] == s[-6:-3], "next_side": lambda s, bl: s[-3]},
    {"id": "r52_cycle_period4", "code": "Chu Kỳ Lặp 4 Phiên", "group": "pattern", "weight": 0.19, "base_strength": 0.58,
     "match": lambda s, bl: len(s) >= 8 and s[-4:] == s[-8:-4], "next_side": lambda s, bl: s[-4]},
    {"id": "r53_anti_cycle_period3", "code": "Đảo Chu Kỳ 3 Phiên", "group": "chop", "weight": 0.16, "base_strength": 0.565,
     "match": lambda s, bl: len(s) >= 6 and all(s[-3 + i] == opp(s[-6 + i]) for i in range(3)),
     "next_side": lambda s, bl: opp(s[-3])},
    {"id": "r54_block_echo_3", "code": "Lặp Khối Nhịp 3 Cột", "group": "pattern", "weight": 0.20, "base_strength": 0.585,
     "match": lambda s, bl: len(bl) >= 6 and last_lens(bl, 3) == [b[1] for b in bl[-6:-3]],
     "next_side": lambda s, bl: s[-1] if bl[-1][1] < bl[-3][1] else opp(s[-1])},
    {"id": "r55_cau_loan_phat_nhiet", "code": "Cầu Loạn Phản Nhịp", "group": "chop", "weight": 0.18, "base_strength": 0.575,
     "match": _match_r55, "next_side": lambda s, bl: opp(s[-1])},
]


# ==============================================================================
# CÁC ENGINE THỐNG KÊ BỔ TRỢ
# ==============================================================================
def multi_order_markov_engine(seq: List[str]) -> Dict[str, Any]:
    if len(seq) < 6:
        return {"pLon": 0.5, "side": LON, "conf": 0.5, "text": "Chờ >=6 tay"}
    weighted_lon = 0.0
    total_order_weight = 0.0

    for order in (1, 2, 3):
        if len(seq) <= order + 2:
            continue
        pat = seq[-order:]
        l_count = 0.0
        n_count = 0.0
        start = max(0, len(seq) - 250)
        for i in range(start, len(seq) - order):
            if seq[i : i + order] == pat:
                recency = 0.6 + 0.4 * ((i - start) / max(1, len(seq) - start))
                if seq[i + order] == LON:
                    l_count += recency
                else:
                    n_count += recency
        s = l_count + n_count
        if s > 0:
            p_order_lon = (l_count + 1.0) / (s + 2.0)
            order_w = 0.25 if order == 1 else (0.35 if order == 2 else 0.40)
            weighted_lon += p_order_lon * order_w
            total_order_weight += order_w

    p_lon = weighted_lon / total_order_weight if total_order_weight > 0 else 0.5
    side = LON if p_lon >= 0.5 else NHO
    conf = max(p_lon, 1.0 - p_lon)
    return {"pLon": p_lon, "side": side, "conf": conf, "text": f"{vi(side)} {round(conf * 100)}%"}


def ema_rsi_momentum_engine(seq: List[str]) -> Dict[str, Any]:
    if len(seq) < 5:
        return {"pLon": 0.5, "side": LON, "conf": 0.5}
    vals = [1.0 if x == LON else 0.0 for x in seq[-30:]]
    ema_fast = vals[0]
    ema_slow = vals[0]
    alpha_fast = 2.0 / 5.0
    alpha_slow = 2.0 / 11.0
    for v in vals[1:]:
        ema_fast = v * alpha_fast + ema_fast * (1.0 - alpha_fast)
        ema_slow = v * alpha_slow + ema_slow * (1.0 - alpha_slow)

    recent10 = vals[-10:]
    rsi_lon = sum(recent10) / len(recent10)
    diff = ema_fast - ema_slow
    p_lon = 0.5 + diff * 0.45
    if rsi_lon >= 0.85:
        p_lon -= 0.08
    elif rsi_lon <= 0.15:
        p_lon += 0.08
    p_lon = max(0.32, min(0.68, p_lon))
    side = LON if p_lon >= 0.5 else NHO
    return {"pLon": p_lon, "side": side, "conf": max(p_lon, 1.0 - p_lon)}


def zscore_mean_reversion_engine(seq: List[str]) -> Dict[str, Any]:
    if len(seq) < 8:
        return {"pLon": 0.5, "side": LON, "conf": 0.5}
    win = seq[-20:]
    n = len(win)
    lon_cnt = sum(1 for x in win if x == LON)
    mean = n * 0.5
    std = math.sqrt(n * 0.25)
    z = (lon_cnt - mean) / std if std > 0 else 0.0
    if abs(z) >= 1.25:
        p_lon = 0.5 - math.tanh(z * 0.55) * 0.18
    else:
        p_lon = 0.5 + math.tanh(z * 0.3) * 0.06
    side = LON if p_lon >= 0.5 else NHO
    return {"pLon": p_lon, "side": side, "conf": max(p_lon, 1.0 - p_lon)}


def ngram_history_engine(seq: List[str]) -> Dict[str, Any]:
    if len(seq) < 10:
        return {"pLon": 0.5, "side": LON, "conf": 0.5, "total": 0}
    v_l, v_n, total = 0.0, 0.0, 0
    for length in (5, 4):
        if len(seq) <= length + 2:
            continue
        target = seq[-length:]
        w = 1.6 if length == 5 else 1.0
        for i in range(len(seq) - length):
            if seq[i : i + length] == target:
                total += 1
                if seq[i + length] == LON:
                    v_l += w
                else:
                    v_n += w
    if total == 0:
        return {"pLon": 0.5, "side": LON, "conf": 0.5, "total": 0}
    p_lon = (v_l + 0.8) / (v_l + v_n + 1.6)
    side = LON if p_lon >= 0.5 else NHO
    return {"pLon": p_lon, "side": side, "conf": max(p_lon, 1.0 - p_lon), "total": total}


def big_eye_derived_engine(blocks: List[Tuple[str, int]]) -> Dict[str, Any]:
    if len(blocks) < 3:
        last_side = blocks[-1][0] if blocks else LON
        return {"pLon": 0.5, "side": last_side, "conf": 0.5}
    c_side, c_len = blocks[-1]
    _, p1_len = blocks[-2]
    _, p2_len = blocks[-3]

    if c_len < p2_len:
        side, strength = c_side, 0.585
    elif c_len == p2_len and p1_len == p2_len:
        side, strength = opp(c_side), 0.58
    else:
        side = c_side if c_len >= 3 else opp(c_side)
        strength = 0.56
    return {"pLon": strength if side == LON else (1.0 - strength), "side": side, "conf": strength}


def evaluate_all_roads(
    seq: List[str], rhythm_info: Dict[str, Any], chain_info: Dict[str, Any]
) -> List[Dict[str, Any]]:
    if not seq:
        return []
    blocks = encode_blocks(seq)
    active_models: List[Dict[str, Any]] = []

    for rd in ALL_56_ROADS:
        try:
            matched = bool(rd["match"](seq, blocks))
        except Exception:
            matched = False
        if not matched:
            continue

        target_side = rd["next_side"](seq, blocks)
        hist_hits = 0
        hist_total = 0
        scan_start = max(1, len(seq) - 320)

        for idx in range(scan_start, len(seq)):
            sub_seq = seq[:idx]
            sub_bl = encode_blocks(sub_seq)
            try:
                if rd["match"](sub_seq, sub_bl):
                    hist_total += 1
                    if seq[idx] == rd["next_side"](sub_seq, sub_bl):
                        hist_hits += 1
            except Exception:
                pass

        blended_strength = rd["base_strength"]
        if hist_total >= 2:
            empirical_p = (hist_hits + 2.0) / (hist_total + 4.0)
            blended_strength = 0.35 * rd["base_strength"] + 0.65 * empirical_p

        if rhythm_info["group"] == rd["group"]:
            blended_strength += 0.025
        if chain_info["group"] == rd["group"]:
            blended_strength += 0.025
        if chain_info["group"] == "chop" and rd["group"] == "trend":
            blended_strength -= 0.032
        if chain_info["group"] == "trend" and rd["group"] == "chop":
            blended_strength -= 0.025

        blended_strength = max(0.52, min(0.74, blended_strength))
        p_lon = blended_strength if target_side == LON else (1.0 - blended_strength)

        active_models.append({
            "name": rd["id"],
            "code": rd["code"],
            "group": rd["group"],
            "target_side": target_side,
            "p": round(p_lon, 4),
            "weight": rd["weight"],
            "hits": hist_hits,
            "samples": hist_total,
        })

    return active_models


def get_road_mem(learner: Dict[str, Any], road_id: str) -> Dict[str, Any]:
    roads = learner.setdefault("roads", {})
    if road_id not in roads:
        roads[road_id] = {"total": 0, "wins": 0, "losses": 0, "weight_mult": 1.0}
    return roads[road_id]


def get_learned_weight(learner: Dict[str, Any], road_id: str, base_weight: float) -> float:
    mem = get_road_mem(learner, road_id)
    if mem["total"] <= 0:
        return base_weight
    acc = mem["wins"] / mem["total"]
    perf_factor = max(0.55, min(1.85, 0.7 + acc * 1.1))
    return round(base_weight * (0.5 * mem["weight_mult"] + 0.5 * perf_factor), 4)


def record_outcome(learner: Dict[str, Any], pred_meta: Dict[str, Any], actual_side: str) -> None:
    if not pred_meta or not actual_side:
        return
    is_win = pred_meta.get("side") == actual_side

    road_id = pred_meta.get("roadId")
    if road_id:
        mem = get_road_mem(learner, road_id)
        mem["total"] += 1
        if is_win:
            mem["wins"] += 1
            mem["weight_mult"] = round(min(1.95, mem["weight_mult"] + 0.08), 4)
        else:
            mem["losses"] += 1
            mem["weight_mult"] = round(max(0.45, mem["weight_mult"] - 0.12), 4)

    chain_key = pred_meta.get("chainKey")
    if chain_key:
        chains = learner.setdefault("chains", {})
        c_obj = chains.setdefault(chain_key, {"wins": 0, "total": 0})
        c_obj["total"] += 1
        if is_win:
            c_obj["wins"] += 1

    votes = pred_meta.get("votes") or {}
    methods = learner.setdefault("methods", create_default_methods())
    for m_key, m_side in votes.items():
        m_obj = methods.get(m_key)
        if not m_obj:
            continue
        m_obj["total"] += 1
        if m_side == actual_side:
            m_obj["wins"] += 1
            m_obj["w"] = round(min(1.8, m_obj["w"] + 0.05), 3)
        else:
            m_obj["w"] = round(max(0.5, m_obj["w"] - 0.05), 3)

    learner["lossStreak"] = 0 if is_win else int(learner.get("lossStreak", 0)) + 1


def compute_prediction(history: List[Dict[str, Any]], learner: Dict[str, Any]) -> Dict[str, Any]:
    seq = [x["result"] for x in history if x.get("result")]
    blocks = encode_blocks(seq)

    single_rhythm = analyze_single_road_rhythm(seq, blocks)
    chain_info = analyze_chain_structures(seq, blocks, learner.get("chains") or {})
    markov_info = multi_order_markov_engine(seq)
    momentum_info = ema_rsi_momentum_engine(seq)
    z_info = zscore_mean_reversion_engine(seq)
    ngram_info = ngram_history_engine(seq)
    big_eye_info = big_eye_derived_engine(blocks)
    active_roads = evaluate_all_roads(seq, single_rhythm, chain_info)

    entropy_pct = round((1.0 - chain_info["entropy"]) * 100)
    telemetry = {
        "chainType": chain_info["chainName"],
        "rhythmPhase": single_rhythm["rhythmCode"],
        "markovText": markov_info["text"],
        "entropyText": f"Rõ nhịp {entropy_pct}%",
    }

    best_item: Optional[Dict[str, Any]] = None
    best_score = -1.0
    lon_road_sum = 0.0
    nho_road_sum = 0.0
    total_road_w = 0.0

    for m in active_roads:
        lw = get_learned_weight(learner, m["name"], m["weight"])
        align_rhythm = 1.15 if m["target_side"] == single_rhythm["side"] else 0.93
        align_chain = 1.15 if m["target_side"] == chain_info["side"] else 0.93
        sample_bonus = (0.85 + (m["hits"] / m["samples"]) * 0.45) if m["samples"] >= 3 else 1.0
        conf_boost = 0.7 + abs(m["p"] - 0.5) * 9.0
        score = lw * align_rhythm * align_chain * sample_bonus * conf_boost

        if m["target_side"] == LON:
            lon_road_sum += lw * m["p"]
        else:
            nho_road_sum += lw * (1.0 - m["p"])
        total_road_w += lw

        if score > best_score:
            best_score = score
            best_item = m

    if total_road_w > 0 and best_item is not None:
        p_road_lon = 0.62 * best_item["p"] + 0.38 * (lon_road_sum / max(0.0001, lon_road_sum + nho_road_sum))
    else:
        p_road_lon = chain_info["pLon"]
    side_road = LON if p_road_lon >= 0.5 else NHO

    mw = learner.get("methods") or {}
    engines = [
        {"key": "roads56", "pLon": p_road_lon, "side": side_road, "weight": 0.30 * mw.get("roads56", {}).get("w", 1.0)},
        {"key": "singleRhythm", "pLon": single_rhythm["pLon"], "side": single_rhythm["side"], "weight": 0.16 * mw.get("singleRhythm", {}).get("w", 1.0)},
        {"key": "chainStruct", "pLon": chain_info["pLon"], "side": chain_info["side"], "weight": 0.16 * mw.get("chainStruct", {}).get("w", 1.0)},
        {"key": "markov", "pLon": markov_info["pLon"], "side": markov_info["side"], "weight": 0.14 * mw.get("markov", {}).get("w", 1.0)},
        {"key": "momentum", "pLon": momentum_info["pLon"], "side": momentum_info["side"], "weight": 0.08 * mw.get("momentum", {}).get("w", 1.0)},
        {"key": "meanRev", "pLon": z_info["pLon"], "side": z_info["side"], "weight": 0.06 * mw.get("meanRev", {}).get("w", 1.0)},
        {"key": "ngram", "pLon": ngram_info["pLon"], "side": ngram_info["side"], "weight": (0.06 if ngram_info["total"] > 0 else 0.02) * mw.get("ngram", {}).get("w", 1.0)},
        {"key": "bigEye", "pLon": big_eye_info["pLon"], "side": big_eye_info["side"], "weight": 0.06 * mw.get("bigEye", {}).get("w", 1.0)},
    ]

    ensemble_p_lon = sum(e["pLon"] * e["weight"] for e in engines)
    sum_w = sum(e["weight"] for e in engines)
    votes = {e["key"]: e["side"] for e in engines}
    ensemble_p_lon = ensemble_p_lon / sum_w if sum_w > 0 else 0.5

    final_side = LON if ensemble_p_lon >= 0.5 else NHO
    agree_count = sum(1 for e in engines if e["side"] == final_side)

    anti_tilt_note = ""
    if int(learner.get("lossStreak", 0)) >= 2 and agree_count <= 4:
        final_side = opp(final_side)
        anti_tilt_note = " • Đảo thoát gãy"

    raw_prob = ensemble_p_lon if final_side == LON else (1.0 - ensemble_p_lon)
    boost_by_consensus = (agree_count - 4) * 0.022
    adj_prob = min(0.89, max(0.53, raw_prob + boost_by_consensus))
    pct = round(adj_prob * 100)

    primary_name = best_item["code"] if best_item else single_rhythm["rhythmCode"]
    sample_tag = f" ({best_item['hits']}/{best_item['samples']})" if best_item and best_item["samples"] > 0 else ""

    return {
        "pickVi": vi(final_side),
        "side": final_side,
        "rate": pct,
        "roadId": best_item["name"] if best_item else f"rhythm_{single_rhythm['group']}",
        "chainKey": chain_info["chainKey"],
        "votes": votes,
        "patternLabel": f"{primary_name}{sample_tag} • {agree_count}/8 PP{anti_tilt_note}",
        "subLabel": f"{chain_info['chainName']} ({chain_info['rhythmSummary']}) | {single_rhythm['phaseLabel']}",
        "telemetry": telemetry,
    }


# ==============================================================================
# WINGO 30S API CLIENT & PARSER
# ==============================================================================
def parse_history_item(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    ma_phien = str(
        item.get("issueNumber") or item.get("issue") or item.get("period") or item.get("roundId") or ""
    ).strip()
    raw_num = item.get("number") if item.get("number") is not None else (
        item.get("premium") or item.get("result") or item.get("openCode") or ""
    )
    try:
        so = int(str(raw_num).strip())
    except ValueError:
        return None

    if not ma_phien or so < 0 or so > 9:
        return None

    ma_cau = "L" if so >= 5 else "N"
    side = LON if ma_cau == "L" else NHO
    return {
        "ma_phien": ma_phien,
        "so": so,
        "lon_nho": "LỚN" if ma_cau == "L" else "NHỎ",
        "ma_cau": ma_cau,
        "issue": ma_phien,
        "result": side,
        "labelVi": vi(side),
        "numsText": str(so),
    }


def extract_history_list(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    d = payload.get("data")
    if isinstance(d, dict) and isinstance(d.get("list"), list):
        return d["list"]
    if isinstance(payload.get("list"), list):
        return payload["list"]
    if isinstance(payload.get("items"), list):
        return payload["items"]
    if isinstance(d, list):
        return d
    return []


def fetch_json_with_fallback(target_url: str, timeout: float = 7.0) -> Dict[str, Any]:
    candidates = [
        {"label": "Python Direct", "url": target_url, "wrapped": False},
        {"label": "Proxy 1", "url": f"https://corsproxy.io/?{quote(target_url, safe='')}", "wrapped": False},
        {"label": "Proxy 2", "url": f"https://api.allorigins.win/get?url={quote(target_url, safe='')}", "wrapped": True},
    ]
    last_error = "Không thể kết nối API"

    for c in candidates:
        t0 = time.perf_counter()
        try:
            resp = requests.get(
                c["url"],
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            )
            if resp.status_code != 200:
                last_error = f"HTTP {resp.status_code}"
                continue
            raw = resp.json()
            data = json.loads(raw["contents"]) if (c["wrapped"] and isinstance(raw.get("contents"), str)) else raw
            if isinstance(data, dict):
                return {
                    "ok": True,
                    "source": c["label"],
                    "latencyMs": round((time.perf_counter() - t0) * 1000),
                    "data": data,
                }
        except requests.Timeout:
            last_error = "Timeout"
        except Exception as exc:
            last_error = str(exc)[:60] or "Lỗi mạng"

    return {"ok": False, "error": last_error, "data": None}


def get_wingo_snapshot(page_size: int = 15) -> Dict[str, Any]:
    ts = int(time.time() * 1000)
    state_res = fetch_json_with_fallback(WINGO_STATE_URL.format(ts=ts))
    hist_res = fetch_json_with_fallback(WINGO_HISTORY_URL.format(page_no=1, page_size=page_size, ts=ts))

    current_obj = (state_res.get("data") or {}).get("current") or {}
    current = {
        "issue": str(current_obj.get("issueNumber") or "").strip(),
        "endTime": int(current_obj.get("endTime") or 0),
    }

    history = [
        parsed
        for item in extract_history_list(hist_res.get("data"))
        if (parsed := parse_history_item(item)) is not None
    ]

    return {
        "ok": bool(state_res["ok"] or hist_res["ok"]),
        "source": hist_res["source"] if hist_res["ok"] else state_res.get("source", "API"),
        "latencyMs": max(state_res.get("latencyMs", 0), hist_res.get("latencyMs", 0)),
        "error": "" if (state_res["ok"] or hist_res["ok"]) else (hist_res.get("error") or state_res.get("error", "")),
        "current": current,
        "history": history,
    }


def seed_history(settled_history: List[Dict[str, Any]], parsed_list: List[Dict[str, Any]]) -> bool:
    existing = {x["issue"] for x in settled_history}
    added = False
    for it in reversed(parsed_list):
        if it["issue"] not in existing:
            settled_history.append({
                "issue": it["issue"],
                "result": it["result"],
                "labelVi": it["labelVi"],
                "numsText": it["numsText"],
            })
            existing.add(it["issue"])
            added = True
    if len(settled_history) > 500:
        del settled_history[:-500]
    return added


# ==============================================================================
# FLASK REST API ENDPOINTS CHO GIAO DIỆN HTML
# ==============================================================================
@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({"ok": True, "service": "WinGo 30S Python Engine", "roads": len(ALL_56_ROADS)})


@app.route("/api/predict", methods=["GET"])
def api_predict():
    page_size = min(50, max(10, int(request.args.get("pageSize", 15))))
    snap = get_wingo_snapshot(page_size=page_size)

    settled_history: List[Dict[str, Any]] = APP_STATE["settled_history"]
    eval_history: List[Dict[str, Any]] = APP_STATE["eval_history"]
    learner: Dict[str, Any] = APP_STATE["learner"]

    if snap["ok"] and snap["history"]:
        seed_history(settled_history, snap["history"])

    latest = snap["history"][0] if snap["history"] else None
    settled_issue = latest["issue"] if latest else "--"
    side = latest["result"] if latest else None
    actual_vi = vi(side) if side else "--"
    nums_text = latest["numsText"] if latest else ""
    next_issue = snap["current"]["issue"] or "--"

    settled_key = f"{settled_issue}:{side}:{nums_text}" if (settled_issue != "--" and side) else ""
    is_new_settled = bool(settled_key and settled_key != APP_STATE.get("last_seen_settled_key"))
    outcome_event = None

    if is_new_settled:
        APP_STATE["last_seen_settled_key"] = settled_key
        if not any(x["issue"] == settled_issue for x in settled_history):
            settled_history.append({
                "issue": settled_issue,
                "result": side,
                "labelVi": actual_vi,
                "numsText": nums_text,
            })
            if len(settled_history) > 500:
                del settled_history[:-500]

        active_pred = APP_STATE.get("active_prediction")
        if active_pred:
            eval_issue = active_pred["issue"] if active_pred.get("issue") != "--" else settled_issue
            is_win = active_pred.get("side") == side
            record_outcome(learner, active_pred, side)

            outcome_event = {
                "issue": eval_issue,
                "status": "WIN" if is_win else "LOSE",
                "actualVi": actual_vi,
                "patternLabel": active_pred.get("patternLabel", ""),
                "subLabel": active_pred.get("subLabel", ""),
            }

            if not any(item["issue"] == eval_issue for item in eval_history):
                eval_history.insert(0, {
                    "issue": eval_issue,
                    "pickVi": active_pred.get("pickVi", "--"),
                    "rate": active_pred.get("rate", 50),
                    "patternLabel": active_pred.get("patternLabel", ""),
                    "actualVi": actual_vi,
                    "numsText": nums_text,
                    "isWin": is_win,
                    "time": time.strftime("%H:%M:%S"),
                })
                del eval_history[200:]

            APP_STATE["active_prediction"] = None

    forecast_issue = next_issue if next_issue != "--" else settled_issue
    active_pred = APP_STATE.get("active_prediction")

    if not active_pred or (forecast_issue != "--" and active_pred.get("issue") != forecast_issue and not is_new_settled):
        next_pred = compute_prediction(settled_history, learner)
        active_pred = {
            "issue": forecast_issue,
            **next_pred,
        }
        APP_STATE["active_prediction"] = active_pred

    save_state(APP_STATE)

    seq_recent = [x["result"] for x in settled_history[-36:]]
    blocks = encode_blocks(seq_recent)
    run_lens = "-".join(f"{short_code(b[0])}{b[1]}" for b in blocks[-7:]) if blocks else "--"

    wins = sum(1 for item in eval_history if item.get("isWin"))
    total_eval = len(eval_history)

    return jsonify({
        "ok": snap["ok"],
        "source": snap["source"],
        "latencyMs": snap["latencyMs"],
        "error": snap["error"],
        "settledIssue": settled_issue,
        "actualVi": actual_vi,
        "numsText": nums_text,
        "prediction": active_pred,
        "outcomeEvent": outcome_event,
        "telemetry": active_pred.get("telemetry", {}),
        "recent24": settled_history[-24:],
        "runLens": run_lens,
        "seqCount": len(settled_history),
        "stats": {
            "wins": wins,
            "loses": total_eval - wins,
            "total": total_eval,
            "rate": round((wins / total_eval) * 100) if total_eval else 0,
        },
        "evalHistory": eval_history[:100],
    })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    global APP_STATE
    APP_STATE = create_default_state()
    save_state(APP_STATE)
    return jsonify({"ok": True, "message": "Đã reset toàn bộ lịch sử & bộ nhớ thuật toán Python."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
