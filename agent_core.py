"""
agent_core.py
=============
電商客戶流失預警與挽留核心引擎（Random Forest × ReAct Agent）。

核心職責：
1. 載入預訓練 Random Forest 模型（models/rf_churn_model.joblib）與 30,000 筆客戶資料庫。
2. 封裝 4 個標準化工具函式 + 每個工具的白話中文說明。
3. 實作 4 項企業級防呆護欄（工具白名單與容錯、action_type 合法代碼驗證、預算上限硬檢查、依 customer_id 精準對齊日誌）。
4. 實作 ReAct 控制迴圈（支援即時 Gemini API 與無 Key/異常時的零成本離線優雅降級）。
5. 封裝真實策略模擬：
   - 10 種台灣電商週事件卡池：每次重玩隨機抽出不重複 5 週考核＋隱藏大危機，不重複、不好猜
   - Step 1 互動式 ML 掃描設定：玩家自選「預警門檻」與「排序策略」，真實影響篩選名單
   - Step 3 機會成本全體結算：4 選 1 處理後，另外 3 位未處理客戶同步依真實流失機率擲骰結算
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from typing import Any

import joblib
import pandas as pd

from train_model import (
    DATA_PATH,
    FEATURE_COLS,
    METADATA_PATH,
    MODEL_PATH,
    TIER_ENCODING,
    train_and_save_model,
)

# ==============================================================================
# 1. 白話中文對照表與 4 步驟工具白話解釋
# ==============================================================================

VALID_ACTION_TYPES: tuple[str, ...] = (
    "No_Action",
    "Free_Shipping_Voucher",
    "Basic_Coupon_High",
    "Standard_Coupon_Mid",
    "Retention_Coupon_High",
    "VIP_Coupon_Mid",
    "Care_Call_And_Coupon",
    "VIP_Care_Call_And_High_Coupon",
)

ACTION_LABELS_ZH: dict[str, str] = {
    "No_Action": "不打擾，省預算（$0）",
    "Free_Shipping_Voucher": "超商免運券（$60）",
    "Basic_Coupon_High": "暖心折價券（$120）",
    "Standard_Coupon_Mid": "暖心折價券（$120）",
    "Retention_Coupon_High": "高額折價券（$250）",
    "VIP_Coupon_Mid": "高額折價券（$250）",
    "Care_Call_And_Coupon": "專人致歉＋VIP 禮券（$500）",
    "VIP_Care_Call_And_High_Coupon": "專人致歉＋VIP 禮券（$500）",
}

VIP_TIER_LABELS_ZH: dict[str, str] = {
    "Platinum": "白金 VIP",
    "Gold": "黃金會員",
    "Silver": "白銀會員",
    "Bronze": "一般會員",
}

RISK_LEVEL_PLAIN_ZH: dict[str, str] = {
    "高風險 (High)": "高風險",
    "中風險 (Medium)": "中風險",
    "低風險 (Low)": "安全",
}

TOOL_PLAIN_EXPLANATIONS: dict[str, dict[str, str]] = {
    "predict_customer_churn": {
        "icon": "🔍",
        "title": "流失風險雷達",
        "desc": "呼叫機器學習模型，算出這位客人「有多大機率會跑掉」並抓出異常警訊。",
    },
    "get_customer_profile": {
        "icon": "📂",
        "title": "查詢會員檔案",
        "desc": "去資料庫查這位客人的 VIP 等級、平均花多少錢，以及最近有沒有客訴。",
    },
    "check_retention_policy": {
        "icon": "📋",
        "title": "核對公司預算規則",
        "desc": "依照流失風險與會員等級，查出公司最多核准給多少折價券、需不需要專人致歉。",
    },
    "execute_retention_action": {
        "icon": "✅",
        "title": "防呆檢查並紀錄方案",
        "desc": "確認沒有超預算或填錯代碼後，正式把挽留方案與關懷話術寫入系統紀錄。",
    },
}

# ==============================================================================
# 2. Step 1 互動式 ML 掃描參數（玩家自選門檻與排序邏輯）
# ==============================================================================

ML_THRESHOLD_OPTIONS: list[dict[str, Any]] = [
    {
        "key": "strict",
        "label": "🔴 只抓最危急（流失機率 70% 以上）",
        "threshold": 0.70,
        "desc": "只挑出非常可能跑掉的客人，名單最精準，但可能漏掉還在猶豫的人。",
    },
    {
        "key": "balanced",
        "label": "🟡 剛剛好・推薦（流失機率 50% 以上）",
        "threshold": 0.50,
        "desc": "最均衡！把真正危險的客人抓出來，又不會混進太多安全客。",
    },
    {
        "key": "wide",
        "label": "🟢 全部先抓出來（流失機率 30% 以上）",
        "threshold": 0.30,
        "desc": "有一點跡象就先拉警報，絕不漏網，但會混進不少其實不會跑的客人。",
    },
]

ML_SORT_OPTIONS: list[dict[str, Any]] = [
    {
        "key": "expected_loss",
        "label": "⚖️ 跑掉虧最多的優先・推薦（風險 × 消費額）",
        "desc": "同時看「有多容易跑」跟「平常花多少」，直接幫你排出救了最划算的人！",
    },
    {
        "key": "risk_desc",
        "label": "🔥 最容易跑掉的優先",
        "desc": "先把流失機率最高的人排前面，但可能會排到消費很少的小額買家。",
    },
    {
        "key": "aov_desc",
        "label": "💰 花最多錢的大戶優先",
        "desc": "先把客單價最高的大戶排前面，但小心混進根本沒要跑的安全 VIP！",
    },
]

# ==============================================================================
# 3. 10 種動態事件卡池（每次重玩隨機抽 5 週不重複）＋ 2 種隱藏 BOSS 危機
# ==============================================================================

INITIAL_HP = 100
MAX_HP = 100
FIRED_LOSS_LIMIT = -800         # 累積虧損達 NT$ 800 即破產開除
PROMOTION_PROFIT_TARGET = 3500  # 5 週業績目標：淨利達 NT$ 3,500 解鎖隱藏升職關！

EVENT_DECK: list[dict[str, Any]] = [
    {
        "event_id": "EV_FREESHIP",
        "pool_size": 550,
        "theme": "small_vs_vip",
        "is_all_safe_trap": False,
        "title": "超商運費調漲週：小資棄購潮 vs. 沉默大戶",
        "boss_order": "「這週 550 位客人棄購暴增！資源只夠救 1 位，看清楚誰跑掉公司最痛！」",
    },
    {
        "event_id": "EV_DOUBLE11",
        "pool_size": 800,
        "theme": "silent_regular",
        "is_all_safe_trap": False,
        "title": "雙 11 後沉默潮：老常客集體安靜",
        "boss_order": "「大促完 800 位會員沒動靜，快用 ML 篩出最該優先搶救的高價值對象！」",
    },
    {
        "event_id": "EV_SAFE_TRAP",
        "pool_size": 600,
        "theme": "all_safe_trap",
        "is_all_safe_trap": True,
        "title": "預算陷阱週：行銷部吵著要全站發大券",
        "boss_order": "「這 600 位高客單客真的要發券嗎？如果其實都很安全，別亂花錢！」",
    },
    {
        "event_id": "EV_LOGISTICS",
        "pool_size": 1000,
        "theme": "complaint_vip",
        "is_all_safe_trap": False,
        "title": "物流大塞車週：客訴警報四起",
        "boss_order": "「物流延遲導致客訴爆表！從 1,000 人裡找出最值錢的怒火 VIP 拆彈！」",
    },
    {
        "event_id": "EV_COMPETITOR",
        "pool_size": 900,
        "theme": "vip_triage",
        "is_all_safe_trap": False,
        "title": "競品周年慶挖角週：多位大戶同時動搖",
        "boss_order": "「對手撒錢搶客！名單裡不只一人想跑，請評估機會成本，選最該救的！」",
    },
    {
        "event_id": "EV_APP_BUG",
        "pool_size": 750,
        "theme": "silent_regular",
        "is_all_safe_trap": False,
        "title": "App 改版閃退週：活躍度驟降",
        "boss_order": "「改版後不少人少開 App，從 750 筆資料中抓出快流失的主力買家！」",
    },
    {
        "event_id": "EV_B2B_RENEW",
        "pool_size": 1100,
        "theme": "vip_triage",
        "is_all_safe_trap": False,
        "title": "企業團購續約週：大單保衛戰",
        "boss_order": "「這 1,100 筆資料藏著高客單大戶，挑錯人或送太少都會重傷營收！」",
    },
    {
        "event_id": "EV_BUDGET_TIGHT",
        "pool_size": 650,
        "theme": "small_vs_vip",
        "is_all_safe_trap": False,
        "title": "月底預算吃緊週：一塊錢都要花在刀口",
        "boss_order": "「月底行銷預算見底！別過度補貼低客單，把額度留給最值得救的人！」",
    },
    {
        "event_id": "EV_VIP_DAY",
        "pool_size": 1200,
        "theme": "complaint_vip",
        "is_all_safe_trap": False,
        "title": "VIP 會員日分流週：高危與安全大戶混雜",
        "boss_order": "「1,200 位會員裡高客單很多，別被客單價騙了——要救真正快跑的！」",
    },
    {
        "event_id": "EV_SEASONAL",
        "pool_size": 700,
        "theme": "silent_regular",
        "is_all_safe_trap": False,
        "title": "換季清倉疲軟週：喚醒關鍵回購客",
        "boss_order": "「換季買氣冷清，用 ML 找出這 700 人裡最值得出手挽留的對象！」",
    },
]

BOSS_EVENTS: list[dict[str, Any]] = [
    {
        "event_id": "BOSS_1212",
        "pool_size": 2000,
        "theme": "boss_crisis",
        "is_all_safe_trap": False,
        "is_hidden": True,
        "stage_num": 6,
        "code_label": "HIDDEN BOSS",
        "title": "隱藏升職關｜雙 12 結帳當機・黑卡退坑危機",
        "boss_order": "「2,000 位會員受當機波及！找出最危急的頂級黑卡大戶並成功留住，過關直接升職加薪！」",
    },
    {
        "event_id": "BOSS_POACH",
        "pool_size": 2000,
        "theme": "boss_crisis",
        "is_all_safe_trap": False,
        "is_hidden": True,
        "stage_num": 6,
        "code_label": "HIDDEN BOSS",
        "title": "隱藏升職關｜年度 Top 1% 超級大戶集體跳槽危機",
        "boss_order": "「2,000 筆頂級名單亮紅燈！快抓出流失損失最大的超級 VIP 救下來，立刻晉升總監！」",
    },
]

PLAYER_ACTIONS: list[dict[str, Any]] = [
    {"key": "wait", "short_label": "不打擾", "label": "不打擾，省預算", "cost": 0, "icon": "🤫"},
    {"key": "free_ship", "short_label": "免運券", "label": "送超商免運券", "cost": 60, "icon": "📦"},
    {"key": "coupon_120", "short_label": "折價券 120", "label": "發 $120 折價券", "cost": 120, "icon": "🎫"},
    {"key": "coupon_250", "short_label": "高額券 250", "label": "發 $250 高額券", "cost": 250, "icon": "💎"},
    {"key": "vip_care_500", "short_label": "專人致歉+500", "label": "專人致歉＋$500 禮券", "cost": 500, "icon": "📞"},
]

LEVEL_SYSTEM: list[dict[str, Any]] = [
    {"level": 1, "title": "試用期 AI 工程師", "min_xp": 0, "bonus": 0.00},
    {"level": 2, "title": "留存數據分析師", "min_xp": 80, "bonus": 0.04},
    {"level": 3, "title": "資深 AI 策略師", "min_xp": 160, "bonus": 0.08},
    {"level": 4, "title": "首席成長架構師", "min_xp": 260, "bonus": 0.12},
]


def build_playthrough_campaign(playthrough_seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """每次重玩從 10 種事件卡池隨機抽 5 週不重複挑戰 ＋ 1 場隨機隱藏 BOSS 危機！"""
    rng = random.Random(playthrough_seed)
    picked = rng.sample(EVENT_DECK, k=5)
    main_weeks: list[dict[str, Any]] = []
    for idx, ev in enumerate(picked, start=1):
        wk = dict(ev)
        wk["stage_num"] = idx
        wk["is_hidden"] = False
        wk["code_label"] = f"WEEK {idx}"
        wk["scenario_id"] = f"WEEK_{idx}_{ev['event_id']}"
        main_weeks.append(wk)
    boss = dict(rng.choice(BOSS_EVENTS))
    boss["scenario_id"] = f"BOSS_{boss['event_id']}"
    return main_weeks, boss


def get_level_info(xp: int) -> dict[str, Any]:
    current = LEVEL_SYSTEM[0]
    next_lvl = None
    for idx, lvl in enumerate(LEVEL_SYSTEM):
        if xp >= lvl["min_xp"]:
            current = lvl
            next_lvl = LEVEL_SYSTEM[idx + 1] if idx + 1 < len(LEVEL_SYSTEM) else None
    progress = 1.0
    xp_to_next = 0
    if next_lvl is not None:
        span = max(1, next_lvl["min_xp"] - current["min_xp"])
        progress = min(1.0, max(0.0, (xp - current["min_xp"]) / span))
        xp_to_next = max(0, next_lvl["min_xp"] - xp)
    return {
        "level": current["level"],
        "title": current["title"],
        "bonus": current["bonus"],
        "xp": xp,
        "next_title": next_lvl["title"] if next_lvl else "MAX",
        "xp_to_next": xp_to_next,
        "progress": progress,
    }


# ==============================================================================
# 4. 模型與資料庫單例載入
# ==============================================================================

_RF_MODEL = None
_CUSTOMER_DB: pd.DataFrame | None = None
_METADATA: dict[str, Any] | None = None
RETENTION_ACTION_LOG: list[dict[str, Any]] = []


def ensure_artifacts_ready() -> None:
    if not MODEL_PATH.exists() or not DATA_PATH.exists() or not METADATA_PATH.exists():
        train_and_save_model(force=False)


def get_model_and_db() -> tuple[Any, pd.DataFrame, dict[str, Any]]:
    global _RF_MODEL, _CUSTOMER_DB, _METADATA
    if _RF_MODEL is None or _CUSTOMER_DB is None or _METADATA is None:
        ensure_artifacts_ready()
        try:
            _RF_MODEL = joblib.load(MODEL_PATH)
        except Exception:
            # 跨環境部署（如 Streamlit Cloud 的 scikit-learn 版本不同）時自動重建模型，確保零當機
            train_and_save_model(force=False)
            _RF_MODEL = joblib.load(MODEL_PATH)
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _METADATA = json.load(f)

        df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
        df["vip_tier_code"] = df["vip_tier"].map(TIER_ENCODING)
        _CUSTOMER_DB = df.set_index("customer_id")

    return _RF_MODEL, _CUSTOMER_DB, _METADATA


# ==============================================================================
# 5. 4 大標準化 Agent 工具函式 + 4 項企業級防呆護欄
# ==============================================================================


def predict_customer_churn(customer_id: str) -> dict[str, Any]:
    """使用預訓練 Random Forest 模型預測指定客戶的流失機率與風險訊號。"""
    rf_model, customer_db, _ = get_model_and_db()

    if customer_id not in customer_db.index:
        return {"error": f"查無客戶編號 {customer_id}"}

    row = customer_db.loc[[customer_id]]
    prob = float(rf_model.predict_proba(row[FEATURE_COLS])[0, 1])

    if prob >= 0.65:
        risk_level = "高風險 (High)"
    elif prob >= 0.40:
        risk_level = "中風險 (Medium)"
    else:
        risk_level = "低風險 (Low)"

    signals: list[str] = []
    days_silent = int(row["days_since_last_order"].iloc[0])
    tickets = int(row["support_tickets_90d"].iloc[0])
    abandon = float(row["cart_abandon_rate"].iloc[0])
    logins = int(row["app_login_days_30d"].iloc[0])

    if days_silent >= 45:
        signals.append(f"{days_silent} 天沒買")
    if tickets >= 2:
        signals.append(f"客訴 {tickets} 次")
    if abandon >= 0.5:
        signals.append(f"棄購 {abandon * 100:.0f}%")
    if logins <= 5:
        signals.append("少開 App")

    return {
        "customer_id": customer_id,
        "churn_prob": round(prob, 4),
        "risk_level": risk_level,
        "risk_level_plain": RISK_LEVEL_PLAIN_ZH[risk_level],
        "key_risk_signals": signals if signals else ["互動正常"],
    }


def get_customer_profile(customer_id: str) -> dict[str, Any]:
    """查詢客戶 CRM 基本資料（會員等級、LTV、客單價與客訴次數）。"""
    _, customer_db, _ = get_model_and_db()

    if customer_id not in customer_db.index:
        return {"error": f"查無客戶編號 {customer_id}"}

    row = customer_db.loc[customer_id]
    tier = str(row["vip_tier"])
    return {
        "customer_id": customer_id,
        "vip_tier": tier,
        "vip_tier_plain": VIP_TIER_LABELS_ZH.get(tier, tier),
        "tenure_months": int(row["tenure_months"]),
        "orders_last_90d": int(row["orders_last_90d"]),
        "avg_order_value": float(row["avg_order_value"]),
        "total_ltv": float(row["total_ltv"]),
        "days_since_last_order": int(row["days_since_last_order"]),
        "support_tickets_90d": int(row["support_tickets_90d"]),
        "app_login_days_30d": int(row["app_login_days_30d"]),
        "cart_abandon_rate": float(row["cart_abandon_rate"]),
        "coupon_used_ratio": float(row["coupon_used_ratio"]),
    }


def check_retention_policy(vip_tier: str, churn_prob: float, support_tickets_90d: int) -> dict[str, Any]:
    """依據會員等級、流失機率與客訴次數，查詢公司核准方案與預算上限（全面對齊 5 階方案：$0/$60/$120/$250/$500）。"""
    need_apology_call = int(support_tickets_90d) >= 2

    if churn_prob < 0.40:
        action, budget, note = "No_Action", 0, "很安全，不用花錢發券。"
    elif churn_prob < 0.65:
        if vip_tier in ["Platinum", "Gold"]:
            action, budget = "VIP_Coupon_Mid", 250
        elif vip_tier == "Silver":
            action, budget = "Standard_Coupon_Mid", 120
        else:
            action, budget = "Free_Shipping_Voucher", 60
        note = "中度風險，建議適度優惠拉回。"
    else:
        if vip_tier in ["Platinum", "Gold"]:
            action, budget = "VIP_Care_Call_And_High_Coupon" if vip_tier == "Platinum" else "Care_Call_And_Coupon", 500
        elif vip_tier == "Silver":
            action, budget = "Retention_Coupon_High", 250
        else:
            action, budget = "Basic_Coupon_High", 120
        note = "高度流失風險，建議立刻挽留。"

    if need_apology_call and churn_prob >= 0.40:
        note += " 客訴頻繁，須專人致歉！"

    return {
        "vip_tier": vip_tier,
        "recommended_action": action,
        "recommended_action_plain": ACTION_LABELS_ZH[action],
        "max_coupon_budget": int(budget),
        "need_apology_call": bool(need_apology_call and churn_prob >= 0.40),
        "policy_note": note,
    }


def execute_retention_action(
    customer_id: str,
    action_type: str,
    coupon_amount: int,
    custom_message: str,
) -> dict[str, Any]:
    """執行挽留動作並寫入日誌（含護欄 2 合法代碼驗證＋護欄 3 預算上限硬檢查）。"""
    _, customer_db, _ = get_model_and_db()

    if customer_id not in customer_db.index:
        return {"status": "REJECTED", "guardrail": "CUSTOMER_NOT_FOUND", "error": f"查無客戶編號 {customer_id}"}

    if action_type not in VALID_ACTION_TYPES:
        return {
            "status": "REJECTED",
            "guardrail": "ACTION_TYPE_VALIDATION",
            "error": (
                f"偵測到不合法的 action_type：'{action_type}'（疑似自由字串偏移）。"
                f"請從合法代碼清單中擇一填寫：{list(VALID_ACTION_TYPES)}"
            ),
        }

    try:
        amount = int(coupon_amount)
    except (TypeError, ValueError):
        return {"status": "REJECTED", "guardrail": "BUDGET_TYPE_CHECK", "error": f"coupon_amount 必須為整數：{coupon_amount!r}"}

    ml_res = predict_customer_churn(customer_id)
    profile = get_customer_profile(customer_id)
    policy = check_retention_policy(profile["vip_tier"], ml_res["churn_prob"], profile["support_tickets_90d"])
    max_budget = int(policy["max_coupon_budget"])

    if amount < 0 or amount > max_budget:
        return {
            "status": "REJECTED",
            "guardrail": "BUDGET_CAP_GUARDRAIL",
            "error": (
                f"預算超標攔截！申請金額 NT$ {amount} 超出核准上限 NT$ {max_budget}"
                f"（核准方案：{policy['recommended_action']}）。請修正後重試。"
            ),
            "max_allowed_budget": max_budget,
            "recommended_action": policy["recommended_action"],
        }

    record = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "customer_id": customer_id,
        "action_type": action_type,
        "action_label_zh": ACTION_LABELS_ZH[action_type],
        "coupon_amount": amount,
        "custom_message": str(custom_message).strip(),
        "status": "EXECUTED",
    }
    RETENTION_ACTION_LOG.append(record)
    # 雲端多使用者記憶體保護：日誌上限保留最新 500 筆，防止長期運行記憶體膨脹
    if len(RETENTION_ACTION_LOG) > 500:
        del RETENTION_ACTION_LOG[:-500]

    return {
        "status": "SUCCESS",
        "message": f"已為客戶 {customer_id} 執行 {action_type}（預算 NT$ {amount}）",
        "log_index": len(RETENTION_ACTION_LOG),
    }


def get_latest_action_log(customer_id: str) -> dict[str, Any] | None:
    """【護欄 4】依 customer_id 反向精準比對最新一筆執行紀錄。"""
    for record in reversed(RETENTION_ACTION_LOG):
        if record.get("customer_id") == customer_id:
            return record
    return None


def clear_action_logs() -> None:
    RETENTION_ACTION_LOG.clear()


TOOL_REGISTRY: dict[str, Any] = {
    "predict_customer_churn": predict_customer_churn,
    "get_customer_profile": get_customer_profile,
    "check_retention_policy": check_retention_policy,
    "execute_retention_action": execute_retention_action,
}


def safe_dispatch_tool(fn_name: str, fn_args: dict[str, Any] | None = None) -> dict[str, Any]:
    """【護欄 1】工具白名單與 try/except 容錯分派器。"""
    if fn_name not in TOOL_REGISTRY:
        return {
            "status": "REJECTED",
            "guardrail": "TOOL_WHITELIST",
            "error": f"工具 '{fn_name}' 不在授權白名單中。允許工具：{list(TOOL_REGISTRY.keys())}",
        }

    args = fn_args or {}
    if not isinstance(args, dict):
        return {"status": "REJECTED", "guardrail": "TOOL_ARGS_VALIDATION", "error": "工具參數必須為字典。"}

    try:
        return TOOL_REGISTRY[fn_name](**args)
    except Exception as exc:
        return {
            "status": "ERROR",
            "guardrail": "TOOL_EXECUTION_FAULT_TOLERANCE",
            "error": f"呼叫工具 {fn_name} 發生錯誤：{type(exc).__name__}: {exc}",
        }


# ==============================================================================
# 6. ReAct Agent（即時 Gemini API ＋ 零成本離線優雅降級）
# ==============================================================================

SYSTEM_PROMPT = f"""你是一位專業的「電商客戶流失預警與挽留助手」。
收到客戶編號後，請嚴格依照以下步驟呼叫工具：
1. predict_customer_churn 取得流失機率與風險訊號。
2. get_customer_profile 取得會員等級、客單價與客訴紀錄。
3. check_retention_policy 確認核准方案與預算上限。
4. execute_retention_action 執行挽留方案：
   - action_type 必須為合法代碼之一：{list(VALID_ACTION_TYPES)}
   - coupon_amount 不得超過 max_coupon_budget
   - custom_message 請寫一句簡短溫暖的繁體中文關懷話術。
5. 最後用一句白話繁體中文總結商業建議。"""


class RetentionAgent:
    """結合 Random Forest、4 項防呆護欄與 ReAct 迴圈的智慧挽留 Agent。"""

    def __init__(self, api_key: str = "", model_name: str = "gemini-2.5-flash"):
        self.api_key = (api_key or "").strip()
        self.model_name = model_name
        self.mode = "MOCK"
        self.client = None
        self.init_notice = "免費離線智慧模擬"

        if self.api_key and self.api_key not in {"你的 GEMINI_API_KEY", "YOUR_GEMINI_API_KEY"}:
            try:
                from google import genai

                self.client = genai.Client(api_key=self.api_key)
                self.mode = "GEMINI_API"
                self.init_notice = f"Gemini 即時連線（{self.model_name}）"
            except ImportError:
                self.mode = "MOCK"
                self.init_notice = "未安裝 google-genai，已自動降級為離線模式"
            except Exception as exc:
                self.mode = "MOCK"
                self.init_notice = f"Gemini 初始化失敗（{type(exc).__name__}），已自動降級為離線模式"

    def run(self, customer_id: str) -> dict[str, Any]:
        if self.mode == "GEMINI_API" and self.client is not None:
            try:
                return self._run_gemini_react(customer_id)
            except Exception as exc:
                err_str = str(exc)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
                    reason = "Gemini 免費額度暫時用完（429），已自動切換回免費離線模式！"
                elif "401" in err_str or "403" in err_str or "API_KEY" in err_str.upper() or "INVALID" in err_str.upper():
                    reason = "Gemini API Key 無效，已自動切換回免費離線模式！"
                else:
                    reason = f"Gemini 連線異常（{type(exc).__name__}），已自動切換回免費離線模式！"

                fallback_res = self._run_mock_react(customer_id)
                fallback_res["fallback_triggered"] = True
                fallback_res["fallback_reason"] = reason
                return fallback_res

        return self._run_mock_react(customer_id)

    def _run_gemini_react(self, customer_id: str) -> dict[str, Any]:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=list(TOOL_REGISTRY.values()),
            temperature=0.1,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=f"請分析客戶 {customer_id} 的流失風險並執行最適當的挽留行動。")],
            )
        ]

        trace: list[dict[str, Any]] = []
        final_text = ""

        for step in range(1, 8):
            response = self.client.models.generate_content(model=self.model_name, contents=contents, config=config)
            contents.append(response.candidates[0].content)

            if response.function_calls:
                tool_parts = []
                for fc in response.function_calls:
                    fn_name = fc.name
                    fn_args = dict(fc.args) if fc.args else {}
                    result = safe_dispatch_tool(fn_name, fn_args)
                    trace.append({"step": step, "thought": f"Gemini 決定呼叫 `{fn_name}`。", "action": fn_name, "args": fn_args, "observation": result})
                    tool_parts.append(types.Part.from_function_response(name=fn_name, response={"result": result}))
                contents.append(types.Content(role="user", parts=tool_parts))
            else:
                final_text = (response.text or "").strip()
                break

        ml_r = predict_customer_churn(customer_id)
        prof = get_customer_profile(customer_id)
        policy = check_retention_policy(prof["vip_tier"], ml_r["churn_prob"], prof["support_tickets_90d"])
        matched_log = get_latest_action_log(customer_id)

        if matched_log is None:
            action_type, coupon_amount, custom_message, log_aligned = policy["recommended_action"], 0, "（本次僅完成分析）", False
        else:
            action_type, coupon_amount, custom_message, log_aligned = (
                matched_log["action_type"],
                matched_log["coupon_amount"],
                matched_log["custom_message"],
                True,
            )

        return {
            "customer_id": customer_id,
            "mode": "GEMINI_API",
            "fallback_triggered": False,
            "fallback_reason": "",
            "vip_tier": prof["vip_tier"],
            "vip_tier_plain": prof["vip_tier_plain"],
            "avg_order_value": prof["avg_order_value"],
            "total_ltv": prof["total_ltv"],
            "churn_prob": ml_r["churn_prob"],
            "risk_level": ml_r["risk_level"],
            "risk_level_plain": ml_r["risk_level_plain"],
            "key_risk_signals": ml_r["key_risk_signals"],
            "action_type": action_type,
            "action_label_zh": ACTION_LABELS_ZH.get(action_type, action_type),
            "coupon_amount": coupon_amount,
            "need_apology_call": policy["need_apology_call"],
            "policy_note": policy["policy_note"],
            "custom_message": custom_message,
            "summary": final_text or policy["policy_note"],
            "log_aligned": log_aligned,
            "trace": trace,
        }

    def _run_mock_react(self, customer_id: str) -> dict[str, Any]:
        trace: list[dict[str, Any]] = []

        ml_args = {"customer_id": customer_id}
        ml_res = safe_dispatch_tool("predict_customer_churn", ml_args)
        trace.append({"step": 1, "thought": f"用 Random Forest 預測 {customer_id} 流失機率。", "action": "predict_customer_churn", "args": ml_args, "observation": ml_res})

        prof_args = {"customer_id": customer_id}
        profile = safe_dispatch_tool("get_customer_profile", prof_args)
        trace.append({"step": 2, "thought": "查詢會員等級、客單價與客訴次數。", "action": "get_customer_profile", "args": prof_args, "observation": profile})

        pol_args = {"vip_tier": profile["vip_tier"], "churn_prob": ml_res["churn_prob"], "support_tickets_90d": profile["support_tickets_90d"]}
        policy = safe_dispatch_tool("check_retention_policy", pol_args)
        trace.append({"step": 3, "thought": "核對公司核准方案與預算上限。", "action": "check_retention_policy", "args": pol_args, "observation": policy})

        action_code = policy["recommended_action"]
        budget = policy["max_coupon_budget"]
        if action_code == "No_Action":
            custom_msg = "客人很穩定，不用打擾。"
        elif policy["need_apology_call"]:
            custom_msg = f"非常抱歉讓您久等受氣，主管將親自致電並送上 ${budget} 專屬禮券。"
        elif action_code == "Free_Shipping_Voucher":
            custom_msg = f"好久不見！送上超商免運券（${budget}），免運帶回家！"
        else:
            custom_msg = f"感謝支持！送上 ${budget} 回饋折價券，歡迎再來逛逛！"

        exec_args = {"customer_id": customer_id, "action_type": action_code, "coupon_amount": budget, "custom_message": custom_msg}
        exec_res = safe_dispatch_tool("execute_retention_action", exec_args)
        trace.append({"step": 4, "thought": "通過防呆護欄執行動作並寫入稽核日誌。", "action": "execute_retention_action", "args": exec_args, "observation": exec_res})

        matched_log = get_latest_action_log(customer_id)
        summary = f"流失風險 {ml_res['churn_prob']*100:.0f}%，建議「{policy['recommended_action_plain']}」。" + (
            "（客訴多，務必專人致歉！）" if policy["need_apology_call"] else ""
        )

        return {
            "customer_id": customer_id,
            "mode": "MOCK",
            "fallback_triggered": False,
            "fallback_reason": "",
            "vip_tier": profile["vip_tier"],
            "vip_tier_plain": profile["vip_tier_plain"],
            "avg_order_value": profile["avg_order_value"],
            "total_ltv": profile["total_ltv"],
            "churn_prob": ml_res["churn_prob"],
            "risk_level": ml_res["risk_level"],
            "risk_level_plain": ml_res["risk_level_plain"],
            "key_risk_signals": ml_res["key_risk_signals"],
            "action_type": matched_log["action_type"] if matched_log else action_code,
            "action_label_zh": ACTION_LABELS_ZH.get(action_code, action_code),
            "coupon_amount": matched_log["coupon_amount"] if matched_log else budget,
            "need_apology_call": policy["need_apology_call"],
            "policy_note": policy["policy_note"],
            "custom_message": custom_msg,
            "summary": summary,
            "log_aligned": matched_log is not None,
            "trace": trace,
        }


# ==============================================================================
# 7. 互動式 ML 掃描 ＋ 4 選 1 機會成本全體結算引擎
# ==============================================================================


def get_week_raw_pool(scenario: dict[str, Any], playthrough_seed: int) -> pd.DataFrame:
    _, customer_db, _ = get_model_and_db()
    seed = playthrough_seed + scenario["stage_num"] * 97
    return customer_db.sample(n=scenario["pool_size"], random_state=seed)


def run_week_ml_scan(
    scenario: dict[str, Any],
    playthrough_seed: int,
    threshold_key: str = "balanced",
    sort_key: str = "expected_loss",
) -> dict[str, Any]:
    """
    Step 1：依據玩家設定的「預警門檻」與「排序策略」即時跑 Random Forest，
    從 500～2,000 筆真實資料篩選出 4 位具商業取捨張力的候選名單！
    """
    rf_model, _, _ = get_model_and_db()
    pool_df = get_week_raw_pool(scenario, playthrough_seed).copy()
    probs = rf_model.predict_proba(pool_df[FEATURE_COLS])[:, 1]
    pool_df["churn_prob"] = probs
    # 預估若流失會損失的短期單筆毛利期望值（風險 × 客單 × 25% 毛利）
    pool_df["expected_loss"] = pool_df["churn_prob"] * pool_df["avg_order_value"] * 0.25

    th_opt = next(o for o in ML_THRESHOLD_OPTIONS if o["key"] == threshold_key)
    sort_opt = next(o for o in ML_SORT_OPTIONS if o["key"] == sort_key)
    threshold = float(th_opt["threshold"])

    flagged_df = pool_df[pool_df["churn_prob"] >= threshold]
    high_df = pool_df[pool_df["churn_prob"] >= 0.65]
    mid_df = pool_df[(pool_df["churn_prob"] >= 0.40) & (pool_df["churn_prob"] < 0.65)]
    low_df = pool_df[pool_df["churn_prob"] < 0.35]

    rng = random.Random(playthrough_seed + scenario["stage_num"] * 131 + len(threshold_key) * 17 + len(sort_key) * 31)
    chosen_ids: list[str] = []

    def _pick_from(sub: pd.DataFrame, fallback: pd.DataFrame, exclude: list[str], top_n: int = 8) -> str:
        avail = sub[~sub.index.isin(exclude)]
        if len(avail) == 0:
            avail = fallback[~fallback.index.isin(exclude)]
        if sort_key == "expected_loss":
            ranked = avail.sort_values("expected_loss", ascending=False)
        elif sort_key == "risk_desc":
            ranked = avail.sort_values("churn_prob", ascending=False)
        else:
            ranked = avail.sort_values("avg_order_value", ascending=False)
        head = ranked.head(min(top_n, len(ranked)))
        return str(head.sample(1, random_state=rng.randint(1, 99999)).index[0])

    if scenario["is_all_safe_trap"]:
        # 預算陷阱週：4 位都是低風險健康客（混入高客單 VIP 誘餌）
        safe_vip = low_df[low_df["vip_tier"].isin(["Platinum", "Gold"])]
        chosen_ids.append(_pick_from(safe_vip, low_df, chosen_ids, top_n=10))
        for _ in range(3):
            chosen_ids.append(_pick_from(low_df, pool_df, chosen_ids, top_n=15))
    else:
        # 刻意創造「真實商業機會成本」：2～3 位不同客單/風險的真實流失危機客 + 1 位誘餌客！
        # 讓玩家思考「同樣都快跑了，救哪一位最值錢？放棄哪幾位傷害最小？」
        cand_pool = flagged_df if len(flagged_df) >= 12 else pool_df

        # 槽位 1：依玩家選的排序方式撈出的頭號候選
        chosen_ids.append(_pick_from(cand_pool, pool_df, chosen_ids, top_n=5))
        # 槽位 2：高風險但偏低客單（考驗：風險高但不見得最值錢！）
        small_risky = high_df[high_df["avg_order_value"] <= 1400]
        chosen_ids.append(_pick_from(small_risky, high_df, chosen_ids, top_n=10))
        # 槽位 3：高價值中高風險 VIP（若玩家選「寧可錯殺」或「客單優先」，會更有張力）
        vip_risky = pool_df[(pool_df["churn_prob"] >= 0.50) & (pool_df["vip_tier"].isin(["Gold", "Platinum"]))]
        if scenario["theme"] in {"complaint_vip", "boss_crisis"}:
            vip_risky = vip_risky[vip_risky["support_tickets_90d"] >= 2]
        chosen_ids.append(_pick_from(vip_risky, high_df, chosen_ids, top_n=8))
        # 槽位 4：若玩家設太寬門檻（wide）或依客單排序（aov_desc），混入 1 位安全高客單 VIP 干擾；否則混入 1 位中風險客
        if threshold_key == "wide" or sort_key == "aov_desc":
            safe_vip = low_df[low_df["vip_tier"].isin(["Platinum", "Gold"])]
            chosen_ids.append(_pick_from(safe_vip, low_df, chosen_ids, top_n=10))
        else:
            chosen_ids.append(_pick_from(mid_df, pool_df, chosen_ids, top_n=12))

    # 依玩家選擇的排序策略呈現 4 張卡片（讓玩家直接感受到排序策略的差異！）
    shortlist: list[dict[str, Any]] = []
    for cid in chosen_ids:
        row = pool_df.loc[cid]
        prob = float(row["churn_prob"])
        exp_loss = float(row["expected_loss"])
        shortlist.append(
            {
                "customer_id": cid,
                "vip_tier": str(row["vip_tier"]),
                "vip_tier_plain": VIP_TIER_LABELS_ZH.get(str(row["vip_tier"]), str(row["vip_tier"])),
                "avg_order_value": float(row["avg_order_value"]),
                "total_ltv": float(row["total_ltv"]),
                "days_since_last_order": int(row["days_since_last_order"]),
                "support_tickets_90d": int(row["support_tickets_90d"]),
                "cart_abandon_rate": float(row["cart_abandon_rate"]),
                "churn_prob": round(prob, 4),
                "expected_loss": round(exp_loss),
                "risk_plain": "高風險" if prob >= 0.65 else ("中風險" if prob >= 0.40 else "安全"),
            }
        )

    if sort_key == "expected_loss":
        shortlist.sort(key=lambda x: x["expected_loss"], reverse=True)
    elif sort_key == "risk_desc":
        shortlist.sort(key=lambda x: x["churn_prob"], reverse=True)
    else:
        shortlist.sort(key=lambda x: x["avg_order_value"], reverse=True)

    best_value_item = max(shortlist, key=lambda x: x["expected_loss"])

    return {
        "total_scanned": int(len(pool_df)),
        "threshold_label": th_opt["label"],
        "threshold_val": threshold,
        "sort_label": sort_opt["label"],
        "flagged_count": int(len(flagged_df)),
        "high_count": int(len(high_df)),
        "mid_count": int(len(mid_df)),
        "low_count": int(len(low_df)),
        "best_value_cid": best_value_item["customer_id"],
        "shortlist": shortlist,
    }


def _compute_dynamic_fit(profile: dict[str, Any], churn_prob: float, action_key: str) -> tuple[float, str]:
    aov = float(profile["avg_order_value"])
    tickets = int(profile["support_tickets_90d"])

    if churn_prob < 0.40:
        if action_key == "wait":
            return 0.04, "漂亮！這位客人很安全，不發券直接幫公司省下預算！"
        if action_key == "vip_care_500":
            return -0.06, "沒事打電話致歉還送 $500，不但大虧錢還過度打擾安全客！"
        return 0.01, "這位客人原本就很安全，發券只是把原本賺得到的利潤白白送出去！"

    if tickets >= 2:
        if action_key == "vip_care_500":
            return 0.48, "對症下藥！客訴多次的客戶最需要專人致歉＋誠意禮券！"
        if action_key == "coupon_250":
            return 0.16, "沒派專人致歉，單丟折價券很難真正化解客訴怒氣。"
        return -0.04, "客訴頻繁的客人最忌諱冷處理或只送小券，容易直接退坑！"

    if aov < 1000:
        if action_key == "free_ship":
            return 0.36, "精準！低客單買家送 $60 免運券剛剛好，留住人又賺錢！"
        if action_key == "coupon_120":
            return 0.30, "折價券有效，但客單不高，毛利幾乎被吃掉。"
        if action_key in {"coupon_250", "vip_care_500"}:
            return 0.34, f"過度補貼！客單才 NT$ {aov:,.0f}，送高價方案是賣一單賠一單！"
        return 0.00, "已經有明顯流失風險，完全不動作很容易直接跑掉。"

    if action_key == "wait":
        return 0.00, "流失風險偏高，放著不管很容易被競品搶走。"
    if action_key == "free_ship":
        return 0.14, f"客單達 NT$ {aov:,.0f}，只送 $60 免運券吸引力偏弱。"
    if action_key == "coupon_120":
        return 0.28, "溫和折價券剛好推一把，兼顧留存率與毛利！"
    if action_key == "coupon_250":
        return 0.36, "高額折價券對中高客單很有吸引力，毛利內仍能獲利！"
    return 0.20, "他沒客訴卻花 $500 派專人致歉，成本過高又突兀，嚴重壓縮淨利！"


def simulate_week_decision(
    scenario: dict[str, Any],
    selected_cid: str,
    action_key: str,
    current_xp: int,
    ml_scan: dict[str, Any],
    ai_advice: dict[str, Any],
    seed: int | None = None,
) -> dict[str, Any]:
    """
    4 選 1「機會成本全體結算」：
    - 玩家選中的 1 位：依方案與留存機率結算（賺錢 / 過度補貼 / 流失）。
    - 另外 3 位被放棄的客戶：同步依各自的真實 churn_prob 擲骰看「自然留下」或「流失損失」！
    - 若被放棄的名單中，流失了「商業價值遠高於你所選對象」的高危大戶，會明確呈現機會成本警訊與額外 HP 扣分！
    """
    action = next(a for a in PLAYER_ACTIONS if a["key"] == action_key)
    level_info = get_level_info(current_xp)
    cost = int(action["cost"])
    sel_item = next(x for x in ml_scan["shortlist"] if x["customer_id"] == selected_cid)

    rng = random.Random(seed)

    # 1. 結算玩家選中的這 1 位
    churn_prob = float(ai_advice["churn_prob"])
    base_stay_prob = 1.0 - churn_prob
    action_boost, blindspot_note = _compute_dynamic_fit(sel_item, churn_prob, action_key)
    level_bonus = float(level_info["bonus"])
    market_noise = round(rng.uniform(-0.07, 0.07), 4)
    final_stay_prob = min(0.88, max(0.08, base_stay_prob + action_boost + level_bonus + market_noise))
    retained = rng.random() < final_stay_prob

    aov = float(sel_item["avg_order_value"])
    realized_gross_profit = round(aov * 0.25 * rng.uniform(0.92, 1.08))

    if retained:
        net_profit = int(realized_gross_profit - cost)
        if net_profit > 0:
            outcome_type = "SUCCESS_PROFIT"
            outcome_title = "成功挽留目標客戶且賺錢！"
            outcome_summary = f"留住 {selected_cid}（{sel_item['vip_tier_plain']}）！毛利 NT$ {realized_gross_profit:,} － 成本 NT$ {cost:,} ＝ 淨賺 NT$ {net_profit:,}。"
            hp_delta, xp_earned = +6, 55
        else:
            outcome_type = "STAY_LOSS"
            outcome_title = "目標留住了，但送太多券賠錢！"
            outcome_summary = f"{selected_cid} 留下，但毛利 NT$ {realized_gross_profit:,} 不夠抵成本 NT$ {cost:,}（淨賠 NT$ {abs(net_profit):,}）。"
            hp_delta, xp_earned = -25, 40
    else:
        net_profit = -cost
        outcome_type = "CHURN_FAIL"
        outcome_title = "挽留失敗，目標客戶還是流失了..."
        outcome_summary = f"真實世界總有變數，{selected_cid} 仍選擇離開。" + (f"損失成本 NT$ {cost:,}。" if cost > 0 else "還好沒多花錢。")
        hp_delta, xp_earned = -35, 35

    # 2. 同步結算「被放棄的另外 3 位客戶」（展現真實機會成本！）
    all_four_outcomes: list[dict[str, Any]] = [
        {
            "客戶": f"🎯 {selected_cid}（你處理）",
            "等級": sel_item["vip_tier_plain"],
            "客單": f"NT$ {sel_item['avg_order_value']:,.0f}",
            "原流失率": f"{sel_item['churn_prob']*100:.0f}%",
            "本週結果": ("✅ 留住獲利" if net_profit > 0 else "⚖️ 留下但虧本") if retained else "❌ 挽留失敗流失",
            "財務影響": f"NT$ {net_profit:+,}",
        }
    ]

    missed_high_value_loss = 0
    missed_churn_names: list[str] = []

    for other in ml_scan["shortlist"]:
        if other["customer_id"] == selected_cid:
            continue
        other_stay_prob = min(0.95, max(0.05, 1.0 - other["churn_prob"] + rng.uniform(-0.05, 0.05)))
        other_stayed = rng.random() < other_stay_prob
        potential_margin = round(other["avg_order_value"] * 0.25)
        if other_stayed:
            res_txt = "✅ 沒花錢也自然留下"
            fin_txt = "省下預算！"
        else:
            res_txt = "💨 未處理・已流失"
            fin_txt = f"不扣淨利（少賺 NT$ {potential_margin:,}）"
            missed_high_value_loss += potential_margin
            missed_churn_names.append(f"{other['customer_id']}（{other['vip_tier_plain']}）")

        all_four_outcomes.append(
            {
                "客戶": f"⏭️ {other['customer_id']}（放棄）",
                "等級": other["vip_tier_plain"],
                "客單": f"NT$ {other['avg_order_value']:,.0f}",
                "原流失率": f"{other['churn_prob']*100:.0f}%",
                "本週結果": res_txt,
                "財務影響": fin_txt,
            }
        )

    # 3. 機會成本評估：若放棄了「預期損失遠大於你選的客戶」且對方真的流失，額外反映在機會成本提醒與 HP 上
    best_cid = ml_scan["best_value_cid"]
    best_item = next(x for x in ml_scan["shortlist"] if x["customer_id"] == best_cid)
    opp_note = ""
    if not scenario["is_all_safe_trap"] and selected_cid != best_cid and best_item["expected_loss"] > sel_item["expected_loss"] * 1.35:
        best_churned = any(best_cid in name for name in missed_churn_names)
        if best_churned:
            hp_delta -= 20
            opp_note = (
                f"⚠️ 機會成本警訊（不扣淨利，但扣老闆信任 HP -20）：你放棄了本週最值錢的高危客戶 {best_cid}（少賺約 NT$ {best_item['expected_loss']:,}），結果他真的跑掉了！"
            )
        else:
            opp_note = (
                f"🍀 運氣不錯！本週最值錢的高危對象其實是 {best_cid}，好險沒處理他也沒跑掉！"
            )
    elif selected_cid == best_cid and not scenario["is_all_safe_trap"]:
        opp_note = f"🏆 取捨滿分！資源有限下你精準挑中本週最值得救的大戶 {best_cid}，老闆很滿意（其餘未處理的潛在損失不扣淨利）！"
    else:
        opp_note = f"📊 另外 3 位沒處理的客人有 {len(missed_churn_names)} 人流失（屬機會成本，不扣你的真實淨利）。"

    return {
        "scenario_id": scenario["scenario_id"],
        "stage_num": scenario["stage_num"],
        "is_hidden": scenario["is_hidden"],
        "selected_cid": selected_cid,
        "picked_best_value": selected_cid == best_cid,
        "action_label": action["label"],
        "action_cost": cost,
        "outcome_type": outcome_type,
        "outcome_title": outcome_title,
        "outcome_summary": outcome_summary,
        "retained": retained,
        "realized_gross_profit": realized_gross_profit if retained else 0,
        "net_profit": net_profit,
        "hp_delta": hp_delta,
        "xp_earned": xp_earned,
        "blindspot_note": blindspot_note,
        "opp_cost_note": opp_note,
        "all_four_outcomes": all_four_outcomes,
        "prob_breakdown": {
            "base_stay_prob": round(base_stay_prob * 100, 1),
            "action_boost": round(action_boost * 100, 1),
            "level_bonus": round(level_bonus * 100, 1),
            "market_noise": round(market_noise * 100, 1),
            "final_stay_prob": round(final_stay_prob * 100, 1),
        },
    }


def evaluate_career_status(
    hp: int,
    total_net_profit: int,
    cleared_main_stages: set[int],
    boss_cleared: bool,
) -> dict[str, Any]:
    if hp <= 0:
        return {"status": "FIRED", "reason": "老闆信任值歸零！連續失誤或錯失太多大戶，你被公司開除了..."}
    if total_net_profit <= FIRED_LOSS_LIMIT:
        return {"status": "FIRED", "reason": f"幫公司虧超過 NT$ {abs(FIRED_LOSS_LIMIT):,}！財務亮紅燈，你被開除了..."}
    if boss_cleared:
        return {"status": "PROMOTED", "reason": "5 週隨機考核全破＋化解隱藏大危機！恭喜升職「AI 留存總監」＋加薪 30%！"}
    if len(cleared_main_stages) >= 5:
        if total_net_profit >= PROMOTION_PROFIT_TARGET:
            return {
                "status": "BOSS_UNLOCKED",
                "reason": f"恭喜撐過 5 週且達成業績目標（淨利 ≥ NT$ {PROMOTION_PROFIT_TARGET:,}）！隱藏升職關卡已解鎖！",
            }
        return {
            "status": "STAYED",
            "reason": f"恭喜撐過 5 週成功留在公司！但累積淨利未達升職目標 NT$ {PROMOTION_PROFIT_TARGET:,}，未觸發隱藏關卡。",
        }
    return {"status": "PLAYING", "reason": ""}


def run_batch_inspection(agent: RetentionAgent) -> tuple[pd.DataFrame, dict[str, Any]]:
    """執行 15 位代表性客戶批次巡檢（Tab 2），回傳白話 DataFrame 與商業 ROI 指標。"""
    _, _, metadata = get_model_and_db()
    batch_ids: list[str] = metadata["sample_batch_ids"]

    clear_action_logs()
    results = []
    fallback_notice = ""

    for cid in batch_ids:
        res = agent.run(cid)
        if res.get("fallback_triggered") and not fallback_notice:
            fallback_notice = res.get("fallback_reason", "")
        results.append(res)

    report_df = pd.DataFrame(results).sort_values("churn_prob", ascending=False).reset_index(drop=True)

    active_df = report_df[report_df["action_type"] != "No_Action"]
    blocked_low_risk = int(len(report_df) - len(active_df))
    total_budget = float(active_df["coupon_amount"].sum())
    expected_saved_rev = float((active_df["avg_order_value"] * 3 * 0.35).sum())
    roi_pct = ((expected_saved_rev - total_budget) / total_budget * 100.0) if total_budget > 0 else 0.0
    apology_count = int(active_df["need_apology_call"].sum())

    kpis = {
        "total_customers": int(len(report_df)),
        "active_retention_count": int(len(active_df)),
        "blocked_wasted_coupons": blocked_low_risk,
        "apology_call_count": apology_count,
        "total_budget": total_budget,
        "expected_saved_rev": expected_saved_rev,
        "roi_pct": roi_pct,
        "fallback_notice": fallback_notice,
    }
    return report_df, kpis
