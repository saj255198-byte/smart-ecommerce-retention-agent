"""
tests/test_retention_system.py
==============================
對應 docs/01_PRD_需求規格書.md 中 AC-01 至 AC-06 的可執行驗收測試套件。

執行方式：
    pytest -v
"""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_core import (  # noqa: E402
    PLAYER_ACTIONS,
    RETENTION_ACTION_LOG,
    RetentionAgent,
    build_playthrough_campaign,
    check_retention_policy,
    clear_action_logs,
    evaluate_career_status,
    execute_retention_action,
    get_latest_action_log,
    get_model_and_db,
    run_batch_inspection,
    run_week_ml_scan,
    safe_dispatch_tool,
    simulate_week_decision,
)


def test_model_and_dataset_contract() -> None:
    """AC-01: 預訓練模型與 30,000 筆資料載入契約與績效門檻。"""
    rf_model, customer_db, metadata = get_model_and_db()
    assert rf_model is not None
    assert len(customer_db) == 30000
    assert metadata["metrics"]["roc_auc"] >= 0.85
    assert metadata["metrics"]["recall_churn"] >= 0.70


def test_policy_budget_aligned_with_player_actions() -> None:
    """AC-02: 5 階方案金額與政策核准上限 100% 對齊。"""
    allowed_budgets = {a["cost"] for a in PLAYER_ACTIONS}
    for tier in ["Bronze", "Silver", "Gold", "Platinum"]:
        for prob in [0.10, 0.50, 0.80]:
            for tickets in [0, 2]:
                pol = check_retention_policy(tier, prob, tickets)
                assert pol["max_coupon_budget"] in allowed_budgets


def test_four_enterprise_guardrails() -> None:
    """AC-03: 4 道企業級防呆護欄攔截契約與日誌上限保護。"""
    _, _, metadata = get_model_and_db()
    cid = metadata["sample_batch_ids"][0]

    # 護欄 1: 工具白名單與容錯
    res_wl = safe_dispatch_tool("delete_customer_db", {"customer_id": cid})
    assert res_wl["status"] == "REJECTED" and res_wl["guardrail"] == "TOOL_WHITELIST"

    res_args = safe_dispatch_tool("predict_customer_churn", "not_a_dict")  # type: ignore[arg-type]
    assert res_args["status"] == "REJECTED" and res_args["guardrail"] == "TOOL_ARGS_VALIDATION"

    res_err = safe_dispatch_tool("predict_customer_churn", {"wrong_param": 123})
    assert res_err["status"] == "ERROR" and res_err["guardrail"] == "TOOL_EXECUTION_FAULT_TOLERANCE"

    # 護欄 2: action_type 合法代碼驗證
    res_drift = execute_retention_action(cid, "發放折價券", 100, "測試")
    assert res_drift["status"] == "REJECTED" and res_drift["guardrail"] == "ACTION_TYPE_VALIDATION"

    # 護欄 3: 預算上限硬鎖（負數與超額皆攔截）
    res_neg = execute_retention_action(cid, "Basic_Coupon_High", -10, "負數測試")
    assert res_neg["status"] == "REJECTED" and res_neg["guardrail"] == "BUDGET_CAP_GUARDRAIL"

    res_over = execute_retention_action(cid, "Basic_Coupon_High", 9999, "超額測試")
    assert res_over["status"] == "REJECTED" and res_over["guardrail"] == "BUDGET_CAP_GUARDRAIL"

    # 護欄 4: 依 customer_id 精準對帳 + 500 筆環形上限
    clear_action_logs()
    for _ in range(515):
        execute_retention_action(cid, "No_Action", 0, "cap test")
    assert len(RETENTION_ACTION_LOG) == 500
    assert get_latest_action_log(cid) is not None
    assert get_latest_action_log("CUST_NON_EXISTENT") is None


def test_gemini_graceful_fallback_no_key_leak() -> None:
    """AC-04: Gemini API 無效金鑰自動優雅降級且不外洩金鑰字串。"""
    _, _, metadata = get_model_and_db()
    cid = metadata["sample_batch_ids"][0]
    fake_secret = "AIzaSyFakeSecretKeyDoNotLeak99999"

    agent = RetentionAgent(api_key=fake_secret)
    res = agent.run(cid)
    assert res["fallback_triggered"] is True
    assert res["mode"] == "MOCK"
    assert fake_secret not in res["fallback_reason"]


def test_dynamic_campaign_ml_controls_and_opportunity_cost() -> None:
    """AC-05: 10 種事件隨機抽 5 週、ML 門檻調校差異、4 人機會成本結算與職場結局判定。"""
    w1, _ = build_playthrough_campaign(101)
    w2, _ = build_playthrough_campaign(202)
    assert [x["event_id"] for x in w1] != [x["event_id"] for x in w2]
    assert len({x["event_id"] for x in w1}) == 5

    scan_strict = run_week_ml_scan(w1[0], 101, threshold_key="strict", sort_key="expected_loss")
    scan_wide = run_week_ml_scan(w1[0], 101, threshold_key="wide", sort_key="aov_desc")
    assert scan_wide["flagged_count"] > scan_strict["flagged_count"]
    assert len(scan_strict["shortlist"]) == 4

    agent = RetentionAgent(api_key="")
    picked_id = scan_strict["shortlist"][0]["customer_id"]
    adv = agent.run(picked_id)
    sim = simulate_week_decision(w1[0], picked_id, "coupon_120", 0, scan_strict, adv, seed=42)
    assert len(sim["all_four_outcomes"]) == 4
    assert 8.0 <= sim["prob_breakdown"]["final_stay_prob"] <= 88.0

    assert evaluate_career_status(0, 500, {1, 2}, False)["status"] == "FIRED"
    assert evaluate_career_status(80, -800, {1, 2}, False)["status"] == "FIRED"
    assert evaluate_career_status(80, 1000, {1, 2, 3, 4, 5}, False)["status"] == "STAYED"
    assert evaluate_career_status(80, 3500, {1, 2, 3, 4, 5}, False)["status"] == "BOSS_UNLOCKED"
    assert evaluate_career_status(80, 4000, {1, 2, 3, 4, 5}, True)["status"] == "PROMOTED"


def test_batch_roi_inspection() -> None:
    """驗證 Tab 2 15 位代表客戶批次巡檢與 ROI 計算。"""
    agent = RetentionAgent(api_key="")
    df_rep, kpis = run_batch_inspection(agent)
    assert len(df_rep) == 15
    assert kpis["blocked_wasted_coupons"] > 0
    assert kpis["roi_pct"] > 0


def test_e2e_streamlit_ui_and_xss_protection() -> None:
    """AC-06: Streamlit 端對端互動流程、XSS 注入防護與零縮排 HTML 檢查。"""
    app_path = str(PROJECT_ROOT / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    [b for b in at.button if "接受任務" in b.label][0].click().run()
    [b for b in at.button if "開始用機器學習掃描" in b.label][0].click().run()
    [b for b in at.button if b.label.startswith("🎯 救 ")][0].click().run()

    # 注入惡意 XSS 內容驗證 html.escape()
    adv_copy = dict(at.session_state["selected_agent_adv"])
    adv_copy["mode"] = "GEMINI_API"
    adv_copy["summary"] = "<script>alert('xss')</script>"
    adv_copy["custom_message"] = "<img src=x onerror=alert(1)>"
    at.session_state["selected_agent_adv"] = adv_copy
    at.run()
    assert not at.exception

    rendered_md = "\n".join(m.value or "" for m in at.markdown)
    assert "<script>alert('xss')</script>" not in rendered_md
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in rendered_md

    [b for b in at.button if "免運券" in b.label][0].click().run()
    assert not at.exception

    for label in ["測試護欄 1", "測試護欄 2", "測試護欄 3", "測試護欄 4"]:
        [b for b in at.button if label in b.label][0].click().run()
        assert not at.exception

    for m in at.markdown:
        val = m.value or ""
        if "<div" in val:
            for line in val.splitlines():
                assert not line.startswith("    "), f"Indented HTML bug: {line!r}"
