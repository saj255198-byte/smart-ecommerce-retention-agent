"""
app.py
======
《電商客戶流失預警與挽留》
用機器學習提早抓出快流失的客人，再請智慧助手評估最省錢的挽留方案（Random Forest × ReAct Agent 專題）
- 單屏狀態機切換（INTRO → 掃描選客 → AI 診斷出招 → 結算 → 第 5 週總結畫面 → 隱藏升職關），完全避免上下來回捲動
- 每次重玩皆從 30,000 筆真實資料動態抽出全新候選名單，由玩家根據 ML 數據自主判斷優先處理對象
- 無左側選單，Gemini API 設定直接置於右上角（已支援 google-genai 即時連線＋自動優雅降級）
"""

from __future__ import annotations

import html
import random

import pandas as pd
import plotly.express as px
import streamlit as st

from agent_core import (
    FIRED_LOSS_LIMIT,
    INITIAL_HP,
    MAX_HP,
    ML_SORT_OPTIONS,
    ML_THRESHOLD_OPTIONS,
    PLAYER_ACTIONS,
    PROMOTION_PROFIT_TARGET,
    TOOL_PLAIN_EXPLANATIONS,
    VALID_ACTION_TYPES,
    VIP_TIER_LABELS_ZH,
    RetentionAgent,
    build_playthrough_campaign,
    clear_action_logs,
    evaluate_career_status,
    execute_retention_action,
    get_latest_action_log,
    get_level_info,
    get_model_and_db,
    get_week_raw_pool,
    run_batch_inspection,
    run_week_ml_scan,
    safe_dispatch_tool,
    simulate_week_decision,
)

# ==============================================================================
# 安全 HTML 渲染器（移除所有行首空白，杜絕 Markdown 誤判為程式碼區塊）
# ==============================================================================


def render_html(html: str) -> None:
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def rpg_bar_html(pct: float, color: str) -> str:
    clamped = max(0.0, min(100.0, pct))
    return (
        f'<div class="rpg-bar-wrap">'
        f'<div class="rpg-bar-fill" style="width:{clamped:.1f}%; background:{color};"></div>'
        f"</div>"
    )


# ==============================================================================
# 頁面設定與 Pixel Soul CSS
# ==============================================================================

st.set_page_config(
    page_title="電商客戶流失預警與挽留",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DotGothic16&family=Press+Start+2P&display=swap');

    section[data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    button[kind="headerNoPadding"] {
        display: none !important;
    }

    .stApp {
        background-color: #0a0a0f !important;
        background-image:
            radial-gradient(2px 2px at 12% 18%, rgba(255,255,255,0.5) 50%, transparent 50%),
            radial-gradient(2px 2px at 28% 72%, rgba(255,255,0,0.4) 50%, transparent 50%),
            radial-gradient(2px 2px at 48% 26%, rgba(0,204,255,0.4) 50%, transparent 50%),
            radial-gradient(2px 2px at 74% 80%, rgba(255,255,255,0.4) 50%, transparent 50%),
            radial-gradient(2px 2px at 88% 22%, rgba(61,255,61,0.4) 50%, transparent 50%);
        color: #f2f2f2 !important;
        font-family: 'DotGothic16', 'Noto Sans TC', monospace !important;
    }

    header[data-testid="stHeader"] {
        background-color: rgba(10, 10, 15, 0.85) !important;
        border-bottom: 1px solid #222222;
    }

    .block-container {
        max-width: 1100px !important;
        padding-top: 3.8rem !important;
        padding-bottom: 2.2rem !important;
    }

    *, *::before, *::after {
        border-radius: 0px !important;
    }

    h1, h2, h3, h4, p, li, label, span, div {
        color: #f2f2f2;
    }

    .pixel-font {
        font-family: 'Press Start 2P', 'DotGothic16', monospace !important;
        letter-spacing: 0.4px;
    }

    .pixel-frame {
        background: #000000;
        margin: 4px 4px 10px 4px;
        padding: 14px 18px;
        position: relative;
        box-shadow: 0 -4px currentColor, 0 4px currentColor, -4px 0 currentColor, 4px 0 currentColor;
    }
    .pixel-frame::before {
        content: "";
        pointer-events: none;
        position: absolute;
        inset: 6px;
        box-shadow: 0 -2px currentColor, 0 2px currentColor, -2px 0 currentColor, 2px 0 currentColor;
    }
    .pf-yellow { color: #ffff00; }
    .pf-red    { color: #ff3b3b; }
    .pf-green  { color: #3dff3d; }
    .pf-cyan   { color: #00ccff; }
    .pf-orange { color: #ff6600; }

    .equal-card {
        min-height: 225px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .pick-card {
        min-height: 195px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        padding: 12px 14px !important;
    }

    .pf-body {
        color: #f2f2f2 !important;
        font-size: 0.95rem;
        line-height: 1.65;
    }

    .rpg-bar-wrap {
        background: #1a1a1a;
        border: 2px solid #555555;
        height: 13px;
        width: 100%;
        position: relative;
        overflow: hidden;
        margin-top: 4px;
    }
    .rpg-bar-fill {
        height: 100%;
        position: relative;
        transition: width 0.3s ease;
    }
    .rpg-bar-fill::after {
        content: "";
        position: absolute;
        inset: 0;
        background: repeating-linear-gradient(90deg, transparent 0 6px, #000000 6px 8px);
    }

    .stepper {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin: 6px 4px 10px 4px;
    }
    .step-item {
        background: #000000;
        border: 2px solid #333333;
        padding: 6px 10px;
        text-align: center;
        font-size: 0.88rem;
        color: #777777 !important;
    }
    .step-active {
        border-color: #ffff00 !important;
        color: #ffff00 !important;
        font-weight: 700;
    }
    .step-done {
        border-color: #3dff3d !important;
        color: #3dff3d !important;
    }

    .hud-grid {
        display: grid;
        grid-template-columns: 1.25fr 1.15fr 1.25fr 0.95fr;
        gap: 12px;
        align-items: center;
    }
    .hud-label {
        font-size: 0.76rem;
        color: #a8a8a8 !important;
        margin-bottom: 2px;
    }
    .hud-val {
        font-family: 'Press Start 2P', 'DotGothic16', monospace;
        font-size: 0.9rem;
    }

    .mini-stats-2 {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px;
        margin-top: 8px;
    }
    .mini-stat {
        background: #0d0d16;
        border: 1px solid #333333;
        padding: 5px 7px;
        font-size: 0.82rem;
    }

    .funnel-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 8px;
        margin: 4px 4px 10px 4px;
    }
    .funnel-box {
        background: #000000;
        border: 2px solid #333333;
        padding: 8px 10px;
        text-align: center;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: transparent;
        border-bottom: 2px solid #333333;
        padding: 4px 4px 8px 4px !important;
        overflow: visible !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }
    .stTabs [data-baseweb="tab"] {
        background: #000000 !important;
        border: 2px solid #333333 !important;
        color: #a8a8a8 !important;
        padding: 8px 16px !important;
        font-family: 'DotGothic16', monospace !important;
        font-size: 0.94rem !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        border: 2px solid #ffff00 !important;
        color: #ffff00 !important;
        box-shadow: 0 0 0 1px #ffff00;
    }

    .stButton > button, .stPopover > button {
        background-color: #000000 !important;
        color: #ffff00 !important;
        border: 2px solid #ffff00 !important;
        padding: 0.5rem 0.75rem !important;
        font-family: 'DotGothic16', monospace !important;
        font-size: 0.9rem !important;
        transition: transform 0.12s ease, background-color 0.12s ease !important;
    }
    .stButton > button:hover, .stPopover > button:hover {
        background-color: #ffff00 !important;
        color: #000000 !important;
        transform: translate(-2px, -2px) !important;
    }
    .stButton > button:hover p, .stPopover > button:hover p {
        color: #000000 !important;
    }
    .stButton > button[kind="primary"] {
        border-color: #3dff3d !important;
        color: #3dff3d !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #3dff3d !important;
        color: #000000 !important;
    }

    div[data-testid="stMetric"] {
        background: #000000;
        border: 2px solid #333333;
        padding: 10px 12px;
    }
    div[data-testid="stMetricValue"] {
        color: #3dff3d !important;
        font-family: 'DotGothic16', monospace !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #a8a8a8 !important;
    }
    div[data-testid="stExpander"] {
        background: #000000 !important;
        border: 2px solid #333333 !important;
    }
    </style>
    """
)


@st.cache_resource(show_spinner="載入預訓練模型中...")
def load_cached_resources():
    return get_model_and_db()


rf_model, customer_db, metadata = load_cached_resources()


# ==============================================================================
# Session State 單屏狀態機（避免上下來回捲動）
# view_mode: "INTRO" | "PLAYING" | "WEEK5_SUMMARY"
# ==============================================================================


def reset_game_state(skip_intro: bool = False) -> None:
    seed = random.randint(1, 99999)
    main_weeks, boss_ev = build_playthrough_campaign(seed)
    st.session_state["view_mode"] = "PLAYING" if skip_intro else "INTRO"
    st.session_state["playthrough_seed"] = seed
    st.session_state["campaign_weeks"] = main_weeks
    st.session_state["campaign_boss"] = boss_ev
    st.session_state["hp"] = INITIAL_HP
    st.session_state["player_xp"] = 0
    st.session_state["total_net_profit"] = 0
    st.session_state["current_stage_num"] = 1
    st.session_state["cleared_main_stages"] = set()
    st.session_state["boss_cleared"] = False
    st.session_state["week_ml_scans"] = {}
    st.session_state["selected_cid"] = None
    st.session_state["selected_agent_adv"] = None
    st.session_state["last_sim_result"] = None
    st.session_state["decisions_history"] = []


def init_session_state() -> None:
    if "hp" not in st.session_state:
        reset_game_state(skip_intro=False)
    for k, v in {
        "gemini_api_key": "",
        "gemini_model": "gemini-2.5-flash",
        "batch_report_df": None,
        "batch_kpis": None,
        "guardrail_test_output": None,
        "tech_trace_result": None,
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()


# ==============================================================================
# 頂部標題列（保留「電商客戶流失預警與挽留」，不放 AI Agent）＋ 右上角 Gemini API 設定
# ==============================================================================

head_l, head_r = st.columns([3.5, 1.25], vertical_alignment="center")
with head_l:
    render_html(
        """
        <div style="margin-bottom:2px;">
            <span class="pixel-font" style="color:#ffff00; font-size:1.28rem; text-shadow:2px 2px #333;">
                🛡️ 電商客戶流失預警與挽留
            </span>
            <div style="color:#00ccff; font-size:0.86rem; margin-top:4px;">
                用機器學習提早抓出快流失的客人，再請智慧助手評估最省錢的挽留方案（Random Forest × ReAct Agent 專題）
            </div>
        </div>
        """
    )

with head_r:
    with st.popover("⚙️ Gemini API 設定（選填）", width="stretch"):
        st.caption("預設免費離線模式即可完整遊玩！若遇 429 額度用完或金鑰錯誤會自動無縫降級。")
        st.session_state["gemini_api_key"] = st.text_input(
            "Gemini API Key",
            value=st.session_state["gemini_api_key"],
            type="password",
            placeholder="貼上 AIza... 開頭的金鑰",
        )
        st.session_state["gemini_model"] = st.selectbox(
            "選擇模型",
            options=["gemini-2.5-flash", "gemini-2.0-flash"],
            index=0 if st.session_state["gemini_model"] == "gemini-2.5-flash" else 1,
        )
        st.markdown(
            """
            **🔑 如何免費取得 Gemini API Key？**
            1. 前往 [Google AI Studio 金鑰頁面](https://aistudio.google.com/apikey)
            2. 登入 Google 帳號並點選 **「Create API key」**
            3. 複製產生的金鑰貼回上方輸入框即可即時體驗！
            """
        )

agent = RetentionAgent(
    api_key=st.session_state["gemini_api_key"],
    model_name=st.session_state["gemini_model"],
)

mode_color = "#00ccff" if agent.mode == "GEMINI_API" else "#3dff3d"
safe_init_notice = html.escape(str(agent.init_notice))
render_html(
    f"""
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; font-size:0.8rem; color:#a8a8a8;">
        <span>📌 運行引擎：<b style="color:{mode_color};">{safe_init_notice}</b></span>
        <span>🧠 預訓練模型：30,000 筆資料訓練｜辨識力 ROC-AUC {metadata['metrics']['roc_auc']:.2f}</span>
    </div>
    """
)

tab1, tab2, tab3 = st.tabs(
    [
        "🎮 AI 工程師實戰考核",
        "📖 玩家致勝攻略",
        "🛠️ 技術架構與防呆護欄",
    ]
)


# ==============================================================================
# TAB 1：單屏式 AI 工程師實戰（不上下捲動、每輪動態真資料、玩家自主選客！）
# ==============================================================================

with tab1:
    view_mode = st.session_state["view_mode"]

    # 畫面 0：新人報到簡報
    if view_mode == "INTRO":
        render_html(
            f"""
            <div class="pixel-frame pf-yellow">
                <div class="pixel-font" style="color:#ffff00; font-size:1.02rem; margin-bottom:10px;">
                    📋 新人報到簡報：你的 AI 工程師 5 週考核！
                </div>
                <div class="pf-body">
                    * <b>你的身分</b>：剛入職電商公司的 <b style="color:#00ccff;">AI 工程師</b>。<br>
                    * <b>主管交辦</b>：公司有 <b>30,000 筆客戶資料</b>，每週都有大批客人悄悄流失！<br>
                    * <b>你的實戰流程</b>：<b style="color:#3dff3d;">① 用機器學習掃描整批真實資料</b> → <b style="color:#00ccff;">② 從名單中自己判斷該優先救誰並問 AI 助手</b> → <b style="color:#ffff00;">③ 拍板最賺錢的挽留方案</b>。<br>
                    * <b>職場規則</b>：❤️ 信任值歸零或虧超過 <b>NT$ {abs(FIRED_LOSS_LIMIT):,}</b> 會被開除；撐過 <b>5 週</b>留在公司；淨利達標 <b>NT$ {PROMOTION_PROFIT_TARGET:,}</b> 解鎖隱藏大危機，通過直接<b>升職加薪</b>！
                </div>
            </div>
            """
        )
        if st.button("🚀 接受任務！開始第 1 週工作台", type="primary", width="stretch"):
            st.session_state["view_mode"] = "PLAYING"
            st.rerun()

    else:
        hp = int(st.session_state["hp"])
        xp = int(st.session_state["player_xp"])
        net_profit = int(st.session_state["total_net_profit"])
        cleared_main: set[int] = st.session_state["cleared_main_stages"]
        boss_cleared: bool = bool(st.session_state["boss_cleared"])

        lvl = get_level_info(xp)
        career = evaluate_career_status(hp, net_profit, cleared_main, boss_cleared)

        # 頂部 RPG 狀態 HUD（常駐一行，精簡不佔空間）
        hp_color = "#3dff3d" if hp >= 60 else ("#ff6600" if hp >= 35 else "#ff3b3b")
        profit_color = "#3dff3d" if net_profit > 0 else ("#ff3b3b" if net_profit < 0 else "#ffff00")

        stage_dots = ""
        for n in range(1, 6):
            if n in cleared_main:
                stage_dots += '<span style="color:#3dff3d; margin-right:4px;">■</span>'
            elif n == st.session_state["current_stage_num"]:
                stage_dots += '<span style="color:#ffff00; margin-right:4px;">▶</span>'
            else:
                stage_dots += '<span style="color:#444444; margin-right:4px;">□</span>'
        if career["status"] in {"BOSS_UNLOCKED", "PROMOTED"} or st.session_state["current_stage_num"] == 6:
            stage_dots += f'<span style="color:{"#3dff3d" if boss_cleared else "#ff6600"}; margin-left:4px;">👑</span>'

        hud_col, reset_col = st.columns([6.0, 0.9], vertical_alignment="center")
        with hud_col:
            render_html(
                f"""
                <div class="pixel-frame pf-yellow" style="padding:10px 14px; margin-bottom:6px;">
                    <div class="hud-grid">
                        <div>
                            <div class="hud-label">❤️ 老闆信任值 (HP)</div>
                            <div class="hud-val" style="color:{hp_color};">{hp}/{MAX_HP}</div>
                            {rpg_bar_html(hp / MAX_HP * 100, hp_color)}
                        </div>
                        <div>
                            <div class="hud-label">💰 淨利 / 升職目標 ${PROMOTION_PROFIT_TARGET:,}</div>
                            <div class="hud-val" style="color:{profit_color};">NT$ {net_profit:+,}</div>
                            {rpg_bar_html(max(0, net_profit) / PROMOTION_PROFIT_TARGET * 100, "#3dff3d" if net_profit >= PROMOTION_PROFIT_TARGET else "#00ccff")}
                        </div>
                        <div>
                            <div class="hud-label">⭐ LV.{lvl['level']} {lvl['title']}</div>
                            <div class="hud-val" style="color:#ffff00;">{xp} XP（+{lvl['bonus']*100:.0f}%）</div>
                            {rpg_bar_html(lvl['progress'] * 100, "#ffff00")}
                        </div>
                        <div>
                            <div class="hud-label">🗺️ 考核進度 ({len(cleared_main)}/5 週)</div>
                            <div style="font-size:1.1rem;">{stage_dots}</div>
                        </div>
                    </div>
                </div>
                """
            )
        with reset_col:
            if st.button("🔄 重玩", width="stretch"):
                reset_game_state(skip_intro=True)
                st.rerun()

        # 專屬結局畫面 1：被公司開除
        if career["status"] == "FIRED":
            render_html(
                f"""
                <div class="pixel-frame pf-red">
                    <div class="pixel-font" style="color:#ff3b3b; font-size:1.1rem; margin-bottom:8px;">
                        💀 GAME OVER — 你被公司開除了！
                    </div>
                    <div class="pf-body">
                        * {career['reason']}<br>
                        * 成績：撐過 <b>{len(cleared_main)}/5 週</b> ｜ 累積淨利 <b>NT$ {net_profit:+,}</b>
                    </div>
                </div>
                """
            )
            if st.button("🔄 重新入職，用全新隨機名單再挑戰！", type="primary", width="stretch"):
                reset_game_state(skip_intro=True)
                st.rerun()

        # 專屬結局畫面 2：升職加薪大結局
        elif career["status"] == "PROMOTED":
            render_html(
                f"""
                <div class="pixel-frame pf-green">
                    <div class="pixel-font" style="color:#3dff3d; font-size:1.1rem; margin-bottom:8px;">
                        🏆 隱藏危機解除 — 恭喜升職加薪！
                    </div>
                    <div class="pf-body">
                        * {career['reason']}<br>
                        * 總戰績：5 週全破 ＋ 黑卡大危機制霸 ｜ 淨賺 <b style="color:#3dff3d;">NT$ {net_profit:+,}</b> ｜ HP <b>{hp}/{MAX_HP}</b>
                    </div>
                </div>
                """
            )
            if st.button("🔄 再玩一輪全新名單，刷新最高淨利！", type="primary", width="stretch"):
                reset_game_state(skip_intro=True)
                st.rerun()

        # 專屬轉場畫面 3：第 5 週考核總結畫面（乾淨獨立一頁，絕不殘留第 5 關卡片！）
        elif view_mode == "WEEK5_SUMMARY":
            unlocked_boss = career["status"] == "BOSS_UNLOCKED"
            frame_cls = "pf-orange" if unlocked_boss else "pf-yellow"
            head_col = "#ff6600" if unlocked_boss else "#ffff00"
            title_txt = "🏢 5 週考核總結：成功留任 ＋ 👑 隱藏升職關解鎖！" if unlocked_boss else "🏢 5 週考核總結：驚險留在公司！"
            render_html(
                f"""
                <div class="pixel-frame {frame_cls}">
                    <div class="pixel-font" style="color:{head_col}; font-size:1.02rem; margin-bottom:10px;">
                        {title_txt}
                    </div>
                    <div class="pf-body">
                        * {career['reason']}<br>
                        * 5 週總計：老闆信任值 <b>{hp}/{MAX_HP}</b> ｜ 累積淨利 <b style="color:{profit_color};">NT$ {net_profit:+,}</b> ｜ 最終稱號 <b>LV.{lvl['level']} {lvl['title']}</b>
                    </div>
                </div>
                """
            )
            if st.session_state["decisions_history"]:
                st.dataframe(pd.DataFrame(st.session_state["decisions_history"]), width="stretch", hide_index=True)

            if unlocked_boss:
                if st.button("👑 進入隱藏 BOSS 關（通過立刻升職加薪！）", type="primary", width="stretch"):
                    st.session_state["current_stage_num"] = 6
                    st.session_state["view_mode"] = "PLAYING"
                    st.session_state["selected_cid"] = None
                    st.session_state["selected_agent_adv"] = None
                    st.session_state["last_sim_result"] = None
                    st.rerun()
            else:
                if st.button("🔄 重玩挑戰「賺錢通關」解鎖隱藏升職關！", type="primary", width="stretch"):
                    reset_game_state(skip_intro=True)
                    st.rerun()

        # 單屏式關卡工作台（PLAYING）
        else:
            cur_num = int(st.session_state["current_stage_num"])
            if "campaign_weeks" not in st.session_state:
                main_weeks, boss_ev = build_playthrough_campaign(st.session_state["playthrough_seed"])
                st.session_state["campaign_weeks"] = main_weeks
                st.session_state["campaign_boss"] = boss_ev
            scenario = (
                st.session_state["campaign_boss"]
                if cur_num == 6
                else st.session_state["campaign_weeks"][min(cur_num - 1, 4)]
            )
            ml_scan = st.session_state["week_ml_scans"].get(cur_num)
            selected_cid = st.session_state["selected_cid"]
            agent_adv = st.session_state["selected_agent_adv"]
            last_sim = st.session_state["last_sim_result"]

            # 決定目前單屏要顯示哪一個聚焦階段，避免上下堆疊捲動！
            if last_sim is not None and last_sim["stage_num"] == cur_num:
                sub_step = 4  # 結算畫面
            elif ml_scan is None:
                sub_step = 1  # 未掃描
            elif selected_cid is None:
                sub_step = 2  # 已掃描，請玩家從 4 位真實名單中自主選客
            else:
                sub_step = 3  # 已選客並詢問 AI 助手，準備拍板出招

            s_col = "#ff6600" if scenario["is_hidden"] else "#ffff00"
            render_html(
                f"""
                <div style="margin:2px 4px 4px 4px;">
                    <span class="pixel-font" style="color:{s_col}; font-size:0.84rem;">{scenario['code_label']}</span>
                    <span style="font-size:1.08rem; font-weight:700; margin-left:8px;">{scenario['title']}</span>
                    <span style="color:#a8a8a8; font-size:0.88rem; margin-left:8px;">— {scenario['boss_order']}</span>
                </div>
                <div class="stepper">
                    <div class="step-item {'step-done' if sub_step > 1 else 'step-active'}">① ML 掃描 {scenario['pool_size']:,} 筆資料</div>
                    <div class="step-item {'step-done' if sub_step > 2 else ('step-active' if sub_step == 2 else '')}">② 自己挑選優先處理對象</div>
                    <div class="step-item {'step-done' if sub_step > 3 else ('step-active' if sub_step == 3 else '')}">③ 看 AI 建議並拍板方案</div>
                </div>
                """
            )

            # ── 視圖 1：未掃描（由 AI 工程師自選 ML 預警門檻與排序策略！） ──
            if sub_step == 1:
                raw_pool = get_week_raw_pool(scenario, st.session_state["playthrough_seed"]).head(4).reset_index()
                raw_preview = pd.DataFrame(
                    {
                        "客戶編號": raw_pool["customer_id"],
                        "會員等級": raw_pool["vip_tier"].map(lambda x: VIP_TIER_LABELS_ZH.get(x, x)),
                        "平均客單": raw_pool["avg_order_value"].map(lambda x: f"NT$ {x:,.0f}"),
                        "未下單天數": raw_pool["days_since_last_order"].map(lambda x: f"{int(x)} 天"),
                        "客訴次數": raw_pool["support_tickets_90d"].map(lambda x: f"{int(x)} 次"),
                        "流失風險": ["❓ 尚未掃描"] * len(raw_pool),
                    }
                )
                st.caption(f"💡 **人工看 {scenario['pool_size']:,} 筆資料太慢了！** 先告訴電腦「警報要多敏感」和「先把誰排前面」，讓機器學習 1 秒幫你篩名單（以下預覽前 4 筆）：")
                st.dataframe(raw_preview, width="stretch", hide_index=True)

                cfg_l, cfg_r = st.columns(2, gap="medium")
                with cfg_l:
                    th_map = {o["label"]: o["key"] for o in ML_THRESHOLD_OPTIONS}
                    chosen_th_label = st.selectbox(
                        "🎯 警報要設多敏感？（抓出多少名單）",
                        options=list(th_map.keys()),
                        index=1,
                        key=f"ml_th_{cur_num}",
                    )
                    th_key = th_map[chosen_th_label]
                    th_desc = next(o["desc"] for o in ML_THRESHOLD_OPTIONS if o["key"] == th_key)
                    st.caption(th_desc)
                with cfg_r:
                    sort_map = {o["label"]: o["key"] for o in ML_SORT_OPTIONS}
                    chosen_sort_label = st.selectbox(
                        "📊 幫你把誰排在最前面？",
                        options=list(sort_map.keys()),
                        index=0,
                        key=f"ml_sort_{cur_num}",
                    )
                    sort_key = sort_map[chosen_sort_label]
                    sort_desc = next(o["desc"] for o in ML_SORT_OPTIONS if o["key"] == sort_key)
                    st.caption(sort_desc)

                if st.button(f"🔍 Step 1：開始用機器學習掃描這 {scenario['pool_size']:,} 筆資料", type="primary", width="stretch"):
                    with st.spinner(f"正在用 Random Forest 掃描 {scenario['pool_size']:,} 筆真實客戶資料..."):
                        st.session_state["week_ml_scans"][cur_num] = run_week_ml_scan(
                            scenario,
                            st.session_state["playthrough_seed"],
                            threshold_key=th_key,
                            sort_key=sort_key,
                        )
                    st.rerun()

            # ── 視圖 2：掃描完成 → 4 選 1 機會成本決策（只能救 1 位，另 3 位將放生！） ──
            elif sub_step == 2:
                render_html(
                    f"""
                    <div class="funnel-grid">
                        <div class="funnel-box"><div class="hud-label">📂 已掃描</div><div class="pixel-font" style="color:#00ccff; font-size:0.95rem;">{ml_scan['total_scanned']:,} 人</div></div>
                        <div class="funnel-box" style="border-color:#ffff00;"><div class="hud-label">🎯 門檻命中</div><div class="pixel-font" style="color:#ffff00; font-size:0.95rem;">{ml_scan['flagged_count']:,} 人</div></div>
                        <div class="funnel-box" style="border-color:#ff3b3b;"><div class="hud-label">🔴 高風險(≥65%)</div><div class="pixel-font" style="color:#ff3b3b; font-size:0.95rem;">{ml_scan['high_count']:,} 人</div></div>
                        <div class="funnel-box" style="border-color:#3dff3d;"><div class="hud-label">🟢 安全免發券</div><div class="pixel-font" style="color:#3dff3d; font-size:0.95rem;">{ml_scan['low_count']:,} 人</div></div>
                    </div>
                    """
                )
                cap_l, cap_r = st.columns([4.6, 1.3], vertical_alignment="center")
                with cap_l:
                    st.caption(
                        f"⚖️ **本週額度只能優先救 1 位（其餘 3 位放生結算機會成本）！** "
                        f"目前設定：`{ml_scan['threshold_label']}` ｜ `{ml_scan['sort_label']}`"
                    )
                with cap_r:
                    if st.button("⚙️ 重調 ML 參數", key=f"rescan_{cur_num}", width="stretch"):
                        st.session_state["week_ml_scans"].pop(cur_num, None)
                        st.rerun()

                pick_cols = st.columns(4, gap="small")
                for idx, item in enumerate(ml_scan["shortlist"]):
                    prob_pct = item["churn_prob"] * 100
                    r_col = "#ff3b3b" if prob_pct >= 65 else ("#ff6600" if prob_pct >= 40 else "#3dff3d")
                    b_cls = "pf-red" if prob_pct >= 65 else ("pf-orange" if prob_pct >= 40 else "pf-green")
                    with pick_cols[idx]:
                        render_html(
                            f"""
                            <div class="pixel-frame {b_cls} pick-card">
                                <div>
                                    <div style="font-size:0.95rem; font-weight:700; color:#fff;">{item['customer_id']}</div>
                                    <div style="font-size:0.78rem; color:#00ccff;">{item['vip_tier_plain']} ｜ 💸潛損 ${item['expected_loss']:,}</div>
                                    <div class="mini-stats-2">
                                        <div class="mini-stat">🛒 ${item['avg_order_value']:,.0f}</div>
                                        <div class="mini-stat">⏰ {item['days_since_last_order']}天</div>
                                        <div class="mini-stat">💬 {item['support_tickets_90d']}客訴</div>
                                        <div class="mini-stat">⚠️ 棄{item['cart_abandon_rate']*100:.0f}%</div>
                                    </div>
                                </div>
                                <div style="margin-top:8px;">
                                    <div style="display:flex; justify-content:space-between; font-size:0.8rem;">
                                        <span style="color:#a8a8a8;">ML 流失風險</span>
                                        <span class="pixel-font" style="color:{r_col};">{prob_pct:.0f}%</span>
                                    </div>
                                    {rpg_bar_html(prob_pct, r_col)}
                                </div>
                            </div>
                            """
                        )
                        if st.button(f"🎯 救 {item['customer_id']}", key=f"pick_{cur_num}_{item['customer_id']}", width="stretch"):
                            with st.spinner(f"智慧助手正在呼叫 4 步驟工具分析 {item['customer_id']}..."):
                                st.session_state["selected_cid"] = item["customer_id"]
                                st.session_state["selected_agent_adv"] = agent.run(item["customer_id"])
                            st.rerun()

            # ── 視圖 3：已選客 → 左右等高雙卡（客戶檔案＋AI 助手建議）＋ 一鍵出招 ──
            elif sub_step == 3:
                sel_item = next(x for x in ml_scan["shortlist"] if x["customer_id"] == selected_cid)
                prob_pct = sel_item["churn_prob"] * 100
                r_col = "#ff3b3b" if prob_pct >= 65 else ("#ff6600" if prob_pct >= 40 else "#3dff3d")

                if agent_adv.get("fallback_triggered"):
                    st.info(f"ℹ️ {agent_adv['fallback_reason']}")

                col_l, col_r = st.columns(2, gap="medium")
                with col_l:
                    render_html(
                        f"""
                        <div class="pixel-frame pf-yellow equal-card">
                            <div>
                                <div class="pixel-font" style="color:#ffff00; font-size:0.76rem; margin-bottom:6px;">
                                    🎯 你鎖定的優先處理客戶
                                </div>
                                <div style="font-size:1.18rem; font-weight:700;">{sel_item['customer_id']}（{sel_item['vip_tier_plain']}）</div>
                                <div style="font-size:0.84rem; color:#00ccff; margin-top:2px;">
                                    累積消費 NT$ {sel_item['total_ltv']:,.0f}
                                </div>
                                <div class="mini-stats-2">
                                    <div class="mini-stat">🛒 客單 <b>NT$ {sel_item['avg_order_value']:,.0f}</b></div>
                                    <div class="mini-stat">⏰ 未買 <b>{sel_item['days_since_last_order']} 天</b></div>
                                    <div class="mini-stat">💬 客訴 <b>{sel_item['support_tickets_90d']} 次</b></div>
                                    <div class="mini-stat">⚠️ 棄購 <b>{sel_item['cart_abandon_rate']*100:.0f}%</b></div>
                                </div>
                            </div>
                            <div style="margin-top:8px;">
                                <div style="display:flex; justify-content:space-between; font-size:0.84rem;">
                                    <span style="color:#a8a8a8;">ML 預測流失機率</span>
                                    <span class="pixel-font" style="color:{r_col};">{prob_pct:.0f}%</span>
                                </div>
                                {rpg_bar_html(prob_pct, r_col)}
                            </div>
                        </div>
                        """
                    )

                with col_r:
                    sig_txt = html.escape("、".join(agent_adv["key_risk_signals"]))
                    apology_txt = "⚠️ <b style='color:#ff3b3b;'>須專人致歉</b>" if agent_adv["need_apology_call"] else "✅ 無須致歉"
                    safe_summary = html.escape(str(agent_adv.get("summary", "")))
                    safe_custom_msg = html.escape(str(agent_adv.get("custom_message", "")))

                    if agent_adv["mode"] == "GEMINI_API":
                        source_badge = '<span style="background:#00334d; color:#00ccff; border:1px solid #00ccff; padding:2px 6px; font-size:0.75rem;">☁️ Gemini 真實生成</span>'
                        ai_block_title = "✨ Gemini AI 建議與話術"
                        ai_summary_line = f"💡 <b>AI 總結：</b>{safe_summary}<br>"
                    elif agent_adv.get("fallback_triggered"):
                        source_badge = '<span style="background:#3d2200; color:#ff9900; border:1px solid #ff9900; padding:2px 6px; font-size:0.75rem;">🛡️ 降級為系統離線範本</span>'
                        ai_block_title = "📝 系統預設範本（非 LLM 生成）"
                        ai_summary_line = ""
                    else:
                        source_badge = '<span style="background:#1f1f1f; color:#a8a8a8; border:1px solid #666; padding:2px 6px; font-size:0.75rem;">📋 系統離線範本（固定規則）</span>'
                        ai_block_title = "📝 系統預設範本（填右上角 Key 可啟用 Gemini）"
                        ai_summary_line = ""

                    render_html(
                        f"""
                        <div class="pixel-frame pf-cyan equal-card">
                            <div>
                                <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px; flex-wrap:wrap;">
                                    <span class="pixel-font" style="color:#00ccff; font-size:0.74rem;">🤖 系統規則 × AI 建議</span>
                                    {source_badge}
                                </div>
                                <div style="background:#0b121c; border-left:3px solid #ffff00; padding:6px 8px; margin-bottom:7px; font-size:0.88rem;">
                                    <div style="color:#ffff00; font-size:0.78rem; margin-bottom:2px;">📋 系統規則計算（ML + 公司政策）</div>
                                    警訊：<b>{sig_txt}</b> ｜ {apology_txt}<br>
                                    核准上限：<b style="color:#ffff00;">{html.escape(str(agent_adv['action_label_zh']))}</b>
                                </div>
                                <div style="background:#071612; border-left:3px solid #3dff3d; padding:6px 8px; font-size:0.88rem;">
                                    <div style="color:#3dff3d; font-size:0.78rem; margin-bottom:2px;">{ai_block_title}</div>
                                    {ai_summary_line}話術：「{safe_custom_msg}」
                                </div>
                            </div>
                            <div style="color:#3dff3d; font-size:0.78rem; border-top:1px solid #333; padding-top:5px; margin-top:6px;">
                                ✅ 已通過：白名單 / 代碼驗證 / 預算上限 / 日誌對齊
                            </div>
                        </div>
                        """
                    )

                # 附白話解釋的 4 步驟工具紀錄 + 重選按鈕
                b_l, b_r = st.columns([4.5, 1.2], vertical_alignment="center")
                with b_l:
                    with st.expander("🔧 查看 AI 剛才執行的 4 步驟工具（含白話解釋）", expanded=False):
                        for t in agent_adv["trace"]:
                            info = TOOL_PLAIN_EXPLANATIONS.get(
                                t["action"], {"icon": "⚙️", "title": t["action"], "desc": ""}
                            )
                            st.markdown(
                                f"**Step {t['step']}｜{info['icon']} {info['title']}**（`{t['action']}`）：{info['desc']}"
                            )
                with b_r:
                    if st.button("← 重選其他客人", width="stretch"):
                        st.session_state["selected_cid"] = None
                        st.session_state["selected_agent_adv"] = None
                        st.rerun()

                est_margin = round(sel_item["avg_order_value"] * 0.25)
                render_html(
                    f"""
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin:4px 4px 6px 4px; gap:6px;">
                        <span class="pixel-font" style="color:#ffff00; font-size:0.78rem;">
                            ⚔️ 拍板對 {selected_cid} 採取哪種方案（一鍵執行）
                        </span>
                        <span style="font-size:0.84rem; color:#00ccff; border:1px solid #00ccff; padding:2px 8px; background:#050a12;">
                            💡 留住他預估毛利約 <b>NT$ {est_margin:,}</b>（花超過這金額就算留住也賠本！）
                        </span>
                    </div>
                    """
                )
                act_cols = st.columns(5, gap="small")
                for idx, act in enumerate(PLAYER_ACTIONS):
                    with act_cols[idx]:
                        if st.button(
                            f"{act['icon']} {act['short_label']} ${act['cost']}",
                            key=f"act_{cur_num}_{act['key']}",
                            width="stretch",
                        ):
                            prev_lvl = get_level_info(st.session_state["player_xp"])["level"]
                            sim = simulate_week_decision(
                                scenario=scenario,
                                selected_cid=selected_cid,
                                action_key=act["key"],
                                current_xp=st.session_state["player_xp"],
                                ml_scan=ml_scan,
                                ai_advice=agent_adv,
                            )
                            new_hp = max(0, min(MAX_HP, st.session_state["hp"] + sim["hp_delta"]))
                            st.session_state["hp"] = new_hp
                            st.session_state["player_xp"] += sim["xp_earned"]
                            st.session_state["total_net_profit"] += sim["net_profit"]
                            st.session_state["last_sim_result"] = sim

                            if scenario["is_hidden"]:
                                if new_hp > 0 and st.session_state["total_net_profit"] > FIRED_LOSS_LIMIT and sim["retained"]:
                                    st.session_state["boss_cleared"] = True
                            else:
                                st.session_state["cleared_main_stages"].add(cur_num)

                            st.session_state["decisions_history"].insert(
                                0,
                                {
                                    "週次": scenario["code_label"],
                                    "鎖定客戶": sim["selected_cid"],
                                    "採取方案": sim["action_label"],
                                    "結果": sim["outcome_title"],
                                    "HP": f"{sim['hp_delta']:+d}",
                                    "淨利": f"NT$ {sim['net_profit']:+,}",
                                },
                            )
                            new_lvl = get_level_info(st.session_state["player_xp"])
                            if new_lvl["level"] > prev_lvl:
                                st.toast(f"⭐ 升級！LV.{new_lvl['level']} {new_lvl['title']}（留存 +{new_lvl['bonus']*100:.0f}%）")
                            st.rerun()

            # ── 視圖 4：本週結算單屏視圖（不殘留舊按鈕，無需捲動！） ──
            elif sub_step == 4:
                if last_sim["outcome_type"] == "SUCCESS_PROFIT":
                    res_cls, res_color, icon = "pf-green", "#3dff3d", "🎉"
                elif last_sim["outcome_type"] == "STAY_LOSS":
                    res_cls, res_color, icon = "pf-orange", "#ff6600", "⚖️"
                else:
                    res_cls, res_color, icon = "pf-red", "#ff3b3b", "💥"

                prob_line = ""
                if last_sim["prob_breakdown"]:
                    pb = last_sim["prob_breakdown"]
                    prob_line = f"<br><span style='color:#a8a8a8; font-size:0.84rem;'>(留存率 {pb['final_stay_prob']}% ＝ 基礎 {pb['base_stay_prob']}% + 方案 {pb['action_boost']:+.0f}% + 等級 {pb['level_bonus']:+.0f}% + 運氣 {pb['market_noise']:+.0f}%)</span>"

                render_html(
                    f"""
                    <div class="pixel-frame {res_cls}">
                        <div class="pixel-font" style="color:{res_color}; font-size:0.92rem; margin-bottom:6px;">
                            {icon} {last_sim['outcome_title']}（HP {last_sim['hp_delta']:+d} ｜ 淨利 NT$ {last_sim['net_profit']:+,} ｜ +{last_sim['xp_earned']} XP）
                        </div>
                        <div class="pf-body">
                            * {last_sim['outcome_summary']}<br>
                            * <b style="color:#00ccff;">機會成本復盤：</b>{last_sim['opp_cost_note']}<br>
                            * <b style="color:#ffff00;">方案建議復盤：</b>{last_sim['blindspot_note']}{prob_line}
                        </div>
                    </div>
                    """
                )

                st.caption("📋 **本週 4 人全體結算**（註：沒處理的客人流失屬於「機會成本」，**不會扣你的現金淨利**，但放跑最值錢的大戶會扣老闆信任值 HP！）：")
                st.dataframe(pd.DataFrame(last_sim["all_four_outcomes"]), width="stretch", hide_index=True)

                if cur_num < 5:
                    if st.button(f"👉 進入第 {cur_num + 1} 週考核（WEEK {cur_num + 1}）", type="primary", width="stretch"):
                        st.session_state["current_stage_num"] = cur_num + 1
                        st.session_state["selected_cid"] = None
                        st.session_state["selected_agent_adv"] = None
                        st.session_state["last_sim_result"] = None
                        st.rerun()
                elif cur_num == 5:
                    if st.button("📊 5 週完成！查看考核總結與升職資格", type="primary", width="stretch"):
                        st.session_state["view_mode"] = "WEEK5_SUMMARY"
                        st.session_state["last_sim_result"] = None
                        st.rerun()
                else:
                    # 隱藏關若沒通關但還沒被開除，可立即再戰一次隱藏關
                    if st.button("🔄 危機尚未解除！再次應戰隱藏 BOSS 關", type="primary", width="stretch"):
                        st.session_state["selected_cid"] = None
                        st.session_state["selected_agent_adv"] = None
                        st.session_state["last_sim_result"] = None
                        st.rerun()


# ==============================================================================
# TAB 2：玩家致勝攻略（兼顧賺錢與老闆信任值 HP）
# ==============================================================================

with tab2:
    render_html(
        """
        <div class="pixel-frame pf-green" style="padding:14px 18px;">
            <div class="pixel-font" style="color:#3dff3d; font-size:0.9rem; margin-bottom:6px;">
                📖 玩家致勝攻略：如何同時「守住老闆信任 (HP) ＋ 幫公司賺大錢」？
            </div>
            <div class="pf-body">
                * <b>只顧省錢或亂花錢都會出局！</b>想撐過 5 週並解鎖升職關卡，請掌握這 <b>4 條實戰法則</b>：<br>
                &nbsp;&nbsp;1. <b style="color:#00ccff;">挑對最值錢的高危客（守住 HP 關鍵）</b>：優先救「風險高 × 客單高」的大戶；若放跑最值錢的高危客，會重扣老闆信任值 <b>HP -20</b>！<br>
                &nbsp;&nbsp;2. <b style="color:#3dff3d;">安全客（風險 &lt; 40%）絕對不發券</b>：他們本來就會買，選「不打擾 $0」才能把利潤留給公司。<br>
                &nbsp;&nbsp;3. <b style="color:#ffff00;">花費別超過「客單 × 25%」</b>：過度補貼就算留住人也會賠錢，還會讓老闆不滿（<b>HP -25</b>）！<br>
                &nbsp;&nbsp;4. <b style="color:#ff6600;">客訴 ≥ 2 次的大戶要專人致歉</b>：只發小券消不了氣，客訴沒處理好客人跑掉會大扣信任值（<b>HP -35</b>）。<br>
                * 下方是系統實際用這套邏輯<b>全自動處理 15 位代表客人</b>的成績單，可當作你出招的參考標準！
            </div>
        </div>
        """
    )

    if st.session_state["batch_report_df"] is None:
        init_mock = RetentionAgent(api_key="")
        report_df, kpis = run_batch_inspection(init_mock)
        st.session_state["batch_report_df"] = report_df
        st.session_state["batch_kpis"] = kpis

    report_df = st.session_state["batch_report_df"]
    kpis = st.session_state["batch_kpis"]

    if kpis.get("fallback_notice"):
        st.info(f"ℹ️ {kpis['fallback_notice']}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("成功省下沒必要的券", f"{kpis['blocked_wasted_coupons']} / {kpis['total_customers']} 人", help="低風險安全客直接不發券，100% 省下預算")
    k2.metric("這次總共花多少預算", f"NT$ {kpis['total_budget']:,.0f}", help="只把錢花在真正快跑掉的客人身上")
    k3.metric("預計多賺回的營收", f"NT$ {kpis['expected_saved_rev']:,.0f}", help="假設成功救回 35% 客人 × 未來 3 筆消費估算")
    k4.metric("投資報酬率（賺幾倍）", f"{kpis['roi_pct']:,.0f}%", help="每花 1 塊錢挽留預算，預計能幫公司多賺回多少報酬")

    c1, c2 = st.columns(2, gap="medium")
    dark_layout = dict(
        paper_bgcolor="#000000",
        plot_bgcolor="#0a0a0f",
        font=dict(color="#f2f2f2", family="DotGothic16, monospace"),
        margin=dict(l=10, r=20, t=42, b=20),
        height=320,
    )

    with c1:
        action_dist = report_df["action_label_zh"].value_counts().reset_index()
        action_dist.columns = ["挽留方案", "人數"]
        fig_actions = px.bar(
            action_dist,
            x="人數",
            y="挽留方案",
            orientation="h",
            title="攻略示範①：AI 對這 15 人分別出了什麼招？",
            color_discrete_sequence=["#3dff3d"],
            text="人數",
        )
        fig_actions.update_layout(yaxis={"categoryorder": "total ascending"}, **dark_layout)
        st.plotly_chart(fig_actions, width="stretch")

    with c2:
        tier_order = ["白金 VIP", "黃金會員", "白銀會員", "一般會員"]
        active_only = report_df[report_df["action_type"] != "No_Action"].copy()
        active_only["預計賺回營收"] = active_only["avg_order_value"] * 3 * 0.35
        tier_summary = (
            active_only.groupby("vip_tier_plain")[["coupon_amount", "預計賺回營收"]]
            .sum()
            .reindex(tier_order)
            .fillna(0)
            .reset_index()
        )
        tier_summary.columns = ["會員等級", "花掉的預算", "預計賺回營收"]
        tier_melted = tier_summary.melt(id_vars="會員等級", var_name="項目", value_name="金額")
        fig_tier = px.bar(
            tier_melted,
            x="會員等級",
            y="金額",
            color="項目",
            barmode="group",
            title="攻略示範②：把錢花在 VIP 身上有多划算？",
            color_discrete_map={"花掉的預算": "#ff6600", "預計賺回營收": "#3dff3d"},
        )
        fig_tier.update_layout(**dark_layout)
        st.plotly_chart(fig_tier, width="stretch")

    with st.expander("📋 偷看 AI 示範作業：這 15 位客人怎麼配對方案才賺錢？", expanded=True):
        display_df = pd.DataFrame(
            {
                "客戶編號": report_df["customer_id"],
                "會員等級": report_df["vip_tier_plain"],
                "流失風險": (report_df["churn_prob"] * 100).map(lambda x: f"{x:.0f}%"),
                "狀態": report_df["risk_level_plain"],
                "AI 出的招": report_df["action_label_zh"],
                "花費": report_df["coupon_amount"].map(lambda x: f"NT$ {x:,}"),
                "須專人致歉": report_df["need_apology_call"].map(lambda x: "⚠️ 是" if x else "否"),
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)


# ==============================================================================
# TAB 3：技術架構與防呆護欄（純粹技術說明，白話易懂）
# ==============================================================================

with tab3:
    render_html(
        """
        <div class="pixel-frame pf-cyan" style="padding:14px 18px;">
            <div class="pixel-font" style="color:#00ccff; font-size:0.9rem; margin-bottom:6px;">
                🛠️ 系統技術架構與安全防呆說明
            </div>
            <div class="pf-body">
                這頁用白話拆解本系統的運作原理：<b>機器學習怎麼算出風險？AI 代理怎麼查資料做決定？又有哪些安全鎖防止 AI 亂花公司預算？</b>
            </div>
        </div>
        """
    )

    st.markdown("### 1. 系統怎麼運作？（機器學習雷達 ＋ AI 代理大腦）")
    st.markdown(
        """
        - **先算好再上線（離線訓練 `train_model.py`）**：先用 30,000 筆電商客戶資料把 Random Forest 模型訓練好並存檔，網頁打開直接載入，不用每次重跑。
        - **AI 按部就班查證（ReAct 迴圈 `agent_core.py`）**：AI 不會憑空亂猜！它會依序呼叫 4 個工具「**預測風險 → 查會員資料 → 查預算規定 → 寫入執行紀錄**」，最多跑 7 輪就會自動停止。
        - **零成本＋自動備援**：沒填 Gemini API Key 也能跑離線模式；就算填了 Key 遇到額度用完（429）或斷線，系統會自動退回離線模式，網頁不會當機。
        """
    )
    st.code(
        """
[1. 離線預訓練] 30,000 筆資料 ─► Random Forest 模型存檔 (models/rf_churn_model.joblib)
                                       │ (網頁啟動直接載入)
                                       ▼
[2. AI 代理迴圈] 思考 (Thought) ─► 呼叫工具 (Action) ─► 看結果 (Observation)
   ├─ ① predict_customer_churn  ：用 ML 模型算出「有多容易流失」
   ├─ ② get_customer_profile    ：去資料庫查會員等級、客單價與客訴次數
   ├─ ③ check_retention_policy  ：依公司規則算出「最多能送多少錢」
   └─ ④ execute_retention_action：通過 4 道安全防呆檢查後，正式寫入紀錄
        """,
        language="text",
    )

    st.markdown("### 2. 流失預測模型準不準？（Random Forest 成績單）")
    st.caption("白話來說：**區分力 (ROC-AUC) 越高**代表越能把「真會跑的」排在「不會跑的」前面；**召回率 (Recall)** 代表實際會流失的人裡面成功抓出幾成。")
    metrics = metadata["metrics"]
    tm1, tm2, tm3, tm4, tm5 = st.columns(5)
    tm1.metric("整體猜對率 (Accuracy)", f"{metrics['accuracy']*100:.1f}%")
    tm2.metric("排序區分力 (ROC-AUC)", f"{metrics['roc_auc']:.2f}")
    tm3.metric("抓對比例 (Precision)", f"{metrics['precision_churn']*100:.1f}%")
    tm4.metric("流失抓出率 (Recall)", f"{metrics['recall_churn']*100:.1f}%")
    tm5.metric("綜合指標 (F1)", f"{metrics['f1_churn']:.2f}")

    tc1, tc2 = st.columns(2, gap="medium")
    with tc1:
        imp_df = pd.DataFrame(
            [{"特徵": f"{metadata['feature_labels_zh'][k]} ({k})", "重要性": v} for k, v in metadata["feature_importances"].items()]
        ).sort_values("重要性", ascending=True)
        fig_imp = px.bar(imp_df, x="重要性", y="特徵", orientation="h", title="哪些行為最影響客戶流失？（特徵重要性）", color_discrete_sequence=["#00ccff"])
        fig_imp.update_layout(**dark_layout)
        st.plotly_chart(fig_imp, width="stretch")

    with tc2:
        fig_cm = px.imshow(
            metadata["confusion_matrix"],
            text_auto=True,
            x=["模型猜留存", "模型猜流失"],
            y=["實際留存", "實際流失"],
            color_continuous_scale="Tealgrn",
            title="測試集實測結果（共 6,000 位客戶）",
        )
        fig_cm.update_layout(**dark_layout)
        st.plotly_chart(fig_cm, width="stretch")

    st.markdown("### 3. 4 道企業級安全防呆護欄（防止 AI 亂搞，點按鈕可實測）")
    st.caption("大型語言模型（LLM）有時會出現幻覺或填錯參數，因此我們在程式底層設了 4 道硬性檢查，點下方按鈕就能直接看到系統如何攔截錯誤：")
    sample_cid = metadata["sample_batch_ids"][0]
    g1, g2, g3, g4 = st.columns(4, gap="small")

    def _guardrail_cap(title: str, desc: str) -> None:
        render_html(
            f"""
            <div style="min-height:56px; display:flex; flex-direction:column; justify-content:flex-start; margin-bottom:6px;">
                <div style="font-size:0.86rem; font-weight:700; color:#00ccff;">{title}</div>
                <div style="font-size:0.8rem; color:#a8a8a8; line-height:1.35;">{desc}</div>
            </div>
            """
        )

    with g1:
        _guardrail_cap("① 禁止未知工具", "擋下 AI 幻覺亂叫函式")
        if st.button("測試護欄 1（非法工具）", width="stretch"):
            st.session_state["guardrail_test_output"] = {
                "測試情境": "模擬 AI 產生幻覺，試圖呼叫不存在的刪庫工具 delete_customer_db",
                "系統攔截結果": safe_dispatch_tool("delete_customer_db", {"customer_id": "CUST_00001"}),
            }

    with g2:
        _guardrail_cap("② 動作代碼白名單", "防止 AI 亂寫中文代碼")
        if st.button("測試護欄 2（字串偏移）", width="stretch"):
            st.session_state["guardrail_test_output"] = {
                "測試情境": "模擬 AI 沒照規定填代碼，擅自改寫成中文「發放折價券」",
                "系統攔截結果": execute_retention_action(sample_cid, "發放折價券", 100, "測試"),
            }

    with g3:
        _guardrail_cap("③ 預算上限硬鎖", "防止 AI 亂發萬元折價券")
        if st.button("測試護欄 3（超額發券）", width="stretch"):
            st.session_state["guardrail_test_output"] = {
                "測試情境": "模擬 AI 試圖發放 NT$ 9,999 超額折價券給客戶",
                "系統攔截結果": execute_retention_action(sample_cid, "Basic_Coupon_High", 9999, "超額測試"),
            }

    with g4:
        _guardrail_cap("④ 客戶編號對帳", "不誤拿上一位客人紀錄")
        if st.button("測試護欄 4（日誌對齊）", width="stretch"):
            clear_action_logs()
            _ = agent.run(sample_cid)
            st.session_state["guardrail_test_output"] = {
                "測試情境": "已處理客戶 A，查詢完全沒執行的客戶 B 時，系統必須回傳 None（絕不誤讀上一筆）",
                f"查詢已執行 ({sample_cid})": get_latest_action_log(sample_cid),
                "查詢未執行 (CUST_99999_NO_ACTION)": get_latest_action_log("CUST_99999_NO_ACTION"),
            }

    if st.session_state["guardrail_test_output"] is not None:
        st.json(st.session_state["guardrail_test_output"])

    st.markdown("### 4. 單筆 AI 思考過程（ReAct 4 步驟軌跡）")
    trace_candidates = metadata["sample_batch_ids"][:8]
    chosen_trace_cid = st.selectbox("任選一位客戶編號，實際跑一次看 AI 的每一步動作：", options=trace_candidates)
    if st.button("▶️ 執行單筆分析並查看 4 步驟紀錄"):
        st.session_state["tech_trace_result"] = agent.run(chosen_trace_cid)

    if st.session_state["tech_trace_result"] is not None:
        tr = st.session_state["tech_trace_result"]
        st.caption(f"運行模式：`{tr['mode']}` ｜ 日誌精準對齊：`{tr['log_aligned']}` ｜ 核准方案代碼：`{tr['action_type']}`")
        for step_item in tr["trace"]:
            info = TOOL_PLAIN_EXPLANATIONS.get(step_item["action"], {"icon": "⚙️", "title": step_item["action"], "desc": ""})
            with st.expander(f"Step {step_item['step']} — {info['icon']} {info['title']}（`{step_item['action']}`）", expanded=True):
                st.write(f"**白話說明**：{info['desc']}")
                st.json({"args": step_item["args"], "observation": step_item["observation"]})

    st.markdown("### 5. 30,000 筆模擬電商大數據怎麼來的？")
    st.markdown(
        f"""
        - **為什麼用模擬資料？**：真實企業客戶資料有隱私法規限制，因此由 `train_model.py`（隨機種子 `{metadata['random_state']}`）合成 **{metadata['n_samples']:,} 筆**貼近真實電商邏輯的資料（`ecommerce_churn_30k.csv`）。
        - **真實商業規律**：資料刻意設計成「越久沒買、客訴 ≥ 3 次、棄購率高、少開 App」的人流失機率越高，整體流失率約 **{metadata['churn_rate']*100:.1f}%**（80% 訓練、20% 測試），並開啟不平衡權重調整讓模型更重視少數流失客。
        - **系統允許的 8 種標準動作代碼**：`{", ".join(VALID_ACTION_TYPES)}`
        """
    )
