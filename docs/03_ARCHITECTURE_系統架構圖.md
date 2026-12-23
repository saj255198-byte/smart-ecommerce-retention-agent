# 系統架構圖（Architecture Diagrams）

本文件以 Mermaid 繪製系統核心架構，支援於 GitHub Repository 頁面直接渲染檢視。

---

## 1. 整體系統分層架構圖（ML × Agentic AI × 雙軌 UI）

```mermaid
flowchart TB
    subgraph Offline["離線訓練管線 (train_model.py)"]
        D[(ecommerce_churn_30k.csv<br/>30,000 筆合成電商資料)] --> FE[特徵工程 10 欄位 + 分層抽樣]
        FE --> RF[RandomForestClassifier<br/>class_weight='balanced']
        RF --> M[(models/rf_churn_model.joblib<br/>& model_metadata.json)]
    end

    subgraph Core["核心引擎與防呆層 (agent_core.py)"]
        M -->|啟動快取載入 / 失敗自動重建| DB[CRM 資料庫與模型單例]
        Agent[RetentionAgent<br/>ReAct 迴圈 max_steps=7] -->|優先呼叫| Gemini[Gemini API<br/>google-genai]
        Gemini -.->|429 / 異常自動優雅降級| Mock[離線智慧模擬引擎]
        Agent --> G1[護欄 1: safe_dispatch_tool 白名單與容錯]
        G1 --> T1[predict_customer_churn]
        G1 --> T2[get_customer_profile]
        G1 --> T3[check_retention_policy]
        G1 --> T4[execute_retention_action]
        T4 --> G2[護欄 2: 合法代碼驗證]
        T4 --> G3[護欄 3: 預算上限硬鎖]
        T4 --> G4[護欄 4: customer_id 精準對帳]
    end

    subgraph UI["Streamlit 雙軌互動介面 (app.py)"]
        UI1[Tab 1: AI 工程師 5 週考核<br/>ML 調校 → 4選1 → 機會成本] --> Core
        UI2[Tab 2: 玩家致勝攻略<br/>15 位代表客自動巡檢 ROI] --> Core
        UI3[Tab 3: 技術架構與防呆沙盒<br/>指標圖表 + 4 護欄即時實測] --> Core
    end
```

---

## 2. ReAct Agent 工具呼叫與 4 道防呆護欄時序圖

```mermaid
sequenceDiagram
    actor User as 玩家 / 系統
    participant Agent as RetentionAgent (Python 迴圈)
    participant LLM as Gemini API (或 Mock 引擎)
    participant Guard as safe_dispatch_tool (護欄 1)
    participant Tools as ML / CRM / 政策工具
    participant Exec as execute_retention_action (護欄 2,3)
    participant Log as RETENTION_ACTION_LOG (護欄 4)

    User->>Agent: agent.run(customer_id)
    Agent->>LLM: 送出系統 SOP 與歷史記憶 (contents)
    LLM-->>Agent: function_call: predict_customer_churn & get_customer_profile
    Agent->>Guard: 檢查白名單與參數型別
    Guard->>Tools: 執行 Random Forest 預測與 CRM 查詢
    Tools-->>Agent: 回傳 churn_prob, vip_tier, support_tickets_90d
    Agent->>LLM: 寫回 Observation
    LLM-->>Agent: function_call: check_retention_policy
    Agent->>Guard: 執行確定性預算政策查詢
    Guard-->>Agent: 回傳推薦方案與 max_coupon_budget
    Agent->>LLM: 寫回 Observation
    LLM-->>Agent: function_call: execute_retention_action(...)
    Agent->>Exec: 驗證 action_type ∈ VALID_ACTION_TYPES (護欄 2)
    Exec->>Exec: 獨立重查政策並驗證 0 <= amount <= max_budget (護欄 3)
    alt 驗證失敗 (幻覺代碼或超額預算)
        Exec-->>Agent: 回傳 REJECTED + 錯誤原因供 LLM 自我修正
    else 驗證通過
        Exec->>Log: 寫入紀錄 (上限保留 500 筆)
        Exec-->>Agent: 回傳 SUCCESS
    end
    Agent->>Log: 依 customer_id 精準對齊最新紀錄 (護欄 4)
    Agent-->>User: 回傳結構化診斷報告與 4 步驟軌跡
```

---

## 3. Tab 1 單屏狀態機與 5 週考核結局流

```mermaid
stateDiagram-v2
    [*] --> INTRO: 新人報到簡報
    INTRO --> STEP1_SCAN: 接受任務 (從 10 種事件抽 5 週)
    STEP1_SCAN --> STEP2_PICK: 設定 ML 門檻與排序，掃描 500~2000 筆資料
    STEP2_PICK --> STEP1_SCAN: 重調 ML 參數
    STEP2_PICK --> STEP3_ACT: 4 選 1 鎖定客戶並呼叫 AI 診斷
    STEP3_ACT --> STEP2_PICK: 重選其他客戶
    STEP3_ACT --> STEP4_RESULT: 拍板出招 (全體 4 人機會成本結算)
    STEP4_RESULT --> FIRED: HP <= 0 或 淨利 <= -800
    STEP4_RESULT --> STEP1_SCAN: 進入下一週 (Week < 5)
    STEP4_RESULT --> WEEK5_SUMMARY: 完成第 5 週考核
    WEEK5_SUMMARY --> STAYED: 淨利 < 3500 (留任但未開隱藏關)
    WEEK5_SUMMARY --> HIDDEN_BOSS: 淨利 >= 3500 (解鎖隱藏危機)
    HIDDEN_BOSS --> PROMOTED: 成功留住頂級大戶 (升職加薪!)
    HIDDEN_BOSS --> FIRED: 信任值歸零或破產
```
