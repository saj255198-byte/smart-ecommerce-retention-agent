# 需求規格書（PRD / Software Requirements Specification）

> **專案名稱**：電商客戶流失預警與挽留 AI Agent（Smart E-Commerce Retention Agent）  
> **版本**：v2.0  
> **定位**：結合 Random Forest 機器學習預警與 ReAct Agentic AI 決策輔助的雙軌互動式電商留存系統

---

## 1. 專案目標與商業痛點

### 1.1 解決的核心痛點
1. **高維名單人工判讀困難**：電商資料庫累積數萬筆會員行為（未下單天數、棄購率、客訴次數等），人工無法即時篩出即將流失的高危客群。
2. **無差別發券導致毛利侵蝕**：傳統全站撒網式發券對「原本就會回購的安全客」造成預算浪費，對「低客單客戶」發大額折價券更會引發**留住人卻賠錢（過度補貼）**。
3. **純 ML 模型缺乏決策與合規護欄**：傳統分類模型僅輸出風險機率，無法串接公司預算規則、派單致歉邏輯與防呆檢查，若直接交由 LLM 執行又存在幻覺與超額發券風險。

### 1.2 目標使用者（雙軌角色設計）
| 角色 | 使用情境 | 對應分頁 |
| :--- | :--- | :--- |
| **一般使用者／營運人員** | 扮演 AI 工程師進行 5 週留存實戰考核，學習如何用 ML 篩名單、問 AI 助手並評估機會成本 | Tab 1（實戰考核）、Tab 2（致勝攻略） |
| **工程師／技術審查者** | 檢視離線訓練指標、特徵重要性、ReAct 工具呼叫軌跡與 4 道防呆護欄實測結果 | Tab 3（技術架構與防呆護欄） |

---

## 2. 功能需求規格（Functional Requirements）

| 編號 | 模組 | 需求描述 |
| :--- | :--- | :--- |
| **FR-01** | 離線 ML 訓練管線 | `train_model.py` 生成或讀取 30,000 筆合成電商資料，訓練 Random Forest 模型並存檔至 `models/`，網頁啟動時直接快取載入，不重複訓練。 |
| **FR-02** | 互動式 ML 掃描 | 玩家於每週任務可自訂「警報敏感度門檻（70% / 50% / 30%）」與「名單排序策略（預期損失 / 風險優先 / 客單優先）」，即時對 500～2,000 筆真實抽樣資料推論並產出 4 位候選名單。 |
| **FR-03** | ReAct Agent 工具鏈 | 鎖定客戶後，Agent 依序呼叫 `predict_customer_churn` → `get_customer_profile` → `check_retention_policy` → `execute_retention_action`，並將政策上限對齊 5 階方案（`$0 / $60 / $120 / $250 / $500`）。 |
| **FR-04** | 4 選 1 機會成本與 5 週考核 | 每次開局從 10 種事件卡池隨機抽 5 週不重複挑戰；玩家 4 選 1 處理後，其餘 3 位同步依真實流失率結算機會成本（放跑最值錢高危大戶重扣 HP -20，不扣現金淨利）。HP ≤ 0 或淨利 ≤ `-800` 觸發開除；撐過 5 週且淨利 ≥ `3,500` 解鎖隱藏 BOSS 升職關。 |
| **FR-05** | 雙模式與優雅降級 | 預設零成本離線 Mock Mode 運作；支援右上角選填 Gemini API Key 啟用真實 Function Calling，遇無效金鑰、網路異常或 HTTP 429 額度耗盡時自動降級回 Mock Mode。 |
| **FR-06** | 4 道企業級防呆護欄 | 實作工具白名單與 `try/except` 容錯、`action_type` 合法代碼驗證、預算上限硬鎖、依 `customer_id` 精準對帳，並於 Tab 3 提供互動測試沙盒。 |

---

## 3. 非功能需求（Non-Functional Requirements）

| 編號 | 類別 | 規格要求 |
| :--- | :--- | :--- |
| **NFR-01** | 介面雙軌分離 | Tab 1 與 Tab 2 全面採用白話中文與圖示，不暴露英文程式代碼或統計術語；Tab 3 獨立呈現技術架構與白話解釋。 |
| **NFR-02** | 安全性與隱私 | 嚴禁硬編碼 API Key；所有 LLM 生成文字於渲染 HTML 前必須經 `html.escape()` 跳脫防 XSS；錯誤訊息不得回顯金鑰字串。 |
| **NFR-03** | 雲端部署穩定性 | 支援 Streamlit Community Cloud 無 Secrets 部署；`joblib` 跨版本載入失敗時自動重建模型；稽核日誌設 500 筆上限防記憶體膨脹。 |
| **NFR-04** | 可重現性與測試覆蓋 | 所有亂數抽樣與模型訓練具備固定隨機種子控制，且核心商業邏輯與 UI 流程皆具備可執行自動化測試。 |

---

## 4. 可執行規格與驗收標準（Executable Acceptance Criteria, BDD）

以下每條驗收標準皆已實作為 `tests/test_retention_system.py` 中的自動化測試案例：

### AC-01：預訓練模型與 30,000 筆資料載入契約
- **Given** `models/rf_churn_model.joblib` 與 `ecommerce_churn_30k.csv` 已就緒  
- **When** 系統呼叫 `get_model_and_db()`  
- **Then** 回傳的資料庫筆數必須等於 `30,000`，且模型測試集 `ROC-AUC >= 0.85`、`Recall >= 0.70`。  
- **對應測試**：`test_model_and_dataset_contract`

### AC-02：5 階方案金額與政策上限 100% 對齊
- **Given** 任意會員等級（`Bronze` / `Silver` / `Gold` / `Platinum`）與任意流失機率  
- **When** 呼叫 `check_retention_policy()`  
- **Then** 回傳的 `max_coupon_budget` 必須嚴格屬於玩家可點擊的 5 階金額集合 `{0, 60, 120, 250, 500}`。  
- **對應測試**：`test_policy_budget_aligned_with_player_actions`

### AC-03：4 道企業級防呆護欄攔截契約
- **Given** Agent 運行中收到異常或惡意工具呼叫  
- **When** 分別觸發：① 未授權工具名稱 ② 非 dictionaries / 錯誤參數 ③ 非法 `action_type` 字串偏移 ④ 負數或超額 `coupon_amount` ⑤ 查詢未執行客戶日誌  
- **Then** 系統必須全部安全攔截（回傳 `REJECTED` / `ERROR` 或 `None`），不得拋出未捕捉例外或寫入錯誤日誌。  
- **對應測試**：`test_four_enterprise_guardrails`

### AC-04：Gemini API 優雅降級與零金鑰外洩
- **Given** 使用者輸入無效 API Key 或遭遇配額/連線錯誤  
- **When** 呼叫 `RetentionAgent.run(customer_id)`  
- **Then** 系統必須自動降級至 `MOCK` 模式正常回傳結果（`fallback_triggered == True`），且回傳訊息中不得包含原始 API Key。  
- **對應測試**：`test_gemini_graceful_fallback_no_key_leak`

### AC-05：動態卡池、ML 參數調校與機會成本結算
- **Given** 開啟兩局不同種子的 5 週考核  
- **When** 調整不同 ML 門檻（`strict` vs `wide`）並完成 4 選 1 決策  
- **Then** 兩局抽出的 5 週事件不完全相同、`wide` 命中人數必大於 `strict`，且結算必回傳全部 4 位客戶各自命運與機會成本復盤。  
- **對應測試**：`test_dynamic_campaign_ml_controls_and_opportunity_cost`

### AC-06：端對端 UI 渲染與 XSS 注入防護
- **Given** 透過 `streamlit.testing.v1.AppTest` 啟動 `app.py` 並注入 `<script>` XSS 測試字串  
- **When** 依序執行報到、ML 掃描、選客、出招結算與 Tab 3 四道護欄測試按鈕  
- **Then** 全程 0 例外、HTML 必須經過跳脫且無縮排 HTML 渲染異常。  
- **對應測試**：`test_e2e_streamlit_ui_and_xss_protection`
