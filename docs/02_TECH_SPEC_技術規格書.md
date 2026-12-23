# 技術規格書（Technical Specification）

> **專案名稱**：Smart E-Commerce Retention Agent  
> **技術棧**：Python 3.14 / Scikit-Learn / Pandas / Joblib / Google GenAI SDK / Streamlit / Plotly / Pytest

---

## 1. 系統模組設計與職責邊界

| 檔案 | 職責 | 核心輸出 / 介面 |
| :--- | :--- | :--- |
| `train_model.py` | 離線資料合成、特徵工程、模型訓練與序列化 | `ecommerce_churn_30k.csv`、`models/rf_churn_model.joblib`、`models/model_metadata.json` |
| `agent_core.py` | 單例資源載入、4 工具函式、4 防呆護欄、ReAct 迴圈、動態考核與模擬引擎 | `RetentionAgent`、`safe_dispatch_tool`、`run_week_ml_scan`、`simulate_week_decision`、`run_batch_inspection` |
| `app.py` | 16-bit Pixel RPG 雙軌前端（單屏狀態機、XSS 跳脫、Plotly 暗黑視覺化） | 3 大分頁 UI 與互動沙盒 |
| `tests/test_retention_system.py` | 對應 PRD 驗收標準的自動化測試套件 | `pytest` 驗證報告 |

---

## 2. 資料規格與機器學習管線（`train_model.py`）

### 2.1 合成大數據 Schema（`ecommerce_churn_30k.csv`，N = 30,000）
- **隨機種子**：`RANDOM_STATE = 42`
- **目標分佈**：`churned = 1` 佔 **20.17%**（`6,051` 筆），`churned = 0` 佔 **79.83%**（`23,949` 筆）
- **特徵欄位（`FEATURE_COLS`，共 10 個數值特徵）**：
  1. `vip_tier_code`（`Bronze:0, Silver:1, Gold:2, Platinum:3`）
  2. `tenure_months`（1～60）
  3. `days_since_last_order`（0～180）
  4. `orders_last_90d`（0～25）
  5. `avg_order_value`（200～18,000）
  6. `total_ltv`（500～500,000）
  7. `support_tickets_90d`（0～8）
  8. `app_login_days_30d`（0～30）
  9. `cart_abandon_rate`（0.0～1.0）
  10. `coupon_used_ratio`（0.0～1.0）

### 2.2 Random Forest 模型規格與實測績效
- **切分方式**：80% 訓練集（24,000 筆）/ 20% 測試集（6,000 筆），`stratify=y` 分層抽樣。
- **超參數**：`n_estimators=150`、`max_depth=12`、`min_samples_leaf=10`、`class_weight="balanced"`。
- **實測評估指標**（載自 `models/model_metadata.json`）：
  - `Accuracy`：**0.7998**
  - `ROC-AUC`：**0.8636**
  - `Precision (Churn=1)`：**0.5024**
  - `Recall (Churn=1)`：**0.7653**
  - `F1-Score (Churn=1)`：**0.6066**
  - 混淆矩陣：`[[3873, 917], [284, 926]]`
- **前三大關鍵特徵**：`days_since_last_order` (0.4519) > `orders_last_90d` (0.1476) > `app_login_days_30d` (0.1091)。

---

## 3. Agent 工具契約與 4 道防呆護欄（`agent_core.py`）

### 3.1 工具函式契約（Tool Contracts）
| 工具名稱 | 屬性 | 輸入參數 | 回傳核心欄位 |
| :--- | :--- | :--- | :--- |
| `predict_customer_churn` | Read-Only | `customer_id: str` | `churn_prob`, `risk_level`, `risk_level_plain`, `key_risk_signals` |
| `get_customer_profile` | Read-Only | `customer_id: str` | `vip_tier`, `avg_order_value`, `total_ltv`, `support_tickets_90d`, ... |
| `check_retention_policy` | Deterministic Rule | `vip_tier: str, churn_prob: float, support_tickets_90d: int` | `recommended_action`, `max_coupon_budget` ∈ `{0, 60, 120, 250, 500}`, `need_apology_call` |
| `execute_retention_action` | Side-Effect (Log) | `customer_id: str, action_type: str, coupon_amount: int, custom_message: str` | `status` (`SUCCESS` / `REJECTED`), `log_index` / `guardrail` |

### 3.2 4 道企業級防呆護欄（Guardrails）
1. **護欄 1 — 工具白名單與容錯分派（`safe_dispatch_tool`）**：
   - 僅允許呼叫 `TOOL_REGISTRY` 內明確註冊的 4 個函式；驗證參數型別必須為 `dict`，並以 `try/except` 捕捉執行期錯誤回傳 `{"status": "ERROR", ...}` 供模型修正，不中斷迴圈。
2. **護欄 2 — `action_type` 合法代碼驗證（`VALID_ACTION_TYPES`）**：
   - 強制檢查 `action_type` 必須屬於 8 種預定義英文標準代碼，攔截 LLM 自由字串偏移（如擅自輸出中文「發放折價券」）。
3. **護欄 3 — 預算上限硬檢查（Budget Cap Guardrail）**：
   - `execute_retention_action` 內部獨立重查 `predict_customer_churn`、`get_customer_profile` 與 `check_retention_policy`，拒絕任何 `coupon_amount < 0` 或 `coupon_amount > max_coupon_budget` 的呼叫。
4. **護欄 4 — 依 `customer_id` 精準對帳（`get_latest_action_log`）**：
   - 由 `RETENTION_ACTION_LOG` 尾端反向搜尋匹配 `customer_id`，取代脆弱的 `LOG[-1]`，避免模型漏呼叫執行工具時誤讀上一位客戶紀錄。

---

## 4. ReAct 迴圈、優雅降級與雲端健壯性

- **安全斷路器**：`_run_gemini_react` 最多執行 **7 輪**（`for step in range(1, 8)`），停用 `AutomaticFunctionCallingConfig(disable=True)` 以保留完整推理軌跡。
- **優雅降級（Graceful Fallback）**：無 Key、未安裝 SDK、金鑰驗證失敗（401/403）、配額耗盡（429 `RESOURCE_EXHAUSTED`）或網路超時時，自動切換 `_run_mock_react`，且錯誤訊息僅回傳原因分類，絕不外洩 API Key。
- **雲端跨版本容錯**：`get_model_and_db()` 載入 `.joblib` 若因雲端 `scikit-learn` 版本差異失敗，自動呼叫 `train_and_save_model()` 原地重建；`RETENTION_ACTION_LOG` 設有 **500 筆** 環形上限防止記憶體膨脹。
- **XSS 防護**：`app.py` 所有動態文字（包含 LLM 生成的 `summary`、`custom_message` 與 `init_notice`）在嵌入 HTML 前皆經 `html.escape()` 跳脫；`render_html()` 自動清除縮排避免 Markdown 解析異常。

---

## 5. 經濟平衡參數（`agent_core.py`）

- **玩家起始狀態**：`INITIAL_HP = 100`、`MAX_HP = 100`、`FIRED_LOSS_LIMIT = -800`、`PROMOTION_PROFIT_TARGET = 3500`。
- **留存機率邊界**：`final_stay_prob = clamp(base_stay + action_boost + level_bonus + market_noise, 0.08, 0.88)`（永遠存在不確定性）。
- **HP 變動規則**：留住且賺錢 `+6`、留下但過度補貼賠錢 `-25`、挽留失敗 `-35`、放跑本週最值錢高危大戶且對方流失額外 `-20`。
