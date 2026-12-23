# QA 驗證與測試報告（QA Test & Verification Report）

> **測試執行日期**：2026-12-23  
> **測試框架**：`pytest 9.2.0` + `streamlit.testing.v1.AppTest`  
> **測試套件**：`tests/test_retention_system.py`  
> **總體結果**：**7 / 7 PASSED（100% 通過，耗時 16.52 秒）**

---

## 1. 可執行驗收測試結果總覽

| 測試案例 | 對應 PRD 驗收標準 | 驗證項目 | 結果 |
| :--- | :---: | :--- | :---: |
| `test_model_and_dataset_contract` | **AC-01** | 30,000 筆資料載入、Random Forest `ROC-AUC = 0.8636 >= 0.85`、`Recall = 0.7653 >= 0.70` | ✅ PASSED |
| `test_policy_budget_aligned_with_player_actions` | **AC-02** | 4 種會員等級 × 3 種風險區間 × 客訴狀態，政策預算皆嚴格對齊 `{0, 60, 120, 250, 500}` | ✅ PASSED |
| `test_four_enterprise_guardrails` | **AC-03** | 護欄 1 白名單與容錯、護欄 2 代碼偏移攔截、護欄 3 負數與超額攔截、護欄 4 精準對帳＋500 筆上限 | ✅ PASSED |
| `test_gemini_graceful_fallback_no_key_leak` | **AC-04** | 假/無效 API Key 自動降級回 `MOCK` 模式，且錯誤提示不外洩金鑰字串 | ✅ PASSED |
| `test_dynamic_campaign_ml_controls_and_opportunity_cost` | **AC-05** | 10 事件隨機抽 5 週、ML `strict` vs `wide` 門檻差異、4 人機會成本結算與 5 種職場結局判定 | ✅ PASSED |
| `test_batch_roi_inspection` | **Tab 2** | 15 位代表客戶自動巡檢、成功攔截無效發券且預估 ROI 為正 | ✅ PASSED |
| `test_e2e_streamlit_ui_and_xss_protection` | **AC-06** | `AppTest` 全流程點擊、`<script>` XSS 注入逃脫驗證、Tab 3 4 道護欄按鈕、0 縮排 HTML 錯誤 | ✅ PASSED |

---

## 2. 一鍵重現測試指令

```bash
python3 -m pytest -v
```

*(預期輸出：`7 passed`)*
