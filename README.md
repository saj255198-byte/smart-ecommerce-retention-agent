# 🤖 電商客戶流失預警與挽留 AI Agent（Smart E-Commerce Retention Agent）

> **ML × Agentic AI 智慧電商留存系統｜3 步驟 ML 預警 × ReAct Agent 決策輔助 × 機會成本動態模擬 × 4 項企業級防呆護欄**

---

## 📌 專案動機與核心價值

在電商營運中，「開發一位新客的成本」往往是「留住一位舊客的 5 倍以上」。然而實務上常面臨兩大痛點：
1. **傳統行銷撒網式發券**：對本來就會回購的低風險客戶發折價券，白白侵蝕毛利；對真正快流失的高價值客訴 VIP 卻反應太慢。
2. **純 ML 模型只做到「預測」，未串接「決策與合規執行」**：算出流失機率後，該給多少預算、要不要派主管致電致歉、如何防止 AI 亂開超額折價券，都需要完整的 **Agentic AI 工具層與企業級防呆護欄（Guardrails）**。

本專案將傳統的「客戶流失預測模型」升級為**模組化、可即時互動的 Streamlit 雙軌產品**：
- **商業體驗視角（Tab 1 & Tab 2）**：隱藏生硬的程式術語與英文代碼，透過 **16-bit 遊戲化商業模擬與玩家致勝攻略**，直覺呈現「AI 輔助決策」與「預算機會成本」的真實權衡。
- **系統技術視角（Tab 3）**：獨立提供技術架構與安全防呆說明，展示 **Random Forest 預訓練管線、ReAct 推理軌跡、4 項企業級防呆護欄即時測試沙盒**，以及 30,000 筆合成數據設計。

---

## 🎮 遊戲化設計理念（Tab 1：Pixel Soul 16-bit RPG 留存大作戰）

介面採用 16-bit 復古像素 RPG 風格（黑底雙層缺角像素框、分段式血量條、一鍵出招按鈕），將成長檔案置於**畫面上方作為 RPG 遊戲狀態欄（HUD）**，包含：
- ❤️ **老闆信任值（HP 血量）**：滿血 100。留住且賺錢 `+10`、過度補貼賠錢 `-20`、挽留失敗 `-35`。
- 💰 **公司淨利金庫**：即時統計賺賠金額。**只要 HP 歸零，或幫公司累積賠超過 NT$ 1,200，就會立刻觸發「💀 被公司開除（GAME OVER）」！**
- ⭐ **等級與經驗值（LV / XP）**：隨決策復盤升級，獲得團隊基礎留存率加成（`+0%` → `+12%`）。

### 5 關闖關制 ＋ 隱藏升職加薪 BOSS 關
1. **STAGE 1**：只挑免運買的小資族（王同學）— 小心低客單別送大券賠錢
2. **STAGE 2**：雙 11 後神隱的老常客（林小姐）— 拿捏溫和誘因喚醒沉默客
3. **STAGE 3**：默默買很多的潛力新客（張小姐）— 識破健康客群，別亂發券浪費預算
4. **STAGE 4**：留一星負評的怒火 VIP（陳先生）— 客訴危機須真人致歉＋高規格安撫
5. **STAGE 5（留任終極考）**：準備跳槽的企業團購大戶（周總監）— 撐過 5 關即可**🏢 成功留在公司**！
6. **👑 隱藏關卡（BOSS 關）**：只要**撐過 5 關且幫公司賺錢（累積淨利 > 0）**，即解鎖「雙 12 當機・黑卡超級大戶林董」退坑危機——成功通關立刻達成 **🏆 升職加薪大結局（晉升電商留存總監＋加薪 30%）**！

---

## 🏗️ 系統架構與文件導覽

```text
Smart E-Commerce Retention Agent (ML × Agentic AI)/
├── app.py                              # Streamlit 雙軌互動網頁應用
├── agent_core.py                       # 4 工具、4 防呆護欄、ReAct Agent、動態考核與機會成本引擎
├── train_model.py                      # 30,000 筆資料生成與 Random Forest 離線訓練腳本
├── ecommerce_churn_30k.csv             # 30,000 筆合成電商大數據
├── models/
│   ├── rf_churn_model.joblib           # 預訓練 Random Forest 模型
│   └── model_metadata.json             # 模型評估指標與特徵重要性
├── docs/                               # 📚 完整工程規格與架構文件
│   ├── 01_PRD_需求規格書.md            # 商業痛點、功能需求與 BDD 可執行驗收標準 (AC-01~06)
│   ├── 02_TECH_SPEC_技術規格書.md      # 模組職責、資料 Schema、工具契約與資安防呆設計
│   ├── 03_ARCHITECTURE_系統架構圖.md   # Mermaid 系統分層圖、ReAct 時序圖與狀態機
│   └── 04_QA_TEST_REPORT_驗證報告.md   # 自動化驗收測試報告（7/7 PASSED）
├── tests/
│   └── test_retention_system.py        # pytest 可執行驗收測試套件
├── presentation_one_pager.html         # 單頁 16:9 簡報展示檔
├── requirements.txt                    # Python 相依套件清單
└── README.md                           # 專案說明文件
```

### 📚 技術與規格文件列表

| 文件名稱 | 內容說明 | 檔案連結 |
| :--- | :--- | :--- |
| **需求規格書（PRD）** | 商業痛點、雙軌角色、FR/NFR 規格與 Gherkin BDD 可執行驗收標準（`AC-01`～`AC-06`） | [docs/01_PRD_需求規格書.md](docs/01_PRD_需求規格書.md) |
| **技術規格書（Tech Spec）** | 模組分工、30,000 筆資料 Schema、Random Forest 實測指標、工具契約與資安防呆設計 | [docs/02_TECH_SPEC_技術規格書.md](docs/02_TECH_SPEC_技術規格書.md) |
| **系統架構圖（Mermaid）** | 系統分層架構圖、ReAct 與 4 防呆護欄時序圖、單屏狀態機（GitHub 原生渲染） | [docs/03_ARCHITECTURE_系統架構圖.md](docs/03_ARCHITECTURE_系統架構圖.md) |
| **QA 驗證報告** | `pytest` 自動化驗收測試執行摘要與各項目驗證結果（7 / 7 PASSED） | [docs/04_QA_TEST_REPORT_驗證報告.md](docs/04_QA_TEST_REPORT_驗證報告.md) |
| **自動化驗收測試套件** | 對應 `AC-01`～`AC-06` 的可執行 `pytest` 單元、護欄與 `AppTest` 端對端測試 | [tests/test_retention_system.py](tests/test_retention_system.py) |
| **單頁專案簡報** | 16:9 簡報式 HTML，彙整痛點、技術與呈現形式（支援瀏覽器全螢幕與列印 PDF） | [presentation_one_pager.html](presentation_one_pager.html) |

### 自動化驗收測試（Executable Specifications）
```bash
python3 -m pytest -v
```

### 4 項企業級防呆護欄（實作於 `agent_core.py`，可於 Tab 3 即時互動測試）
1. **工具白名單與 `try/except` 容錯（`safe_dispatch_tool`）**：攔截 LLM 幻覺產生的未授權工具名稱與參數異常，回傳結構化錯誤字典讓模型自癒，絕不讓系統崩潰。
2. **`action_type` 合法代碼清單驗證（`VALID_ACTION_TYPES`）**：防止 LLM 自由字串偏移（例如將 `Basic_Coupon_High` 擅自改寫為「發放折價券」），確保後端報表統計 100% 一致。
3. **預算上限硬檢查護欄（Budget Cap Guardrail）**：在 `execute_retention_action` 內部獨立重查 `check_retention_policy`，若 `coupon_amount > max_coupon_budget` 或為負數則強制攔截並要求重試。
4. **依 `customer_id` 精準對齊執行日誌（`get_latest_action_log`）**：以客戶編號反向精準比對日誌，取代脆弱的 `RETENTION_ACTION_LOG[-1]`，杜絕模型漏呼叫時讀到上一筆舊紀錄。

---

## 💰 API 成本與免費額度防護設計（零成本預設＋優雅降級）

- **預設零成本離線智慧模擬模式（Mock Mode）**：無需申請任何 API Key，下載後即可 100% 完整遊玩所有情境、即時執行預訓練 Random Forest 預測、批次 ROI 巡檢與 4 項防呆護欄驗證。
- **選填即時 Gemini API（`google-genai`）與優雅降級（Graceful Fallback）**：可在左側欄選填 `GEMINI_API_KEY` 啟用即時 Gemini Function Calling；若遇到金鑰無效、網路超時、未安裝 SDK 或免費額度耗盡（HTTP 429），系統會自動捕捉例外並無縫降級回離線智慧模擬模式，同時顯示友善提示，絕不出現紅字報錯或網頁崩潰。

---

## 🚀 快速啟動指令

### 1. 安裝相依套件
```bash
pip install -r requirements.txt
```

### 2. （選做）重新生成 30,000 筆資料並離線訓練模型
> 本專案已預先產出 `ecommerce_churn_30k.csv` 與 `models/rf_churn_model.joblib`，若需重新訓練可執行：
```bash
python3 train_model.py
```

### 3. 啟動 Streamlit 網頁系統
```bash
streamlit run app.py
```
啟動後於瀏覽器開啟終端機顯示的本機網址（預設為 `http://localhost:8501`）即可開始體驗！
