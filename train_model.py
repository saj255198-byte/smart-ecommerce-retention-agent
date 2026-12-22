"""
train_model.py
==============
離線資料生成與 Random Forest 客戶流失預測模型訓練腳本。
將「大數據生成、模型訓練與模型序列化」獨立拆分，避免 Streamlit 網頁每次重整都重新訓練模型。

執行方式：
    python3 train_model.py
    python3 train_model.py --force   # 強制重新生成 CSV 並重新訓練模型
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# 固定隨機種子，確保合成資料、切分與模型結果完全可重現
RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ecommerce_churn_30k.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "rf_churn_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

TIER_ENCODING = {"Bronze": 0, "Silver": 1, "Gold": 2, "Platinum": 3}

FEATURE_COLS = [
    "vip_tier_code",
    "tenure_months",
    "days_since_last_order",
    "orders_last_90d",
    "avg_order_value",
    "total_ltv",
    "support_tickets_90d",
    "app_login_days_30d",
    "cart_abandon_rate",
    "coupon_used_ratio",
]

FEATURE_LABELS_ZH = {
    "vip_tier_code": "會員等級",
    "tenure_months": "入會月數",
    "days_since_last_order": "距離上次下單天數",
    "orders_last_90d": "近 90 天訂單數",
    "avg_order_value": "平均客單價",
    "total_ltv": "累積消費總額 (LTV)",
    "support_tickets_90d": "近 90 天客服客訴次數",
    "app_login_days_30d": "近 30 天 App 登入天數",
    "cart_abandon_rate": "購物車放棄率",
    "coupon_used_ratio": "優惠券使用比例",
}


def generate_ecommerce_big_data(
    n_samples: int = 30000,
    csv_path: Path = DATA_PATH,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """生成 30,000 筆具真實商業關聯與隨機雜訊的合成電商客戶行為資料。"""
    rng = np.random.default_rng(random_state)

    customer_ids = [f"CUST_{i:05d}" for i in range(1, n_samples + 1)]
    vip_tiers = rng.choice(
        ["Bronze", "Silver", "Gold", "Platinum"],
        size=n_samples,
        p=[0.45, 0.30, 0.17, 0.08],
    )

    tier_aov_map = {"Bronze": 850, "Silver": 1500, "Gold": 2800, "Platinum": 5200}
    tier_tenure_map = {"Bronze": 10, "Silver": 20, "Gold": 32, "Platinum": 42}

    base_aov = np.array([tier_aov_map[t] for t in vip_tiers], dtype=float)
    base_tenure = np.array([tier_tenure_map[t] for t in vip_tiers], dtype=float)

    tenure_months = np.clip(rng.normal(base_tenure, 10, n_samples).round().astype(int), 1, 60)
    days_since_last_order = np.clip(rng.exponential(scale=38, size=n_samples).round().astype(int), 0, 180)
    orders_last_90d = np.clip(rng.poisson(lam=np.where(days_since_last_order < 30, 4.2, 1.2)), 0, 25)
    avg_order_value = np.clip(rng.normal(base_aov, base_aov * 0.25).round(1), 200, 18000)
    total_ltv = np.clip(
        (avg_order_value * (tenure_months * 0.65 + orders_last_90d) * rng.uniform(0.8, 1.25, n_samples)).round(0),
        500,
        500000,
    )
    support_tickets_90d = np.clip(rng.poisson(lam=0.7, size=n_samples), 0, 8)
    app_login_days_30d = np.clip(
        rng.normal(12 - days_since_last_order * 0.06, 5, n_samples).round().astype(int),
        0,
        30,
    )
    cart_abandon_rate = np.clip(rng.beta(2.2, 3.8, size=n_samples).round(3), 0.0, 1.0)
    coupon_used_ratio = np.clip(rng.beta(2.0, 2.5, size=n_samples).round(3), 0.0, 1.0)

    tier_risk = np.where(
        vip_tiers == "Bronze",
        0.45,
        np.where(vip_tiers == "Silver", 0.10, np.where(vip_tiers == "Gold", -0.25, -0.55)),
    )

    logit = (
        -2.65
        + 0.032 * days_since_last_order
        - 0.28 * orders_last_90d
        + 0.62 * support_tickets_90d
        + 0.35 * (support_tickets_90d >= 3).astype(float)
        - 0.08 * app_login_days_30d
        + 1.35 * cart_abandon_rate
        - 0.015 * tenure_months
        + tier_risk
        + rng.normal(0, 0.75, n_samples)
    )
    churn_prob_true = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.uniform(0, 1, n_samples) < churn_prob_true).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "vip_tier": vip_tiers,
            "tenure_months": tenure_months,
            "days_since_last_order": days_since_last_order,
            "orders_last_90d": orders_last_90d,
            "avg_order_value": avg_order_value,
            "total_ltv": total_ltv,
            "support_tickets_90d": support_tickets_90d,
            "app_login_days_30d": app_login_days_30d,
            "cart_abandon_rate": cart_abandon_rate,
            "coupon_used_ratio": coupon_used_ratio,
            "churned": churned,
        }
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[資料生成完成] {csv_path.name}（共 {len(df):,} 筆，流失率 {df['churned'].mean()*100:.2f}%）")
    return df


def load_or_generate_data(csv_path: Path = DATA_PATH, force: bool = False) -> pd.DataFrame:
    """若 CSV 已存在且未強制重產，直接讀取；否則重新生成 30,000 筆資料。"""
    if csv_path.exists() and not force:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        print(f"[資料載入完成] 讀取既有 {csv_path.name}（共 {len(df):,} 筆）")
        return df
    return generate_ecommerce_big_data(n_samples=30000, csv_path=csv_path)


def train_and_save_model(force: bool = False) -> dict:
    """執行特徵工程、分層切分、訓練 Random Forest 並透過 joblib 儲存模型與評估中繼資料。"""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_or_generate_data(DATA_PATH, force=force)
    df["vip_tier_code"] = df["vip_tier"].map(TIER_ENCODING)

    X = df[FEATURE_COLS]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_prob))
    prec = float(precision_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred).tolist()

    feature_importances = {
        col: round(float(imp), 4)
        for col, imp in zip(FEATURE_COLS, rf_model.feature_importances_)
    }

    # 從測試集中固定抽選 15 位代表性客戶（高風險 6 位、中風險 5 位、低風險 4 位）供 Tab 2 批次巡檢使用
    test_df = df.loc[X_test.index].copy()
    test_df["pred_prob"] = y_prob

    high_ids = test_df[test_df["pred_prob"] >= 0.65].sample(6, random_state=RANDOM_STATE)["customer_id"].tolist()
    mid_ids = (
        test_df[(test_df["pred_prob"] >= 0.40) & (test_df["pred_prob"] < 0.65)]
        .sample(5, random_state=RANDOM_STATE)["customer_id"]
        .tolist()
    )
    low_ids = test_df[test_df["pred_prob"] < 0.40].sample(4, random_state=RANDOM_STATE)["customer_id"].tolist()
    sample_batch_ids = high_ids + mid_ids + low_ids

    joblib.dump(rf_model, MODEL_PATH, compress=3)

    metadata = {
        "random_state": RANDOM_STATE,
        "n_samples": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "churn_rate": round(float(df["churned"].mean()), 4),
        "metrics": {
            "accuracy": round(acc, 4),
            "roc_auc": round(auc, 4),
            "precision_churn": round(prec, 4),
            "recall_churn": round(rec, 4),
            "f1_churn": round(f1, 4),
        },
        "confusion_matrix": cm,
        "feature_cols": FEATURE_COLS,
        "feature_labels_zh": FEATURE_LABELS_ZH,
        "feature_importances": feature_importances,
        "sample_batch_ids": sample_batch_ids,
        "tier_distribution": {k: int(v) for k, v in df["vip_tier"].value_counts().items()},
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"[模型訓練完成] 已儲存至 {MODEL_PATH}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"  Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成電商大數據並訓練 Random Forest 客戶流失預測模型")
    parser.add_argument("--force", action="store_true", help="強制重新生成 CSV 資料並重新訓練模型")
    args = parser.parse_args()
    train_and_save_model(force=args.force)
