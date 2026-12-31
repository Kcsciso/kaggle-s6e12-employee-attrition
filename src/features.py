import numpy as np
import pandas as pd
from src.config import ID_COL, TARGET_COL, TRAIN_PATH, TEST_PATH


def build_staircase_features(tr_df: pd.DataFrame, te_df: pd.DataFrame):
    """输入原始 train/test，返回带阶梯、尾数、取余和频率的新特征表"""
    feat_cols = [c for c in te_df.columns if c != ID_COL]
    float_cols = [c for c in feat_cols if pd.api.types.is_float_dtype(tr_df[c])]

    X_tr = tr_df[feat_cols].copy()
    X_te = te_df[feat_cols].copy()
    all_raw = pd.concat([X_tr, X_te], ignore_index=True)

    for df in (X_tr, X_te):
        # 1. 强业务组合（单列 AUC 达 0.81+）
        # TODO 1：敬业度减倦怠度 (engagement_score - burnout_score)
        df["eng_minus_burn"] = df["engagement_score"] - df["burnout_score"]
        df["eng_div_burn"] = df["engagement_score"] / (df["burnout_score"] + 0.5)
        df["overtime_x_burn"] = df["overtime_hours_per_week"] * df["burnout_score"]
        df["no_promo_ratio"] = df["years_since_promotion"] / (df["years_at_company"] + 1.0)

        # 2. 阶梯整数 + 小数末位 (0~9)
        for c in float_cols:
            # TODO 2：用 np.floor 取整数台阶，用 % 10 取小数点后第 1 位
            df[f"{c}_floor"] = np.floor(df[c]).astype(np.int16)
            df[f"{c}_tail"] = (np.round(df[c] * 10).astype(np.int64) % 10).astype(np.int8)

        # 3. 月薪取余与整除台阶
        inc = np.round(df["monthly_income"]).astype(np.int64)
        df["inc_mod100"] = (inc % 100).astype(np.int16)
        df["inc_mod1000"] = (inc % 1000).astype(np.int16)
        df["inc_k"] = (inc // 1000).astype(np.int16)

    # 4. 联合出现频率编码（不碰标签，零泄露）
    for c in feat_cols:
        vc = all_raw[c].value_counts()
        # TODO 3：用 .map(vc) 把原值替换成它的出现次数
        X_tr[f"freq_{c}"] = X_tr[c].map(vc).fillna(0).astype(np.int32)
        X_te[f"freq_{c}"] = X_te[c].map(vc).fillna(0).astype(np.int32)

    return X_tr, X_te


# 自检模块：只读前 1000 行快速验证，1 秒出结果
if __name__ == "__main__":
    tr_sample = pd.read_csv(TRAIN_PATH, nrows=1000)
    te_sample = pd.read_csv(TEST_PATH, nrows=1000)
    X_tr, X_te = build_staircase_features(tr_sample, te_sample)
    print(f"原始列数: {te_sample.shape[1] - 1} -> 新特征列数: {X_tr.shape[1]}")
    print("空值总数:", X_tr.isnull().sum().sum(), X_te.isnull().sum().sum())