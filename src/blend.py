import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from src.config import ID_COL, N_SPLITS, OUTPUT_DIR, SEED, TARGET_COL, TEST_PATH, TRAIN_PATH


def rank_gauss(x: np.ndarray) -> np.ndarray:
    """把任意模型的预测分按排名映射到标准正态分布"""
    # TODO 1：除以样本总数 len(x)，把排名压缩到 (0, 1) 之间
    return ndtri((rankdata(x) - 0.5) / len(x))


def load_oof_models(n_train: int, n_test: int) -> dict:
    """自动扫描 outputs/ 下成对的 *_oof.npy 和 *_test.npy"""
    models = {}
    for oof_path in sorted(OUTPUT_DIR.glob("*_oof.npy")):
        name = oof_path.name.replace("_oof.npy", "")
        test_path = OUTPUT_DIR / f"{name}_test.npy"
        if not test_path.exists():
            continue
        oof, pred = np.load(oof_path).ravel(), np.load(test_path).ravel()
        if len(oof) == n_train and len(pred) == n_test and not np.isnan(oof).any():
            models[name] = (oof, pred)
    return models


def oof_stack_blend(models: dict, y: np.ndarray, c: float = 0.1):
    """严格 5 折折外 Rank-Gauss + LogisticRegression 融合"""
    names = list(models.keys())
    X_oof = np.column_stack([rank_gauss(models[k][0]) for k in names])
    X_test = np.column_stack([rank_gauss(models[k][1]) for k in names])

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    final_oof = np.zeros(len(y))
    final_test = np.zeros(len(X_test))
    coefs = []

    for tr_idx, va_idx in skf.split(X_oof, y):
        meta = LogisticRegression(C=c, max_iter=1000)
        # TODO 2：在训练折 tr_idx 上拟合，在验证折 va_idx 上做折外预测
        meta.fit(X_oof[tr_idx], y[tr_idx])
        final_oof[va_idx] = meta.predict_proba(X_oof[va_idx])[:, 1]
        final_test += meta.predict_proba(X_test)[:, 1] / N_SPLITS
        coefs.append(meta.coef_[0])

    # TODO 3：coefs 形状是 (5折, 模型数)，沿哪个 axis 求平均才能得到每个模型的平均权重？
    weights = np.mean(coefs, axis=0)
    weights = weights / np.sum(np.abs(weights))
    return names, weights, final_oof, final_test


if __name__ == "__main__":
    train = pd.read_csv(TRAIN_PATH, usecols=[ID_COL, TARGET_COL])
    raw_y = train[TARGET_COL]
    y = raw_y.values.astype(int) if pd.api.types.is_numeric_dtype(raw_y) else raw_y.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).values
    n_test = len(pd.read_csv(TEST_PATH, usecols=[ID_COL]))

    models = load_oof_models(len(y), n_test)
    names, weights, final_oof, _ = oof_stack_blend(models, y)
    for name, w in sorted(zip(names, weights), key=lambda x: x[1], reverse=True):
        print(f"  {name:20s} | 单模 CV: {roc_auc_score(y, models[name][0]):.5f} | 权重: {w:+.3f}")
    print(f"融合总 CV: {roc_auc_score(y, final_oof):.5f}")