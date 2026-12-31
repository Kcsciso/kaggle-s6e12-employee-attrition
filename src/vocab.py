import numpy as np
import pandas as pd
from src.config import ORDERED_COLS, TRAIN_PATH, TEST_PATH


def build_vocab_and_encode(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    ordered_cols=ORDERED_COLS
):
    """把表格特征按固定语序翻译成整数词编号，供 Mini-GPT 使用"""
    # 初始化词表，预留 3 个特殊编号：<UNK>=0, TARGET=0 -> 1, TARGET=1 -> 2
    vocab = {"<UNK>": 0, "TARGET=0": 1, "TARGET=1": 2}

    X_tok_tr = np.zeros((len(tr_df), len(ordered_cols)), dtype=np.int64)
    X_tok_te = np.zeros((len(te_df), len(ordered_cols)), dtype=np.int64)

    for i, col in enumerate(ordered_cols):
        s_tr = tr_df[col].copy()
        s_te = te_df[col].copy()

        # 月薪取值太碎，按每 100 元合并一档，减少罕见词和词表膨胀
        if col == "monthly_income":
            s_tr = (s_tr // 100).astype(int)
            s_te = (s_te // 100).astype(int)

        # TODO 2：给值加上 "列名=" 前缀，防止不同列的相同数字撞车
        s_tr = col + "=" + s_tr.astype(str)
        s_te = col + "=" + s_te.astype(str)

        # 只用训练集建立词表，避免偷看测试集
        for word in s_tr.unique():
            vocab[word] = len(vocab)

        # TODO 3：把文字映射成编号，没见过的词用 .fillna(...) 归入 <UNK>
        X_tok_tr[:, i] = s_tr.map(vocab).fillna(0).astype(np.int64)
        X_tok_te[:, i] = s_te.map(vocab).fillna(0).astype(np.int64)

    return X_tok_tr, X_tok_te, vocab


if __name__ == "__main__":
    tr_sample = pd.read_csv(TRAIN_PATH, nrows=1000)
    te_sample = pd.read_csv(TEST_PATH, nrows=1000)
    X_tr, X_te, vocab = build_vocab_and_encode(tr_sample, te_sample)
    unk_cnt = (X_te == 0).sum()
    print(f"词表大小: {len(vocab)}")
    print(f"编码形状: train={X_tr.shape}, test={X_te.shape} | 测试集未知词(<UNK>)数: {unk_cnt}")