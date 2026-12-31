import torch
import torch.nn as nn
import math
import torch.nn.functional as F


class TabularMiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        max_len: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 1. 词向量表 + 座位位置向量表
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        # 2. 堆叠 3 层 Transformer Block（注意用 gelu，和 GPT-2 风格一致）
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)

        # 3. 输出头：把 d_model 维特征映射回整张词表的分数
        self.lm_head = nn.Linear(d_model, vocab_size)
    

    def forward(self, x: torch.Tensor):
        T = x.size(1)  # 序列长度（通常是 1 个 TARGET + 27 个特征 = 28）
        pos = torch.arange(T, device=x.device)

        # TODO 1：把“词向量”和“位置向量”相加
        h = self.tok_emb(x) + self.pos_emb(pos)

        # TODO 2：右上三角填 -inf 防偷看（思考：diagonal 填 0 还是 1？自己能看自己吗？）
        mask = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device),
            diagonal=1,
        )

        h = self.blocks(h, mask=mask)
        h = self.ln_f(h)

        # TODO 3：通过输出头把 h 投影回词表分数
        logits = self.lm_head(h)
        return logits
    
@torch.no_grad()
def score_attrition(
    model: TabularMiniGPT,
    x_feat: torch.Tensor,
    prior: float = 0.178,
    target0_id: int = 1,
    target1_id: int = 2,
):
    """分别假设员工留任/离职，比较两句话的自然度差值 (LLR) 反推离职概率"""
    model.eval()
    B = x_feat.size(0)
    device = x_feat.device

    # 1. 在 27 列特征前面分别拼上 TARGET=0 (1号) 和 TARGET=1 (2号)
    t0 = torch.full((B, 1), target0_id, dtype=torch.long, device=device)
    t1 = torch.full((B, 1), target1_id, dtype=torch.long, device=device)
    # TODO 1：沿列维度把目标前缀和特征拼成 (B, 28)（dim=0 拼行，dim=1 拼列）
    seq0 = torch.cat([t0, x_feat], dim=1)
    seq1 = torch.cat([t1, x_feat], dim=1)

    def seq_nll(seq: torch.Tensor) -> torch.Tensor:
        # TODO 2：错位对齐——前 27 位输出预测第 1~27 位真实词（从下标几开始？）
        logits = model(seq)[:, :-1, :]       # (B, 27, V)
        targets = seq[:, 1:]               # (B, 27)
        # PyTorch 的 cross_entropy 要求词表维 V 放在第 1 维，所以先转置成 (B, V, 27)
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        return loss.sum(dim=1)               # 每名员工 27 列的总违和感

    # 2. 自然度差值 LLR = log P(x|y=1) - log P(x|y=0)
    nll0 = seq_nll(seq0)
    nll1 = seq_nll(seq1)
    # TODO 3：哪一个减哪一个，才能在“离职更自然（nll1 更小）”时让 LLR 为正？
    llr = nll0 - nll1

    prior_log_odds = math.log(prior / (1.0 - prior))
    probs = torch.sigmoid(llr + prior_log_odds)
    return llr, probs


if __name__ == "__main__":
    model = TabularMiniGPT(vocab_size=1500)
    fake_feats = torch.randint(3, 1500, (4, 27))  # 模拟 4 名员工的 27 列特征
    llr, probs = score_attrition(model, fake_feats)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,} | LLR 形状: {tuple(llr.shape)}")
    print(f"未训练随机概率: {[round(p, 3) for p in probs.tolist()]}")