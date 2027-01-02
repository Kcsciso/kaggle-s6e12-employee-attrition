# Kaggle Playground Series S6E12: Predicting Employee Attrition

基于 **特征工程 + 阶梯树模型（GBDT）+ 自研生成式 Tabular Mini-GPT + 严格折外融合** 的员工离职预测方案，评估指标为 **ROC-AUC**。

本项目全程坚持本地 5 折交叉验证（`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`）驱动，**不使用任何基于 Public LB 反馈微调/探测的刷榜补丁脚本**。在融入 2 份公开干净的 GPT-2 OOF 预测后，干净融合方案将 Public LB 提升至 **`0.83875`**（5 折 CV **`0.83745`**）。

---

## 实验进化记录

| 阶段 / 实验 | 核心思路 | 5 折 CV | Public LB | 备注 |
| :--- | :--- | :---: | :---: | :--- |
| Baseline | 原始基线方案 | - | `0.83724` | 初始基准 |
| 纯自研早期融合 | 6 模型基础融合 | - | `0.83832` | 未含后续阶梯特征与倒序 GPT 迭代 |
| `exp05` 纯自研主力 | 阶梯特征 3 树 + 自研正/倒序 Mini-GPT | `0.83690` | `0.83844` | 不依赖任何外部预测文件 |
| `exp06` 干净合体 | 5 个自研主力 + 2 个公开干净 GPT-2（Rank-Gauss） | `0.83745` | **`0.83875`** | CV `+0.00055`，LB `+0.00031` |
| `exp06` 精简提纯 | 剔除负权重 `my_gpt`，对比 Rank-Gauss 与 Logit/LLR 空间 | `0.83745` | - | 结构更精简（`submission_polished.csv`） |

### `exp06` 折外融合模型表现与权重（Rank-Gauss）

| 模型 | 来源 | 单模 5 折 CV | 归一化权重 |
| :--- | :--- | :---: | :---: |
| `pub_gpt2_vedant` | 公开干净 GPT-2 OOF（`vedant26s/s6e12-gpt2-fixed-order-oof`） | `0.83703` | `+0.313` |
| `pub_gpt2_next2060` | 公开干净 GPT-2 OOF（`next2060/s6e12-oof-judge`） | `0.83691` | `+0.300` |
| `my_cb_stair` | 自研 CatBoost（阶梯特征） | `0.83640` | `+0.114` |
| `my_xgb_stair` | 自研 XGBoost（阶梯特征） | `0.83661` | `+0.096` |
| `my_gpt_rev_hybrid` | 自研倒序混合微调 Mini-GPT | `0.83461` | `+0.085` |
| `my_lgb_stair` | 自研 LightGBM（阶梯特征） | `0.83656` | `+0.076` |
| `my_gpt` | 自研正序 Mini-GPT（精简版已剔除） | `0.83541` | `-0.016` |

> **关键发现**：自研 4 个保留主力在合体方案中贡献了 **37.1%** 的有效正向权重；其中 `my_gpt_rev_hybrid` 虽然单模略低于正序 `my_gpt`，但因与正序公开 GPT-2 视角互补，获得了更高的融合权重（`+0.085` vs `-0.016`）。

---

## 核心技术亮点

1. **面向合成数据的阶梯特征工程（`src/features.py`，`27 -> 83` 列）**
   - 构造核心业务交互特征（`eng_minus_burn`、`eng_div_burn`、`overtime_x_burn`、`no_promo_ratio`）。
   - 对浮点评分拆解整数台阶（`np.floor`）与小数末位（`0~9`），降低树模型捕获阶梯跳变规律的深度成本。
   - 提取月薪整除/取余特征（`inc_k`、`inc_mod100`、`inc_mod1000`）与不触碰标签的联合出现频率编码。
2. **从零构建 PyTorch 生成式 `TabularMiniGPT`（`src/vocab.py`、`src/mini_gpt.py`）**
   - 为每列特征添加 `"列名="` 前缀并只基于训练集建词表（`monthly_income` 按 `// 100` 分档），避免跨列数字语义撞车与测试集泄露。
   - 使用带因果掩码（`diagonal=1`）的 Transformer 堆叠架构（默认 3 层、`d_model=128`、4 头注意力、GELU）。
   - 通过贝叶斯对数似然比评分：分别拼接 `TARGET=0` / `TARGET=1` 计算两句总交叉熵违和感 `nll0`、`nll1`，利用 `LLR = nll0 - nll1` 与先验对数几率反推离职概率。
3. **跨分布折外融合（`src/blend.py`）**
   - 使用 `Rank-Gauss`（`ndtri((rankdata(x) - 0.5) / len(x))`）统一对齐树模型概率与 GPT 对数似然比（LLR）尺度，并在 `exp06` 中与原生 `Logit/LLR` 空间做对比校验。
   - 严格使用同一套 5 折切分训练元学习器，避免融合权重过拟合验证集。
4. **可移植工程结构（`src/config.py`）**
   - 基于 `pathlib.Path` 自动定位根目录，消除绝对路径硬编码。
   - 通过 `.gitignore` 隔离原始数据集、模型权重与预测缓存文件。

---

## 项目目录结构

```text
Predicting Employee Attrition/
├── assets/                                  # 预留图表与可视化资源
├── data/                                    # 原始数据目录（已由 .gitignore 忽略）
│   └── raw/                                 # train.csv, test.csv, sample_submission.csv
├── notebooks/                               # Kaggle 完整实验运行记录
│   ├── exp04-s6e12-mini-gpt.ipynb           # 自研正序 Mini-GPT 训练与预测
│   ├── exp04b-s6e12-rev-hybrid-gpt.ipynb    # 自研倒序混合微调 Mini-GPT
│   ├── exp05-s6e12-final-stacking.ipynb     # 阶梯特征树模型训练与纯自研融合
│   └── exp06-s6e12-clean-blend.ipynb        # Rank-Gauss / Logit-LLR 干净融合
├── outputs/                                 # OOF/Test 预测与提交文件（已忽略）
├── src/                                     # 模块化核心源码
│   ├── config.py                            # 全局路径、种子与特征语序配置
│   ├── features.py                          # 阶梯、尾数、取余与频率特征工程
│   ├── vocab.py                             # 表格序列化词表编码器
│   ├── mini_gpt.py                          # TabularMiniGPT 网络结构与贝叶斯 LLR 打分
│   └── blend.py                             # 自动扫描 OOF 的 5 折 Rank-Gauss 融合器
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 快速运行与复现

1. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```
2. **准备数据**
   - 从 Kaggle 下载 `playground-series-s6e12` 的 `train.csv`、`test.csv`、`sample_submission.csv` 放入 `data/raw/`。
3. **验证各核心模块**（请在项目根目录使用 `-m` 模式运行）
   ```bash
   python -m src.config
   python -m src.features
   python -m src.vocab
   python -m src.mini_gpt
   python -m src.blend
   ```
4. **复现 Kaggle 完整训练与融合**
   - `exp04` / `exp04b` / `exp05` 依次产出各单模 `*_oof.npy` 与 `*_test.npy`。
   - `exp06` 挂载上述输出及公开干净 GPT-2 数据集，生成最终提交文件：
     - `vedant26s/s6e12-gpt2-fixed-order-oof`
     - `next2060/s6e12-oof-judge`
在这个员工离职预测项目里，我做得比较好的地方是没有只靠传统模型，而是把员工的 27 项原始信息挖深到 83 项，同时自己写了一个像读句子一样“读表格”的小型 GPT 模型，通过对比“假设离职”和“假设留任”哪种说法更顺理成章来判断风险。在严格分组检查、不靠榜单反复试错的前提下，纯自研方案把初始分数从 0.83724 提升到了 0.83844，后来结合两个公开强模型组合打分，最终线上成绩达到 0.83875、本地验证 0.83745，其中我保留的 4 个自研模型占了 37.1% 的有效权重。过程中遇到的最大问题是两个“不合拍”：不同模型打分用的尺子不一样，没法直接相加；而且我正着读表格的模型和公开强模型想法太像，合在一起不仅没帮忙，权重反而是负的。我的解决办法是先把所有模型的分数按排名换算到同一把尺子上再合并，同时把我自己模型里原本“从左往右读”的表格顺序倒过来重新训练了一版，强迫它换个角度找规律。结果这版倒着读的模型虽然单考成绩略低一点，但因为和正着读的模型形成互补，拿到了正的加分权重，把原来撞车的版本删掉后整体成绩依然稳稳保持在 0.83745。

---

## 致谢

感谢 Kaggle 社区中提供高质量且带完整本地验证（OOF）的开源贡献者：`vedant26s`、`next2060`。
