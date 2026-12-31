from pathlib import Path
# 1. 自动定位项目根目录（src/config.py 往上退两级）
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "outputs"

TRAIN_PATH = RAW_DATA_DIR / "train.csv"
TEST_PATH = RAW_DATA_DIR / "test.csv"

# 2. 全局统一超参数（保证所有模块 5 折切分 100% 对齐）
SEED = 42
N_SPLITS = 5
TARGET_COL = "attrition"
ID_COL = "id"

# 3. 给 Mini-GPT 用的 27 列固定语序（高信号特征排在前面）
ORDERED_COLS = [
    "engagement_score", "burnout_score", "manager_support_score", "work_life_balance_score",
    "overtime_hours_per_week", "performance_rating", "salary_hike_pct", "years_since_promotion",
    "work_mode", "perceived_ai_job_risk", "commute_minutes", "last_review_score",
    "monthly_income", "job_level", "years_at_company", "total_working_years",
    "age", "num_prior_companies", "job_role", "training_hours",
    "stock_option_level", "department", "business_travel_days_per_year",
    "marital_status", "education_level", "gender", "uses_ai_tools_at_work",
]

# 自检模块：直接运行本文件时，验证路径是否真的存在
if __name__ == "__main__":
    print("项目根目录:", ROOT_DIR)
    print("train.csv 存在吗?", TRAIN_PATH.exists())
    print("outputs 目录存在吗?", OUTPUT_DIR.exists())