import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df = df.drop_duplicates(subset=["EmployeeID"])
    df["AttritionFlag"] = (df["Attrition"] == "Yes").astype(int)
    df["TenureGroup"] = pd.cut(
        df["YearsAtCompany"],
        bins=[-1, 1, 4, 10, 30],
        labels=["0-1 yrs", "2-4 yrs", "5-10 yrs", "10+ yrs"]
    )
    return df


def run_eda(df: pd.DataFrame) -> None:
    overall_rate = df["AttritionFlag"].mean() * 100
    print(f"Total Employees: {len(df)}")
    print(f"Overall Attrition Rate: {overall_rate:.2f}%\n")

    print("--- Attrition Rate by Department ---")
    dept_summary = (
        df.groupby("Department")
        .agg(
            Headcount=("EmployeeID", "count"),
            AttritionRate=("AttritionFlag", lambda x: round(x.mean() * 100, 2)),
            AvgIncome=("MonthlyIncome", lambda x: round(x.mean(), 0)),
        )
        .sort_values(by="AttritionRate", ascending=False)
    )
    print(dept_summary, "\n")

    print("--- Attrition Rate by OverTime ---")
    ot_summary = df.groupby("OverTime")["AttritionFlag"].mean() * 100
    print(ot_summary.round(2), "\n")


def run_hypothesis_tests(df: pd.DataFrame) -> None:
    print("--- Statistical Hypothesis Testing ---")
    contingency = pd.crosstab(df["OverTime"], df["Attrition"])
    chi2, p_val, _, _ = stats.chi2_contingency(contingency)
    print(f"OverTime vs Attrition (Chi-Square): chi2={chi2:.2f}, p-value={p_val:.4e}")

    leavers = df[df["Attrition"] == "Yes"]["MonthlyIncome"]
    stayers = df[df["Attrition"] == "No"]["MonthlyIncome"]
    u_stat, p_income = stats.mannwhitneyu(leavers, stayers)
    print(f"MonthlyIncome Leavers vs Stayers (Mann-Whitney U): p-value={p_income:.4e}\n")


def train_attrition_model(df: pd.DataFrame) -> None:
    print("--- Predictive Attrition Model (Random Forest) ---")
    features = [
        "Age", "Gender", "Department", "Education", "YearsAtCompany",
        "MonthlyIncome", "JobSatisfaction", "WorkLifeBalance",
        "OverTime", "PerformanceRating", "DistanceFromHome_km", "TrainingTimesLastYear"
    ]
    X = df[features]
    y = df["AttritionFlag"]

    cat_cols = ["Gender", "Department", "Education", "OverTime"]
    num_cols = [c for c in features if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first"), cat_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, preds))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, probs):.3f}")


if __name__ == "__main__":
    data = load_and_clean_data("hr_workforce_data.csv")
    run_eda(data)
    run_hypothesis_tests(data)
    train_attrition_model(data)
