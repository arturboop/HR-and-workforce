# HR & Workforce Analytics: Employee Attrition & Retention Analysis

## Project Overview
This data analytics project explores workforce demographics, compensation, job satisfaction, and key drivers of employee turnover (**Attrition**). The goal is to identify high-risk employee segments and provide data-backed recommendations to improve retention.

## Repository Structure
- `hr_workforce_data.csv` — Synthetic dataset containing 1,200 employee records across 15 HR features.
- `HR_Workforce_Analysis.ipynb` — Jupyter Notebook with Exploratory Data Analysis (EDA), visualizations, and hypothesis testing.
- `hr_analytics.py` — Standalone Python script for data cleaning, statistical testing, and predictive modeling (Random Forest).
- `requirements.txt` — Python dependencies required to run the project.
- `README.md` — Project documentation, methodology, key insights, and business recommendations.

## Key Business Questions
1. What is the overall employee attrition rate, and which departments experience the highest turnover?
2. How strongly do **OverTime**, **MonthlyIncome**, and **JobSatisfaction** impact attrition?
3. Can we predict which employees are at high risk of leaving using machine learning?

## Key Insights
- **Overtime is the #1 driver of turnover:** Employees working overtime leave at nearly **3x the rate** of those who do not.
- **Early-tenure vulnerability:** Employees within their **first 2 years** at the company show significantly higher attrition rates.
- **Departmental disparity:** **Customer Support** and **Sales** exhibit the highest turnover, correlating with lower base compensation and higher overtime frequency.

## Tech Stack
- **Python 3.10+**
- **Pandas & NumPy** (Data manipulation & feature engineering)
- **SciPy** (Chi-square & Mann-Whitney U hypothesis testing)
- **Scikit-Learn** (Attrition risk classification model)
- **Matplotlib / Seaborn** (Data visualization)

## How to Run
```bash
pip install -r requirements.txt
python hr_analytics.py
```
