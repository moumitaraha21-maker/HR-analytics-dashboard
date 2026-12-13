# HR Analytics Dashboard — Employee Attrition & Retention Analysis

**Project 3 — Data Analytics with Python (Power BI-Style HR Suite)**  
**Reference:** [HR Analytics Dashboard - Power BI - Employee Attrition Analysis](https://www.youtube.com/watch?v=tGrEGku646A)

---

## Project Objectives Covered
1. **Analyze employee dataset (`1,470` employees)**: Preprocessing, missing-value imputation, and profiling across salary, department, job role, age, total experience, tenure, overtime, business travel, and satisfaction ratings.
2. **Build HR KPIs**: Total Headcount (`1,470`), Active Workforce (`1,248`), Attrition Count (`222`), **Attrition Rate (`15.10%`)**, **Retention Rate (`84.90%`)**, Avg Monthly Salary (`$7,609`), and Avg Experience (`8.4 yrs`).
3. **Identify patterns in employee attrition**: Peak churn identified in early tenure (`0–1 Yr`: `20.7%`), young workforce (`18–25`: `27.9%`), entry-level pay (`Under $4K`: `26.7%`), frequent travelers (`22.8%`), and chronic OverTime (`23.2%` vs `11.4%`).
4. **Correlation analysis for key factors**: Full Pearson correlation matrix ranking positive attrition triggers (**OverTime** `r = +0.15`, **Commute Distance**) and protective retention anchors (**Monthly Income** `r = -0.23`, **Age** `r = -0.21`, **Work-Life Balance** `r = -0.15`, **Job Satisfaction** `r = -0.12`, **Experience** `r = -0.12`).
5. **Compare attrition across departments and roles**: Department benchmarks (**Sales** `18.4%`, **HR** `17.0%`, **R&D** `13.3%`) and 9 Job Roles led by **Sales Representative** (`34.0%`) and **Laboratory Technician** (`24.2%`).
6. **HR Decision-Making Dashboard**: 4 high-resolution dark-themed PNG dashboards + a standalone interactive HTML dashboard (`hr_dashboard.html`) with live **Department**, **Gender**, and **OverTime** slicers.

---

## Folder Contents (`syn intern 3/`)
- `hr_analytics_dashboard.py` — Complete Python HR analytics pipeline, PNG dashboard generator, and interactive HTML exporter.
- `hr_dashboard.html` — Interactive Power BI-style web dashboard (open directly in any browser; works 100% offline).
- `hr_employee_attrition.csv` — Cleaned 1,470-employee HR dataset with analytical bands.
- `department_role_summary.csv` — Department × Job Role KPI benchmark summary.
- `fig1_hr_executive_dashboard.png` — Executive KPI cards, Department split, Age band attrition, Education donut, Salary slabs, Marital/Gender split, and OverTime impact.
- `fig2_attrition_patterns_experience.png` — Tenure lifecycle curve, Salary vs Experience scatter, Business Travel, Commute Distance, and Promotion Lag charts.
- `fig3_correlation_key_factors.png` — 12-feature Pearson correlation heatmap, ranked attrition drivers, Job Satisfaction × Work-Life Balance matrix, and Department Salary boxplots.
- `fig4_department_role_insights.png` — Job Role attrition ranking, Salary-vs-Attrition Risk Quadrant, Role Retention vs Attrition bars, and HR Retention Playbook.

---

## How to Run
```powershell
cd "c:\Users\moumi\OneDrive\Desktop\syn intern 1\syn intern 3"
python hr_analytics_dashboard.py
```
Double-click **`hr_dashboard.html`** to explore the interactive HR decision-making dashboard in any browser.
