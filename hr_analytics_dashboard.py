"""
==============================================================================
  HR ANALYTICS DASHBOARD — EMPLOYEE ATTRITION & RETENTION ANALYSIS
  Project 3 — Data Analytics with Python (Power BI Style Suite)
  Reference: https://www.youtube.com/watch?v=tGrEGku646A
==============================================================================
Covers:
  1. Employee dataset generation & preprocessing (salary, department, experience)
  2. HR KPIs: Headcount, Attrition Count, Attrition Rate, Retention Rate, Avg Salary, Avg Tenure
  3. Patterns in employee attrition (Age, Salary Slab, Experience, OverTime, Travel, Promotion Lag)
  4. Correlation analysis & ranked key factors driving attrition
  5. Department & Job Role attrition comparison
  6. 4 High-Res Dark Dashboards (PNG) + Standalone Interactive Power BI-Style HTML Dashboard
==============================================================================
"""

import os
import json
import tempfile
import warnings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MPL_CACHE = os.path.join(tempfile.gettempdir(), "mpl_cache_syn_intern3")
os.makedirs(MPL_CACHE, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", MPL_CACHE)

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 1. POWER BI DARK THEME & TYPOGRAPHY (Zero missing glyph boxes)
# ----------------------------------------------------------------------------
BG_DARK   = "#0b0f19"
BG_CARD   = "#131a2a"
BG_ACCENT = "#1c2539"
BORDER    = "#26324d"
TEXT_MAIN = "#f1f5f9"
TEXT_SUB  = "#94a3b8"
CYAN      = "#38bdf8"
TEAL      = "#14b8a6"
GREEN     = "#10b981"
AMBER     = "#f59e0b"
ROSE      = "#f43f5e"
VIOLET    = "#8b5cf6"
INDIGO    = "#6366f1"

PALETTE = [CYAN, ROSE, GREEN, AMBER, VIOLET, INDIGO, TEAL]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.facecolor": BG_CARD,
    "figure.facecolor": BG_DARK,
    "text.color": TEXT_MAIN,
    "axes.labelcolor": TEXT_SUB,
    "xtick.color": TEXT_SUB,
    "ytick.color": TEXT_SUB,
    "axes.edgecolor": BORDER,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": BORDER,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
})


def style_ax(ax, title="", xlabel="", ylabel="", grid_axis="both"):
    ax.set_facecolor(BG_CARD)
    ax.set_title(title, color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_SUB, fontsize=9.5, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_SUB, fontsize=9.5, labelpad=6)
    ax.tick_params(colors=TEXT_SUB, labelsize=8.5)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(BORDER)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=BORDER, linestyle="--", alpha=0.45)
    else:
        ax.grid(False)


def add_kpi_card(fig, rect, label, value, sub_text, accent_color):
    ax_k = fig.add_axes(rect)
    ax_k.set_axis_off()
    box = FancyBboxPatch(
        (0.02, 0.05), 0.96, 0.90,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=BG_CARD, edgecolor=BORDER, linewidth=1.2,
        transform=ax_k.transAxes,
    )
    ax_k.add_patch(box)
    top_bar = FancyBboxPatch(
        (0.04, 0.89), 0.92, 0.05,
        boxstyle="round,pad=0,rounding_size=0.02",
        facecolor=accent_color, edgecolor="none",
        transform=ax_k.transAxes,
    )
    ax_k.add_patch(top_bar)
    ax_k.text(0.08, 0.67, label.upper(), color=TEXT_SUB, fontsize=8.3,
              fontweight="bold", transform=ax_k.transAxes)
    ax_k.text(0.08, 0.34, value, color=TEXT_MAIN, fontsize=17,
              fontweight="bold", transform=ax_k.transAxes)
    ax_k.text(0.08, 0.13, sub_text, color=accent_color, fontsize=8.3,
              fontweight="bold", transform=ax_k.transAxes)


# ----------------------------------------------------------------------------
# 2. GENERATE & PREPROCESS REALISTIC 1,470-EMPLOYEE HR DATASET
# ----------------------------------------------------------------------------
np.random.seed(1470)
N = 1470

dept_roles = {
    "Research & Development": [
        ("Research Scientist",        0.31, 3600, 6200, 1.00),
        ("Laboratory Technician",     0.27, 2600, 4800, 1.35),
        ("Manufacturing Director",    0.15, 6800, 11500, 0.55),
        ("Healthcare Representative", 0.14, 6200, 10800, 0.58),
        ("Research Director",         0.07, 12500, 19200, 0.38),
        ("Manager",                   0.06, 11800, 18500, 0.42),
    ],
    "Sales": [
        ("Sales Executive",           0.68, 4800, 9800, 1.15),
        ("Sales Representative",      0.22, 2300, 4400, 1.85),
        ("Manager",                   0.10, 11500, 18200, 0.48),
    ],
    "Human Resources": [
        ("Human Resources",           0.82, 2900, 6500, 1.28),
        ("Manager",                   0.18, 11000, 17500, 0.45),
    ],
}

dept_probs = [0.64, 0.30, 0.06]
dept_names = ["Research & Development", "Sales", "Human Resources"]
edu_fields = ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"]
edu_probs  = [0.39, 0.30, 0.12, 0.10, 0.03, 0.06]
genders    = ["Male", "Female"]
marital_st = ["Married", "Single", "Divorced"]
travel_cat = ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]

rows = []
for emp_idx in range(1, N + 1):
    dept = np.random.choice(dept_names, p=dept_probs)
    roles_info = dept_roles[dept]
    r_names = [r[0] for r in roles_info]
    r_probs = [r[1] for r in roles_info]
    r_idx = np.random.choice(len(roles_info), p=r_probs)
    role, _, sal_min, sal_max, role_risk = roles_info[r_idx]

    # Age & Experience coherent with seniority
    if role in ["Manager", "Research Director", "Manufacturing Director"]:
        age = int(np.clip(np.random.normal(43, 6.5), 30, 60))
    elif role in ["Sales Representative", "Laboratory Technician"]:
        age = int(np.clip(np.random.normal(31, 6.5), 19, 55))
    else:
        age = int(np.clip(np.random.normal(36, 7.5), 21, 60))

    max_exp = max(1, age - 19)
    total_exp = int(np.clip(np.random.normal(min(max_exp * 0.62, 11.5), 5.2), 0, max_exp))
    years_at_company = int(np.clip(np.random.uniform(0.35, 0.92) * total_exp, 0, min(total_exp, 32)))
    years_since_promo = int(np.clip(np.random.exponential(2.4), 0, max(1, years_at_company)))

    # Monthly Income correlated with role + experience
    exp_factor = min(1.0, total_exp / 22.0)
    base_sal = sal_min + (sal_max - sal_min) * (0.32 + 0.68 * exp_factor)
    monthly_income = int(np.clip(np.random.normal(base_sal, (sal_max - sal_min) * 0.12), sal_min * 0.88, 19999))

    gender = np.random.choice(genders, p=[0.59, 0.41])
    marital = np.random.choice(marital_st, p=[0.46, 0.32, 0.22])
    overtime = np.random.choice(["Yes", "No"], p=[0.29, 0.71])
    travel = np.random.choice(travel_cat, p=[0.70, 0.19, 0.11])
    edu_level = int(np.random.choice([1, 2, 3, 4, 5], p=[0.11, 0.19, 0.39, 0.27, 0.04]))
    edu_field = (
        "Marketing" if dept == "Sales" and np.random.rand() < 0.42
        else ("Human Resources" if dept == "Human Resources" and np.random.rand() < 0.45
              else np.random.choice(edu_fields, p=edu_probs))
    )

    distance_km = int(np.clip(np.random.exponential(8.5) + 1, 1, 29))
    job_satisfaction = int(np.random.choice([1, 2, 3, 4], p=[0.20, 0.19, 0.31, 0.30]))
    env_satisfaction = int(np.random.choice([1, 2, 3, 4], p=[0.19, 0.20, 0.31, 0.30]))
    work_life_balance = int(np.random.choice([1, 2, 3, 4], p=[0.08, 0.23, 0.56, 0.13]))
    perf_rating = int(np.random.choice([3, 4], p=[0.84, 0.16]))
    percent_hike = int(np.clip(np.random.normal(14.2 if perf_rating == 3 else 20.8, 2.4), 11, 25))
    num_companies = int(np.clip(np.random.poisson(2.3), 0, 9))

    # Realistic logistic attrition probability driven by key HR factors
    logit = (
        -2.55
        + (1.28 if overtime == "Yes" else 0.0)
        + (0.55 if travel == "Travel_Frequently" else (-0.25 if travel == "Non-Travel" else 0.0))
        + (0.48 if marital == "Single" else (-0.18 if marital == "Divorced" else 0.0))
        + (role_risk - 1.0) * 0.75
        - (monthly_income - 6500) / 7200.0
        - (job_satisfaction - 2.5) * 0.48
        - (env_satisfaction - 2.5) * 0.36
        - (work_life_balance - 2.7) * 0.42
        - (years_at_company - 5.5) * 0.055
        + (distance_km - 9.0) * 0.036
        + (years_since_promo - 2.0) * 0.085
        - (age - 35.0) * 0.028
    )
    prob_attr = 1.0 / (1.0 + np.exp(-logit))
    attrition = "Yes" if np.random.rand() < prob_attr else "No"

    rows.append({
        "EmpID": f"EMP{emp_idx:04d}",
        "Age": age,
        "Gender": gender,
        "MaritalStatus": marital,
        "EducationLevel": edu_level,
        "EducationField": edu_field,
        "Department": dept,
        "JobRole": role,
        "TotalWorkingYears": total_exp,
        "YearsAtCompany": years_at_company,
        "YearsSinceLastPromotion": years_since_promo,
        "MonthlyIncome": monthly_income,
        "PercentSalaryHike": percent_hike,
        "OverTime": overtime,
        "BusinessTravel": travel,
        "DistanceFromHomeKm": distance_km,
        "JobSatisfaction": job_satisfaction,
        "EnvironmentSatisfaction": env_satisfaction,
        "WorkLifeBalance": work_life_balance,
        "PerformanceRating": perf_rating,
        "NumCompaniesWorked": num_companies,
        "Attrition": attrition,
    })

df = pd.DataFrame(rows)

# Inject a small realistic missing-value sample (0.5%) and preprocess cleanly
null_idx = np.random.choice(df.index, size=10, replace=False)
df.loc[null_idx[:5], "MonthlyIncome"] = np.nan
df.loc[null_idx[5:], "DistanceFromHomeKm"] = np.nan

missing_before = int(df.isnull().sum().sum())
df["MonthlyIncome"] = df["MonthlyIncome"].fillna(
    df.groupby("JobRole")["MonthlyIncome"].transform("median")
).round().astype(int)
df["DistanceFromHomeKm"] = df["DistanceFromHomeKm"].fillna(
    df["DistanceFromHomeKm"].median()
).round().astype(int)

# Derived analytical bands (matching Power BI HR dashboard dimensions)
df["AttritionFlag"] = (df["Attrition"] == "Yes").astype(int)
df["AgeGroup"] = pd.cut(
    df["Age"], bins=[17, 25, 35, 45, 55, 65],
    labels=["18-25", "26-35", "36-45", "46-55", "55+"]
)
df["SalarySlab"] = pd.cut(
    df["MonthlyIncome"], bins=[0, 4000, 8000, 12000, 25000],
    labels=["Under $4K", "$4K - 8K", "$8K - 12K", "$12K+"]
)
df["ExperienceBand"] = pd.cut(
    df["YearsAtCompany"], bins=[-1, 1, 3, 6, 10, 40],
    labels=["0-1 Yr", "2-3 Yrs", "4-6 Yrs", "7-10 Yrs", "10+ Yrs"]
)
df["OverTimeFlag"] = (df["OverTime"] == "Yes").astype(int)

# Save CSVs
emp_csv = os.path.join(SCRIPT_DIR, "hr_employee_attrition.csv")
df.to_csv(emp_csv, index=False)

role_dept_summary = df.groupby(["Department", "JobRole"]).agg(
    Headcount=("EmpID", "count"),
    AttritionCount=("AttritionFlag", "sum"),
    AttritionRatePct=("AttritionFlag", lambda s: round(s.mean() * 100, 2)),
    RetentionRatePct=("AttritionFlag", lambda s: round((1 - s.mean()) * 100, 2)),
    AvgMonthlyIncome=("MonthlyIncome", lambda s: round(s.mean(), 0)),
    AvgExperienceYrs=("TotalWorkingYears", lambda s: round(s.mean(), 1)),
    AvgTenureYrs=("YearsAtCompany", lambda s: round(s.mean(), 1)),
    AvgJobSatisfaction=("JobSatisfaction", lambda s: round(s.mean(), 2)),
    OverTimePct=("OverTimeFlag", lambda s: round(s.mean() * 100, 1)),
).reset_index().sort_values("AttritionRatePct", ascending=False)

summary_csv = os.path.join(SCRIPT_DIR, "department_role_summary.csv")
role_dept_summary.to_csv(summary_csv, index=False)

# ----------------------------------------------------------------------------
# 3. CORE HR KPIs & CORRELATION CALCULATIONS
# ----------------------------------------------------------------------------
total_emp      = len(df)
attr_count     = int(df["AttritionFlag"].sum())
active_emp     = total_emp - attr_count
attr_rate      = round(attr_count / total_emp * 100, 2)
retention_rate = round(100.0 - attr_rate, 2)
avg_salary     = int(round(df["MonthlyIncome"].mean()))
avg_age        = round(df["Age"].mean(), 1)
avg_tenure     = round(df["YearsAtCompany"].mean(), 1)
avg_exp        = round(df["TotalWorkingYears"].mean(), 1)
ot_attr_rate   = round(df[df["OverTime"] == "Yes"]["AttritionFlag"].mean() * 100, 1)
no_ot_attr     = round(df[df["OverTime"] == "No"]["AttritionFlag"].mean() * 100, 1)

corr_features = [
    "AttritionFlag", "OverTimeFlag", "MonthlyIncome", "Age",
    "TotalWorkingYears", "YearsAtCompany", "YearsSinceLastPromotion",
    "DistanceFromHomeKm", "JobSatisfaction", "EnvironmentSatisfaction",
    "WorkLifeBalance", "PercentSalaryHike"
]
corr_labels = [
    "Attrition", "OverTime", "Monthly Income", "Age",
    "Total Experience", "Years at Co.", "Yrs Since Promo",
    "Distance (km)", "Job Satisf.", "Env Satisf.",
    "Work-Life Bal.", "Salary Hike %"
]
corr_matrix = df[corr_features].corr()
corr_matrix.index = corr_labels
corr_matrix.columns = corr_labels
attr_corrs = corr_matrix["Attrition"].drop("Attrition").sort_values()

dept_summary = df.groupby("Department").agg(
    Headcount=("EmpID", "count"),
    AttrCount=("AttritionFlag", "sum"),
    AttrRate=("AttritionFlag", lambda s: round(s.mean() * 100, 2)),
    RetentionRate=("AttritionFlag", lambda s: round((1 - s.mean()) * 100, 2)),
    AvgSalary=("MonthlyIncome", lambda s: int(round(s.mean()))),
).reset_index().sort_values("Headcount", ascending=False)

print("=" * 78)
print("  HR ANALYTICS DASHBOARD — EXECUTIVE SUMMARY")
print("=" * 78)
print(f"  Missing values imputed : {missing_before} cells -> {int(df.isnull().sum().sum())} remaining")
print(f"  Total Employees        : {total_emp:,}  (Active: {active_emp:,} | Attrited: {attr_count:,})")
print(f"  Attrition Rate         : {attr_rate:.2f}%   |   Retention Rate : {retention_rate:.2f}%")
print(f"  Avg Monthly Salary     : ${avg_salary:,}   |   Avg Age        : {avg_age} yrs")
print(f"  Avg Total Experience   : {avg_exp} yrs    |   Avg Co. Tenure : {avg_tenure} yrs")
print(f"  OverTime Attrition     : {ot_attr_rate}% (vs {no_ot_attr}% without OverTime)")
print("-" * 78)
print("\n[Department Summary]")
print(dept_summary.to_string(index=False))
print("\n[Top Attrition Correlation Drivers]")
for factor, val in attr_corrs.items():
    print(f"  {factor:<18}: r = {val:+.3f}")
print("=" * 78)


# ============================================================================
# FIGURE 1 — HR EXECUTIVE OVERVIEW DASHBOARD (Power BI Layout)
# ============================================================================
fig1 = plt.figure(figsize=(20, 12), facecolor=BG_DARK)
fig1.text(0.04, 0.955, "HR ANALYTICS & EMPLOYEE ATTRITION DASHBOARD",
          color=TEXT_MAIN, fontsize=20, fontweight="bold")
fig1.text(0.04, 0.928, "Workforce Headcount, Attrition & Retention KPIs, Demographics, Salary Slabs & Department Breakdown",
          color=TEXT_SUB, fontsize=10.5)

kpis = [
    ("Total Employees",  f"{total_emp:,}",       f"{active_emp:,} Active Workforce", CYAN),
    ("Attrition Count",  f"{attr_count:,}",      f"OverTime Attr: {ot_attr_rate}%", ROSE),
    ("Attrition Rate",   f"{attr_rate:.1f}%",    "Industry Target < 15.0%", AMBER),
    ("Retention Rate",   f"{retention_rate:.1f}%", f"Avg Tenure: {avg_tenure} Yrs", GREEN),
    ("Avg Monthly Pay",  f"${avg_salary:,}",     f"Median: ${int(df['MonthlyIncome'].median()):,}", VIOLET),
    ("Avg Experience",   f"{avg_exp} Yrs",       f"Avg Age: {avg_age} Yrs", TEAL),
]
card_w, gap = 0.146, 0.0088
for i, (lbl, val, sub, clr) in enumerate(kpis):
    add_kpi_card(fig1, [0.04 + i * (card_w + gap), 0.79, card_w, 0.115], lbl, val, sub, clr)

gs1 = gridspec.GridSpec(2, 3, figure=fig1, left=0.055, right=0.965, top=0.74, bottom=0.07,
                        hspace=0.38, wspace=0.26)

# 1A: Attrition Count & Rate by Department
ax1a = fig1.add_subplot(gs1[0, 0])
style_ax(ax1a, "Attrition vs Retention by Department", "Department", "Employee Count", grid_axis="y")
xd = np.arange(len(dept_summary))
short_dept = [d.replace("Research & Development", "R & D").replace("Human Resources", "HR") for d in dept_summary["Department"]]
kept = dept_summary["Headcount"] - dept_summary["AttrCount"]
ax1a.bar(xd, kept, width=0.48, color=CYAN, label="Retained")
ax1a.bar(xd, dept_summary["AttrCount"], width=0.48, bottom=kept, color=ROSE, label="Attrited")
ax1a.set_xticks(xd)
ax1a.set_xticklabels(short_dept)
for i, row in enumerate(dept_summary.itertuples()):
    ax1a.text(i, row.Headcount + 18, f"{row.AttrRate:.1f}% Attr",
              ha="center", color=ROSE, fontsize=8.5, fontweight="bold")
ax1a.set_ylim(0, dept_summary["Headcount"].max() * 1.15)
ax1a.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5)

# 1B: Attrition by Age Group
ax1b = fig1.add_subplot(gs1[0, 1])
style_ax(ax1b, "Attrition Count & Rate by Age Group", "Age Group", "Attrited Employees", grid_axis="y")
age_grp = df.groupby("AgeGroup", observed=False).agg(
    Total=("EmpID", "count"), Attr=("AttritionFlag", "sum"),
    Rate=("AttritionFlag", lambda s: s.mean() * 100)
).reset_index()
xa = np.arange(len(age_grp))
ax1b.bar(xa, age_grp["Attr"], width=0.52, color=VIOLET, alpha=0.88, label="Attrition Count")
ax1b.set_xticks(xa)
ax1b.set_xticklabels(age_grp["AgeGroup"].astype(str))
ax1b_t = ax1b.twinx()
ax1b_t.spines["top"].set_visible(False)
ax1b_t.spines["right"].set_color(BORDER)
ax1b_t.plot(xa, age_grp["Rate"], color=AMBER, marker="o", linewidth=2.3, label="Attrition Rate (%)")
ax1b_t.set_ylabel("Attrition Rate (%)", color=AMBER, fontsize=9)
ax1b_t.tick_params(colors=AMBER, labelsize=8.5)
ax1b_t.set_ylim(0, age_grp["Rate"].max() * 1.28)
for i, r_val in enumerate(age_grp["Rate"]):
    ax1b_t.text(i, r_val + 1.4, f"{r_val:.1f}%", ha="center", color=AMBER, fontsize=8.3, fontweight="bold")

# 1C: Attrition by Education Field (Donut)
ax1c = fig1.add_subplot(gs1[0, 2])
ax1c.set_facecolor(BG_CARD)
edu_attr = df[df["Attrition"] == "Yes"]["EducationField"].value_counts()
wedges_e, _, _ = ax1c.pie(
    edu_attr.values,
    labels=None,
    autopct=lambda p: f"{p:.1f}%" if p >= 7 else "",
    startangle=135,
    colors=PALETTE[:len(edu_attr)],
    pctdistance=0.76,
    wedgeprops=dict(width=0.45, edgecolor=BG_CARD, linewidth=2),
    textprops=dict(color=TEXT_MAIN, fontsize=8.3, fontweight="bold"),
)
ax1c.text(0, 0.06, f"{attr_count}", ha="center", va="center", color=TEXT_MAIN, fontsize=16, fontweight="bold")
ax1c.text(0, -0.14, "Leavers", ha="center", va="center", color=TEXT_SUB, fontsize=8.5)
ax1c.set_title("Attrition Share by Education Field", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax1c.legend(wedges_e, [f"{k} ({v})" for k, v in edu_attr.items()],
            facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN,
            fontsize=7.8, loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=2)

# 1D: Attrition Rate by Salary Slab (Horizontal Bar)
ax1d = fig1.add_subplot(gs1[1, 0])
style_ax(ax1d, "Attrition Rate by Monthly Salary Slab", "Attrition Rate (%)", "", grid_axis="x")
sal_grp = df.groupby("SalarySlab", observed=False).agg(
    Total=("EmpID", "count"), Attr=("AttritionFlag", "sum"),
    Rate=("AttritionFlag", lambda s: s.mean() * 100)
).reset_index()
sal_clrs = [ROSE if r > 22 else (AMBER if r > 14 else GREEN) for r in sal_grp["Rate"]]
bars_1d = ax1d.barh(sal_grp["SalarySlab"].astype(str), sal_grp["Rate"], color=sal_clrs, height=0.52)
ax1d.set_xlim(0, sal_grp["Rate"].max() * 1.28)
for b, cnt in zip(bars_1d, sal_grp["Attr"]):
    ax1d.text(b.get_width() + 0.7, b.get_y() + b.get_height()/2,
              f"{b.get_width():.1f}% ({cnt} emp)", va="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

# 1E: Gender & Marital Status Attrition Rate
ax1e = fig1.add_subplot(gs1[1, 1])
style_ax(ax1e, "Attrition Rate by Marital Status & Gender", "Marital Status", "Attrition Rate (%)", grid_axis="y")
gm_piv = df.pivot_table(values="AttritionFlag", index="MaritalStatus", columns="Gender", aggfunc="mean") * 100
gm_piv = gm_piv.reindex(["Single", "Married", "Divorced"])
xgm = np.arange(len(gm_piv))
b_m = ax1e.bar(xgm - 0.17, gm_piv["Male"], width=0.33, color=CYAN, label="Male")
b_f = ax1e.bar(xgm + 0.17, gm_piv["Female"], width=0.33, color=ROSE, label="Female")
ax1e.set_xticks(xgm)
ax1e.set_xticklabels(gm_piv.index)
ax1e.set_ylim(0, gm_piv.values.max() * 1.25)
for bar_set in [b_m, b_f]:
    for b in bar_set:
        ax1e.text(b.get_x() + b.get_width()/2, b.get_height() + 0.6,
                  f"{b.get_height():.1f}%", ha="center", color=TEXT_MAIN, fontsize=8, fontweight="bold")
ax1e.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5)

# 1F: OverTime Impact Comparison
ax1f = fig1.add_subplot(gs1[1, 2])
style_ax(ax1f, "OverTime Impact on Employee Attrition", "OverTime Status", "Attrition Rate (%)", grid_axis="y")
ot_grp = df.groupby("OverTime").agg(
    Total=("EmpID", "count"), Attr=("AttritionFlag", "sum"),
    Rate=("AttritionFlag", lambda s: s.mean() * 100)
).reindex(["Yes", "No"]).reset_index()
b_ot = ax1f.bar(["OverTime: YES", "OverTime: NO"], ot_grp["Rate"], color=[ROSE, GREEN], width=0.46)
ax1f.set_ylim(0, ot_grp["Rate"].max() * 1.25)
for b, row in zip(b_ot, ot_grp.itertuples()):
    ax1f.text(b.get_x() + b.get_width()/2, b.get_height() + 0.9,
              f"{row.Rate:.1f}%\n({row.Attr}/{row.Total})",
              ha="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

fig1_path = os.path.join(SCRIPT_DIR, "fig1_hr_executive_dashboard.png")
plt.savefig(fig1_path, dpi=160, facecolor=BG_DARK)
plt.close(fig1)
print(f"[Saved] {fig1_path}")


# ============================================================================
# FIGURE 2 — PATTERNS IN EMPLOYEE ATTRITION (SALARY, TENURE & WORKLOAD)
# ============================================================================
fig2 = plt.figure(figsize=(20, 11.5), facecolor=BG_DARK)
fig2.text(0.04, 0.95, "EMPLOYEE ATTRITION PATTERNS — SALARY, TENURE & WORKLOAD",
          color=TEXT_MAIN, fontsize=19, fontweight="bold")
fig2.text(0.04, 0.923, "Tenure Lifecycle Curve, Compensation vs Experience, Business Travel, Distance & Promotion Stagnation",
          color=TEXT_SUB, fontsize=10.5)

gs2 = gridspec.GridSpec(2, 3, figure=fig2, left=0.06, right=0.965, top=0.87, bottom=0.08,
                        hspace=0.38, wspace=0.26)

# 2A: Attrition Lifecycle Curve Across Company Tenure Bands
ax2a = fig2.add_subplot(gs2[0, 0])
style_ax(ax2a, "Attrition Lifecycle by Company Tenure", "Company Tenure Band", "Attrition Rate (%)", grid_axis="y")
exp_grp = df.groupby("ExperienceBand", observed=False).agg(
    Total=("EmpID", "count"), Attr=("AttritionFlag", "sum"),
    Rate=("AttritionFlag", lambda s: s.mean() * 100)
).reset_index()
xe = np.arange(len(exp_grp))
ax2a.fill_between(xe, exp_grp["Rate"], color=ROSE, alpha=0.18)
ax2a.plot(xe, exp_grp["Rate"], color=ROSE, marker="o", markersize=7, linewidth=2.5)
ax2a.set_xticks(xe)
ax2a.set_xticklabels(exp_grp["ExperienceBand"].astype(str))
ax2a.set_ylim(0, exp_grp["Rate"].max() * 1.25)
for i, r_val in enumerate(exp_grp["Rate"]):
    ax2a.text(i, r_val + 1.2, f"{r_val:.1f}%", ha="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

# 2B: Monthly Salary vs Total Working Years (Scatter by Attrition)
ax2b = fig2.add_subplot(gs2[0, 1:])
style_ax(ax2b, "Monthly Salary vs Total Experience (Retained vs Attrited Employees)",
         "Total Working Experience (Years)", "Monthly Salary (USD)")
stayed = df[df["Attrition"] == "No"]
left   = df[df["Attrition"] == "Yes"]
ax2b.scatter(stayed["TotalWorkingYears"], stayed["MonthlyIncome"],
             color=CYAN, alpha=0.38, s=26, label=f"Retained ({len(stayed):,})")
ax2b.scatter(left["TotalWorkingYears"], left["MonthlyIncome"],
             color=ROSE, alpha=0.82, s=36, edgecolors=TEXT_MAIN, linewidth=0.4,
             label=f"Attrited ({len(left):,})")
ax2b.axhline(4000, color=AMBER, linestyle="--", linewidth=1.4, label="$4,000 High-Risk Pay Threshold")
ax2b.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.8, loc="upper left")

# 2C: Business Travel Frequency vs Attrition Rate
ax2c = fig2.add_subplot(gs2[1, 0])
style_ax(ax2c, "Attrition Rate by Business Travel", "Travel Frequency", "Attrition Rate (%)", grid_axis="y")
tr_grp = df.groupby("BusinessTravel").agg(
    Total=("EmpID", "count"), Rate=("AttritionFlag", lambda s: s.mean() * 100)
).reindex(["Travel_Frequently", "Travel_Rarely", "Non-Travel"]).reset_index()
tr_lbls = ["Frequent Travel", "Rare Travel", "No Travel"]
b_tr = ax2c.bar(tr_lbls, tr_grp["Rate"], color=[ROSE, AMBER, GREEN], width=0.5)
ax2c.set_ylim(0, tr_grp["Rate"].max() * 1.25)
for b in b_tr:
    ax2c.text(b.get_x() + b.get_width()/2, b.get_height() + 0.8,
              f"{b.get_height():.1f}%", ha="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

# 2D: Distance From Home Commute Band vs Attrition
ax2d = fig2.add_subplot(gs2[1, 1])
style_ax(ax2d, "Commute Distance Impact on Attrition", "Distance From Home", "Attrition Rate (%)", grid_axis="y")
df["DistBand"] = pd.cut(df["DistanceFromHomeKm"], bins=[0, 5, 10, 18, 35],
                        labels=["1-5 km", "6-10 km", "11-18 km", "19+ km"])
dist_grp = df.groupby("DistBand", observed=False)["AttritionFlag"].mean() * 100
b_ds = ax2d.bar(dist_grp.index.astype(str), dist_grp.values, color=[GREEN, CYAN, AMBER, ROSE], width=0.52)
ax2d.set_ylim(0, dist_grp.max() * 1.25)
for b in b_ds:
    ax2d.text(b.get_x() + b.get_width()/2, b.get_height() + 0.7,
              f"{b.get_height():.1f}%", ha="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

# 2E: Promotion Stagnation (Years Since Last Promotion)
ax2e = fig2.add_subplot(gs2[1, 2])
style_ax(ax2e, "Promotion Lag vs Attrition Rate", "Years Since Last Promotion", "Attrition Rate (%)", grid_axis="y")
df["PromoBand"] = pd.cut(df["YearsSinceLastPromotion"], bins=[-1, 1, 3, 6, 35],
                         labels=["0-1 Yr", "2-3 Yrs", "4-6 Yrs", "7+ Yrs"])
pr_grp = df.groupby("PromoBand", observed=False)["AttritionFlag"].mean() * 100
ax2e.plot(pr_grp.index.astype(str), pr_grp.values, color=AMBER, marker="D", markersize=7, linewidth=2.4)
ax2e.fill_between(range(len(pr_grp)), pr_grp.values, color=AMBER, alpha=0.16)
ax2e.set_ylim(0, pr_grp.max() * 1.25)
for i, v in enumerate(pr_grp.values):
    ax2e.text(i, v + 0.9, f"{v:.1f}%", ha="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

fig2_path = os.path.join(SCRIPT_DIR, "fig2_attrition_patterns_experience.png")
plt.savefig(fig2_path, dpi=160, facecolor=BG_DARK)
plt.close(fig2)
print(f"[Saved] {fig2_path}")


# ============================================================================
# FIGURE 3 — CORRELATION ANALYSIS & KEY FACTORS DRIVING ATTRITION
# ============================================================================
fig3 = plt.figure(figsize=(20, 11.5), facecolor=BG_DARK)
fig3.text(0.04, 0.95, "CORRELATION ANALYSIS & KEY ATTRITION DRIVERS",
          color=TEXT_MAIN, fontsize=19, fontweight="bold")
fig3.text(0.04, 0.923, "Multivariate HR Feature Correlation Matrix, Ranked Risk vs Retention Factors & Satisfaction Diagnostics",
          color=TEXT_SUB, fontsize=10.5)

gs3 = gridspec.GridSpec(2, 3, figure=fig3, left=0.075, right=0.965, top=0.87, bottom=0.09,
                        hspace=0.40, wspace=0.28)

# 3A: Correlation Heatmap (spans top-left 2 cols)
ax3a = fig3.add_subplot(gs3[0, :2])
sns.heatmap(
    corr_matrix, ax=ax3a, cmap="RdBu_r", vmin=-0.6, vmax=0.6, center=0,
    annot=True, fmt=".2f", annot_kws={"size": 8, "weight": "bold"},
    linewidths=0.6, linecolor=BG_DARK, cbar_kws={"shrink": 0.85}
)
ax3a.set_title("HR Feature Correlation Matrix (Pearson r)", color=TEXT_MAIN,
               fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax3a.tick_params(colors=TEXT_SUB, labelsize=8)
plt.setp(ax3a.get_xticklabels(), rotation=22, ha="right")

# 3B: Ranked Key Factors Correlated with Attrition
ax3b = fig3.add_subplot(gs3[0, 2])
style_ax(ax3b, "Key Factors Ranked by Attrition Correlation", "Correlation with Attrition (r)", "", grid_axis="x")
drv_colors = [ROSE if v > 0 else GREEN for v in attr_corrs.values]
bars_3b = ax3b.barh(attr_corrs.index, attr_corrs.values, color=drv_colors, height=0.60)
ax3b.axvline(0, color=TEXT_SUB, linewidth=1.1)
ax3b.set_xlim(attr_corrs.min() * 1.35, attr_corrs.max() * 1.32)
for b, val in zip(bars_3b, attr_corrs.values):
    offset = 0.012 if val >= 0 else -0.012
    align = "left" if val >= 0 else "right"
    ax3b.text(val + offset, b.get_y() + b.get_height()/2,
              f"{val:+.2f}", va="center", ha=align, color=TEXT_MAIN, fontsize=8, fontweight="bold")

# 3C: Job Satisfaction x Work-Life Balance Attrition Heatmap
ax3c = fig3.add_subplot(gs3[1, 0])
sat_wlb = df.pivot_table(values="AttritionFlag", index="JobSatisfaction",
                         columns="WorkLifeBalance", aggfunc="mean") * 100
sat_wlb.index = ["1-Low", "2-Med", "3-High", "4-V.High"]
sat_wlb.columns = ["1-Bad", "2-Fair", "3-Good", "4-Best"]
sns.heatmap(
    sat_wlb, ax=ax3c, cmap="YlOrRd", annot=True, fmt=".1f",
    annot_kws={"size": 9.5, "weight": "bold"}, linewidths=1, linecolor=BG_DARK,
    cbar_kws={"label": "Attrition %", "shrink": 0.82}
)
ax3c.set_title("Attrition % (Job Satisf. x Work-Life)", color=TEXT_MAIN,
               fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax3c.set_xlabel("Work-Life Balance", color=TEXT_SUB, fontsize=9.5)
ax3c.set_ylabel("Job Satisfaction", color=TEXT_SUB, fontsize=9.5)
ax3c.tick_params(colors=TEXT_SUB, labelsize=8.5)

# 3D: Monthly Income Distribution by Department & Attrition (BoxPlot)
ax3d = fig3.add_subplot(gs3[1, 1])
style_ax(ax3d, "Salary Spread: Retained vs Attrited by Dept", "Department", "Monthly Income (USD)", grid_axis="y")
positions, box_vals, box_clrs, tick_pos = [], [], [], []
for idx_d, d_name in enumerate(dept_names):
    pos_keep = idx_d * 2.5 + 1
    pos_left = idx_d * 2.5 + 1.75
    positions.extend([pos_keep, pos_left])
    box_vals.append(df[(df["Department"] == d_name) & (df["Attrition"] == "No")]["MonthlyIncome"].values)
    box_vals.append(df[(df["Department"] == d_name) & (df["Attrition"] == "Yes")]["MonthlyIncome"].values)
    box_clrs.extend([CYAN, ROSE])
    tick_pos.append(idx_d * 2.5 + 1.375)
bp3 = ax3d.boxplot(
    box_vals, positions=positions, widths=0.55, patch_artist=True,
    medianprops=dict(color=AMBER, linewidth=2),
    whiskerprops=dict(color=TEXT_SUB), capprops=dict(color=TEXT_SUB),
    flierprops=dict(marker="o", markersize=2.5, markerfacecolor=TEXT_SUB, alpha=0.4)
)
for patch, c in zip(bp3["boxes"], box_clrs):
    patch.set_facecolor(c)
    patch.set_alpha(0.75)
ax3d.set_xticks(tick_pos)
ax3d.set_xticklabels(["R & D", "Sales", "HR"])
ax3d.plot([], [], color=CYAN, linewidth=6, label="Retained")
ax3d.plot([], [], color=ROSE, linewidth=6, label="Attrited")
ax3d.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5)

# 3E: Environment Satisfaction Impact
ax3e = fig3.add_subplot(gs3[1, 2])
style_ax(ax3e, "Attrition Rate by Environment Satisfaction", "Environment Rating", "Attrition Rate (%)", grid_axis="y")
env_grp = df.groupby("EnvironmentSatisfaction")["AttritionFlag"].mean() * 100
env_lbls = ["1 - Low", "2 - Medium", "3 - High", "4 - Very High"]
b_ev = ax3e.bar(env_lbls, env_grp.values, color=[ROSE, AMBER, CYAN, GREEN], width=0.52)
ax3e.set_ylim(0, env_grp.max() * 1.25)
for b in b_ev:
    ax3e.text(b.get_x() + b.get_width()/2, b.get_height() + 0.8,
              f"{b.get_height():.1f}%", ha="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

fig3_path = os.path.join(SCRIPT_DIR, "fig3_correlation_key_factors.png")
plt.savefig(fig3_path, dpi=160, facecolor=BG_DARK)
plt.close(fig3)
print(f"[Saved] {fig3_path}")


# ============================================================================
# FIGURE 4 — DEPARTMENT & JOB ROLE COMPARISON + HR DECISION PLAYBOOK
# ============================================================================
fig4 = plt.figure(figsize=(20, 11.5), facecolor=BG_DARK)
fig4.text(0.04, 0.95, "DEPARTMENT & JOB ROLE ATTRITION BENCHMARKS & HR PLAYBOOK",
          color=TEXT_MAIN, fontsize=19, fontweight="bold")
fig4.text(0.04, 0.923, "Role-Level Attrition Risk, Compensation vs Turnover Quadrant, High-Risk Segments & Retention Strategy",
          color=TEXT_SUB, fontsize=10.5)

gs4 = gridspec.GridSpec(2, 3, figure=fig4, left=0.135, right=0.965, top=0.87, bottom=0.08,
                        hspace=0.38, wspace=0.28)

role_agg = df.groupby("JobRole").agg(
    Headcount=("EmpID", "count"),
    AttrCount=("AttritionFlag", "sum"),
    AttrRate=("AttritionFlag", lambda s: s.mean() * 100),
    RetentionRate=("AttritionFlag", lambda s: (1 - s.mean()) * 100),
    AvgIncome=("MonthlyIncome", "mean"),
    OverTimePct=("OverTimeFlag", lambda s: s.mean() * 100),
).reset_index().sort_values("AttrRate", ascending=True)

# 4A: Job Role Attrition Rate Ranking
ax4a = fig4.add_subplot(gs4[0, 0])
style_ax(ax4a, "Attrition Rate by Job Role", "Attrition Rate (%)", "", grid_axis="x")
r_clrs = [ROSE if r >= 22 else (AMBER if r >= 14 else GREEN) for r in role_agg["AttrRate"]]
b_4a = ax4a.barh(role_agg["JobRole"], role_agg["AttrRate"], color=r_clrs, height=0.58)
ax4a.axvline(attr_rate, color=CYAN, linestyle="--", linewidth=1.5, label=f"Company Avg ({attr_rate:.1f}%)")
ax4a.set_xlim(0, role_agg["AttrRate"].max() * 1.28)
for b, cnt in zip(b_4a, role_agg["AttrCount"]):
    ax4a.text(b.get_width() + 0.7, b.get_y() + b.get_height()/2,
              f"{b.get_width():.1f}% ({cnt})", va="center", color=TEXT_MAIN, fontsize=8.2, fontweight="bold")
ax4a.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8, loc="lower right")

# 4B: Role Quadrant — Avg Monthly Salary vs Attrition Rate (Bubble = Headcount)
ax4b = fig4.add_subplot(gs4[0, 1:])
style_ax(ax4b, "Job Role Risk Matrix: Avg Monthly Salary vs Attrition Rate (Bubble = Headcount)",
         "Average Monthly Salary (USD)", "Attrition Rate (%)")
for i, r in role_agg.iterrows():
    clr = ROSE if r["AttrRate"] >= 22 else (AMBER if r["AttrRate"] >= 14 else GREEN)
    ax4b.scatter(r["AvgIncome"], r["AttrRate"], s=max(110, r["Headcount"] * 1.6),
                 color=clr, alpha=0.85, edgecolors=TEXT_MAIN, linewidth=1.2, zorder=4)
    if r["JobRole"] == "Manufacturing Director":
        x_off, y_off = 10, -11
    elif r["JobRole"] == "Research Director":
        x_off, y_off = -95, 10
    elif r["JobRole"] == "Manager":
        x_off, y_off = -45, 11
    else:
        x_off, y_off = 10, 7
    ax4b.annotate(r["JobRole"], (r["AvgIncome"], r["AttrRate"]),
                  xytext=(x_off, y_off), textcoords="offset points",
                  color=TEXT_MAIN, fontsize=8.4, fontweight="bold")
ax4b.axvline(avg_salary, color=BORDER, linestyle="--", linewidth=1.4)
ax4b.axhline(attr_rate, color=BORDER, linestyle="--", linewidth=1.4)
ax4b.set_xlim(2000, role_agg["AvgIncome"].max() * 1.18)
ax4b.set_ylim(-2.5, role_agg["AttrRate"].max() * 1.22)
ax4b.text(2400, role_agg["AttrRate"].max() * 1.13, "CRITICAL RETENTION RISK (Low Pay / High Turnover)",
          color=ROSE, fontsize=8.5, fontweight="bold")
ax4b.text(role_agg["AvgIncome"].max() * 1.15, 11.5, "STABLE SENIOR LEADERSHIP (High Pay / High Retention)",
          ha="right", color=GREEN, fontsize=8.5, fontweight="bold")

# 4C: Headcount & Retention Rate across Department x Top Roles
ax4c = fig4.add_subplot(gs4[1, :2])
style_ax(ax4c, "Retention Rate vs Attrition Rate Across All Job Roles", "Job Role", "Percentage (%)", grid_axis="y")
role_desc = role_agg.sort_values("AttrRate", ascending=False)
xr = np.arange(len(role_desc))
ax4c.bar(xr, role_desc["RetentionRate"], width=0.52, color=TEAL, alpha=0.85, label="Retention Rate (%)")
ax4c.bar(xr, role_desc["AttrRate"], width=0.52, bottom=role_desc["RetentionRate"], color=ROSE, alpha=0.9, label="Attrition Rate (%)")
ax4c.set_xticks(xr)
ax4c.set_xticklabels(role_desc["JobRole"], rotation=20, ha="right")
ax4c.set_ylim(0, 112)
for i, r in enumerate(role_desc.itertuples()):
    ax4c.text(i, r.RetentionRate / 2, f"{r.RetentionRate:.0f}%",
              ha="center", va="center", color=TEXT_MAIN, fontsize=8, fontweight="bold")
ax4c.legend(facecolor=BG_ACCENT, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8.5, loc="upper right")

# 4D: HR Executive Decision-Making Recommendations Panel
ax4d = fig4.add_subplot(gs4[1, 2])
ax4d.set_facecolor(BG_CARD)
ax4d.set_xticks([])
ax4d.set_yticks([])
for sp in ax4d.spines.values():
    sp.set_visible(True)
    sp.set_color(BORDER)
ax4d.set_title("HR Decision-Making Playbook", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)

playbook_lines = [
    ("KEY WORKFORCE FINDINGS", CYAN, True),
    (f"• Overall Attrition is {attr_rate:.1f}% ({attr_count} leavers); Retention", TEXT_MAIN, False),
    (f"  stands at {retention_rate:.1f}% across {total_emp:,} employees.", TEXT_SUB, False),
    (f"• OverTime is the #1 driver (r = {attr_corrs['OverTime']:+.2f}): employees", ROSE, False),
    (f"  working OverTime leave at {ot_attr_rate}% vs {no_ot_attr}%.", TEXT_SUB, False),
    ("• Sales Reps & Lab Technicians face highest", TEXT_MAIN, False),
    ("  turnover, concentrated in <$4K & 0-3 yr bands.", TEXT_SUB, False),
    ("", TEXT_MAIN, False),
    ("HR RETENTION ACTION PLAN", GREEN, True),
    ("1. Cap chronic OverTime & rebalance workloads in", TEXT_MAIN, False),
    ("   Sales & Lab teams with comp-off / shift rotation.", TEXT_SUB, False),
    ("2. Benchmark entry-level (<$4K) bands & introduce", TEXT_MAIN, False),
    ("   18-month milestone retention bonuses.", TEXT_SUB, False),
    ("3. Launch 90-day & 1-year stay interviews for", TEXT_MAIN, False),
    ("   early-tenure hires (0-3 yrs peak churn window).", TEXT_SUB, False),
    ("4. Offer hybrid/flexible days for >15km commuters", TEXT_MAIN, False),
    ("   & fast-track reviews after 3+ yrs without promo.", TEXT_SUB, False),
]

y_cur = 0.94
for txt, clr, is_hdr in playbook_lines:
    if txt == "":
        y_cur -= 0.025
        continue
    ax4d.text(0.04, y_cur, txt, transform=ax4d.transAxes,
              color=clr, fontsize=9.1 if is_hdr else 8.3,
              fontweight="bold" if is_hdr else "normal", va="top")
    y_cur -= 0.055 if is_hdr else 0.049

fig4_path = os.path.join(SCRIPT_DIR, "fig4_department_role_insights.png")
plt.savefig(fig4_path, dpi=160, facecolor=BG_DARK)
plt.close(fig4)
print(f"[Saved] {fig4_path}")


# ============================================================================
# 4. EXPORT INTERACTIVE POWER BI-STYLE HTML HR DASHBOARD (hr_dashboard.html)
# ============================================================================
emp_records = df[[
    "Department", "JobRole", "Gender", "MaritalStatus", "OverTime",
    "AgeGroup", "SalarySlab", "ExperienceBand", "EducationField",
    "Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany",
    "JobSatisfaction", "WorkLifeBalance", "AttritionFlag"
]].copy()
for c in ["AgeGroup", "SalarySlab", "ExperienceBand"]:
    emp_records[c] = emp_records[c].astype(str)

corr_json = [
    {"factor": k, "r": round(float(v), 3)}
    for k, v in attr_corrs.iloc[::-1].items()
]

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HR Analytics Dashboard — Employee Attrition & Retention</title>
<style>
  :root {{
    --bg: #0b0f19;
    --card: #131a2a;
    --card-alt: #192236;
    --border: #26324d;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --violet: #8b5cf6;
    --teal: #14b8a6;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: 24px 30px 48px;
    line-height: 1.5;
  }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; padding-bottom: 20px; border-bottom: 1px solid var(--border); margin-bottom: 22px;
  }}
  header h1 {{ font-size: 1.55rem; letter-spacing: 0.3px; }}
  header p {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .filters {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }}
  .filter-group {{ display: flex; flex-direction: column; gap: 4px; }}
  .filter-group label {{ font-size: 0.72rem; text-transform: uppercase; color: var(--muted); font-weight: 700; letter-spacing: 0.6px; }}
  select {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 14px; font-size: 0.88rem; cursor: pointer; outline: none;
  }}
  select:focus {{ border-color: var(--cyan); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; position: relative; overflow: hidden;
  }}
  .kpi-card::before {{
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: var(--bar-clr, var(--cyan));
  }}
  .kpi-label {{ font-size: 0.75rem; text-transform: uppercase; color: var(--muted); font-weight: 700; letter-spacing: 0.6px; }}
  .kpi-val {{ font-size: 1.65rem; font-weight: 800; margin: 6px 0 4px; }}
  .kpi-sub {{ font-size: 0.8rem; color: var(--bar-clr, var(--cyan)); font-weight: 600; }}
  .grid-3 {{ display: grid; grid-template-columns: 1.15fr 1fr 1fr; gap: 18px; margin-bottom: 18px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; margin-bottom: 18px; }}
  @media (max-width: 1050px) {{ .grid-3, .grid-2 {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
  }}
  .panel h2 {{
    font-size: 1.02rem; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center;
  }}
  .panel h2 span {{ font-size: 0.78rem; color: var(--muted); font-weight: 500; }}
  canvas {{ width: 100%; height: 245px; display: block; }}
  .bar-list {{ display: flex; flex-direction: column; gap: 11px; margin-top: 4px; }}
  .bar-row {{ display: flex; flex-direction: column; gap: 4px; }}
  .bar-meta {{ display: flex; justify-content: space-between; font-size: 0.83rem; }}
  .bar-track {{ background: var(--card-alt); height: 9px; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; transition: width 0.35s ease; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.5px; cursor: pointer; user-select: none; }}
  th:hover {{ color: var(--cyan); }}
  tr:hover td {{ background: rgba(56, 189, 248, 0.05); }}
  .badge {{ padding: 3px 9px; border-radius: 99px; font-size: 0.73rem; font-weight: 700; display: inline-block; }}
  .b-high {{ background: rgba(244,63,94,0.16); color: #fb7185; }}
  .b-mod  {{ background: rgba(245,158,11,0.16); color: #fbbf24; }}
  .b-low  {{ background: rgba(16,185,129,0.16); color: #34d399; }}
  .insights-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 680px) {{ .insights-grid {{ grid-template-columns: 1fr; }} }}
  .insight-card {{
    background: var(--card-alt); border-left: 3px solid var(--cyan);
    padding: 12px 14px; border-radius: 8px;
  }}
  .insight-card h4 {{ font-size: 0.87rem; margin-bottom: 4px; }}
  .insight-card p {{ font-size: 0.8rem; color: var(--muted); }}
</style>
</head>
<body>

<header>
  <div>
    <h1>HR Analytics Dashboard &mdash; Employee Attrition &amp; Retention</h1>
    <p>Power BI-Style Interactive Decision Suite &bull; Salary, Experience, Correlation Drivers &amp; Role Benchmarks</p>
  </div>
  <div class="filters">
    <div class="filter-group">
      <label for="deptFilter">Department</label>
      <select id="deptFilter">
        <option value="ALL">All Departments</option>
        <option value="Research & Development">Research &amp; Development</option>
        <option value="Sales">Sales</option>
        <option value="Human Resources">Human Resources</option>
      </select>
    </div>
    <div class="filter-group">
      <label for="genderFilter">Gender</label>
      <select id="genderFilter">
        <option value="ALL">All Genders</option>
        <option value="Male">Male</option>
        <option value="Female">Female</option>
      </select>
    </div>
    <div class="filter-group">
      <label for="otFilter">OverTime</label>
      <select id="otFilter">
        <option value="ALL">All OverTime</option>
        <option value="Yes">OverTime: Yes</option>
        <option value="No">OverTime: No</option>
      </select>
    </div>
  </div>
</header>

<section class="kpi-grid" id="kpiGrid"></section>

<section class="grid-3">
  <div class="panel">
    <h2>Attrition by Age &amp; Tenure Band <span id="sliceTag">All Workforce</span></h2>
    <canvas id="ageCanvas"></canvas>
  </div>
  <div class="panel">
    <h2>Attrition by Salary Slab <span>Turnover % &amp; Leavers</span></h2>
    <div class="bar-list" id="salaryBars"></div>
  </div>
  <div class="panel">
    <h2>Attrition by Company Tenure <span>Early-Career Risk Window</span></h2>
    <div class="bar-list" id="tenureBars"></div>
  </div>
</section>

<section class="grid-2">
  <div class="panel">
    <h2>Correlation Analysis: Key Attrition Drivers <span>Pearson r across Workforce</span></h2>
    <div class="bar-list" id="corrBars"></div>
  </div>
  <div class="panel">
    <h2>HR Executive Decision Playbook <span>Actionable Retention Levers</span></h2>
    <div class="insights-grid">
      <div class="insight-card" style="border-left-color:#f43f5e">
        <h4>1. Curb Chronic OverTime Burnout</h4>
        <p>Employees working OverTime experience ~3x higher attrition. Rebalance Sales &amp; Lab shifts and introduce comp-off policies.</p>
      </div>
      <div class="insight-card" style="border-left-color:#f59e0b">
        <h4>2. Re-benchmark Under-$4K Pay Bands</h4>
        <p>The Up-to-$4K slab carries the steepest turnover. Target market-aligned base adjustments for high-performing junior staff.</p>
      </div>
      <div class="insight-card" style="border-left-color:#38bdf8">
        <h4>3. Protect the 0&ndash;3 Year Onboarding Window</h4>
        <p>Attrition peaks in years 0&ndash;3. Establish structured 90-day check-ins, buddy mentorship, and clear 18-month career pathways.</p>
      </div>
      <div class="insight-card" style="border-left-color:#10b981">
        <h4>4. Hybrid Flexibility &amp; Promotion Velocity</h4>
        <p>Long commutes (&gt;18 km) and 4+ year promotion gaps elevate exit risk. Enable hybrid work days and mid-level career ladders.</p>
      </div>
    </div>
  </div>
</section>

<section class="panel">
  <h2>Department &amp; Job Role Attrition Comparison <span>Click any column header to sort</span></h2>
  <div style="overflow-x:auto;">
    <table id="roleTable">
      <thead>
        <tr>
          <th data-col="JobRole">Job Role</th>
          <th data-col="Department">Department</th>
          <th data-col="headcount">Headcount</th>
          <th data-col="attrited">Attrited</th>
          <th data-col="attrRate">Attrition Rate</th>
          <th data-col="retRate">Retention Rate</th>
          <th data-col="avgSal">Avg Salary</th>
          <th data-col="avgExp">Avg Experience</th>
          <th data-col="otPct">OverTime %</th>
          <th data-col="attrRate">Risk Tier</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
</section>

<script>
const EMP = {json.dumps(emp_records.to_dict(orient="records"))};
const CORRS = {json.dumps(corr_json)};

let sortCol = "attrRate";
let sortAsc = false;
let currentRoles = [];

function fmt(n) {{ return Math.round(n).toLocaleString(); }}

function refresh() {{
  const dept = document.getElementById("deptFilter").value;
  const gen  = document.getElementById("genderFilter").value;
  const ot   = document.getElementById("otFilter").value;

  document.getElementById("sliceTag").textContent =
    (dept === "ALL" ? "All Depts" : dept) + " • " +
    (gen === "ALL" ? "All Genders" : gen) + " • " +
    (ot === "ALL" ? "All OT" : "OT: " + ot);

  const sub = EMP.filter(r =>
    (dept === "ALL" || r.Department === dept) &&
    (gen === "ALL" || r.Gender === gen) &&
    (ot === "ALL" || r.OverTime === ot)
  );

  const n = sub.length;
  const attr = sub.reduce((a, r) => a + r.AttritionFlag, 0);
  const kept = n - attr;
  const attrRate = n ? (attr / n * 100) : 0;
  const retRate  = n ? (100 - attrRate) : 0;
  const avgSal   = n ? sub.reduce((a, r) => a + r.MonthlyIncome, 0) / n : 0;
  const avgExp   = n ? sub.reduce((a, r) => a + r.TotalWorkingYears, 0) / n : 0;
  const avgTen   = n ? sub.reduce((a, r) => a + r.YearsAtCompany, 0) / n : 0;
  const avgSat   = n ? sub.reduce((a, r) => a + r.JobSatisfaction, 0) / n : 0;

  const kpis = [
    {{ label: "Total Headcount", val: fmt(n), sub: fmt(kept) + " Active Employees", clr: "#38bdf8" }},
    {{ label: "Attrition Count", val: fmt(attr), sub: "Employees Exited", clr: "#f43f5e" }},
    {{ label: "Attrition Rate", val: attrRate.toFixed(1) + "%", sub: attrRate < 15 ? "Healthy (<15%)" : "Elevated Risk", clr: attrRate < 15 ? "#10b981" : "#f59e0b" }},
    {{ label: "Retention Rate", val: retRate.toFixed(1) + "%", sub: "Avg Co. Tenure: " + avgTen.toFixed(1) + " Yrs", clr: "#10b981" }},
    {{ label: "Avg Monthly Salary", val: "$" + fmt(avgSal), sub: "Workforce Compensation", clr: "#8b5cf6" }},
    {{ label: "Avg Experience", val: avgExp.toFixed(1) + " Yrs", sub: "Avg Job Satisf: " + avgSat.toFixed(2) + " / 4", clr: "#14b8a6" }},
  ];

  document.getElementById("kpiGrid").innerHTML = kpis.map(k => `
    <div class="kpi-card" style="--bar-clr:${{k.clr}}">
      <div class="kpi-label">${{k.label}}</div>
      <div class="kpi-val">${{k.val}}</div>
      <div class="kpi-sub">${{k.sub}}</div>
    </div>
  `).join("");

  // Salary Slab Bars
  const slabs = ["Under $4K", "$4K - 8K", "$8K - 12K", "$12K+"];
  document.getElementById("salaryBars").innerHTML = slabs.map(sl => {{
    const rows = sub.filter(r => r.SalarySlab === sl);
    const l = rows.reduce((a, r) => a + r.AttritionFlag, 0);
    const rate = rows.length ? (l / rows.length * 100) : 0;
    const clr = rate > 22 ? "#f43f5e" : (rate > 14 ? "#f59e0b" : "#10b981");
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span><strong>${{sl}}</strong> (${{rows.length}} emp)</span>
          <span style="color:${{clr}}"><strong>${{rate.toFixed(1)}}%</strong> (${{l}} left)</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${{Math.min(100, rate * 2.2).toFixed(1)}}%; background:${{clr}}"></div>
        </div>
      </div>
    `;
  }}).join("");

  // Tenure Bars
  const tenBands = ["0-1 Yr", "2-3 Yrs", "4-6 Yrs", "7-10 Yrs", "10+ Yrs"];
  document.getElementById("tenureBars").innerHTML = tenBands.map(tb => {{
    const rows = sub.filter(r => r.ExperienceBand === tb);
    const l = rows.reduce((a, r) => a + r.AttritionFlag, 0);
    const rate = rows.length ? (l / rows.length * 100) : 0;
    const clr = rate > 22 ? "#f43f5e" : (rate > 14 ? "#f59e0b" : "#38bdf8");
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span><strong>${{tb}}</strong> (${{rows.length}} emp)</span>
          <span style="color:${{clr}}"><strong>${{rate.toFixed(1)}}%</strong> (${{l}} left)</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${{Math.min(100, rate * 2.2).toFixed(1)}}%; background:${{clr}}"></div>
        </div>
      </div>
    `;
  }}).join("");

  // Role x Dept aggregation
  const mapRD = {{}};
  sub.forEach(r => {{
    const key = r.Department + "||" + r.JobRole;
    if (!mapRD[key]) mapRD[key] = {{ Department: r.Department, JobRole: r.JobRole, n: 0, a: 0, sal: 0, exp: 0, ot: 0 }};
    mapRD[key].n++;
    mapRD[key].a += r.AttritionFlag;
    mapRD[key].sal += r.MonthlyIncome;
    mapRD[key].exp += r.TotalWorkingYears;
    mapRD[key].ot += (r.OverTime === "Yes" ? 1 : 0);
  }});
  currentRoles = Object.values(mapRD).map(o => ({{
    Department: o.Department,
    JobRole: o.JobRole,
    headcount: o.n,
    attrited: o.a,
    attrRate: o.n ? (o.a / o.n * 100) : 0,
    retRate: o.n ? (100 - o.a / o.n * 100) : 0,
    avgSal: o.n ? (o.sal / o.n) : 0,
    avgExp: o.n ? (o.exp / o.n) : 0,
    otPct: o.n ? (o.ot / o.n * 100) : 0,
  }}));

  renderRoleTable();
  drawAgeChart(sub);
}}

function renderCorrBars() {{
  const maxAbs = Math.max(...CORRS.map(c => Math.abs(c.r)), 0.3);
  document.getElementById("corrBars").innerHTML = CORRS.slice(0, 8).map(c => {{
    const clr = c.r > 0 ? "#f43f5e" : "#10b981";
    const tag = c.r > 0 ? "Increases Attrition" : "Improves Retention";
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span><strong>${{c.factor}}</strong> <small style="color:#94a3b8">(${{tag}})</small></span>
          <span style="color:${{clr}}"><strong>r = ${{c.r > 0 ? '+' : ''}}${{c.r.toFixed(2)}}</strong></span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${{(Math.abs(c.r)/maxAbs*100).toFixed(1)}}%; background:${{clr}}"></div>
        </div>
      </div>
    `;
  }}).join("");
}}

function drawAgeChart(sub) {{
  const bands = ["18-25", "26-35", "36-45", "46-55", "55+"];
  const data = bands.map(b => {{
    const rows = sub.filter(r => r.AgeGroup === b);
    const a = rows.reduce((s, r) => s + r.AttritionFlag, 0);
    return {{ band: b, total: rows.length, attr: a, rate: rows.length ? (a / rows.length * 100) : 0 }};
  }});

  const canvas = document.getElementById("ageCanvas");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 42, padR = 36, padT = 26, padB = 32;
  const pW = W - padL - padR, pH = H - padT - padB;
  const maxA = Math.max(...data.map(d => d.attr), 10) * 1.25;
  const maxR = Math.max(...data.map(d => d.rate), 15) * 1.25;

  ctx.strokeStyle = "#26324d";
  ctx.setLineDash([4, 4]);
  for (let i = 0; i <= 4; i++) {{
    const y = padT + pH * i / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "11px Segoe UI"; ctx.textAlign = "right";
    ctx.fillText(Math.round(maxA * (1 - i / 4)), padL - 6, y + 4);
  }}
  ctx.setLineDash([]);

  const step = pW / data.length;
  const bw = Math.min(38, step * 0.48);

  data.forEach((d, i) => {{
    const cx = padL + step * (i + 0.5);
    const bh = (d.attr / maxA) * pH;
    const x = cx - bw / 2, y = padT + pH - bh;
    const g = ctx.createLinearGradient(0, y, 0, padT + pH);
    g.addColorStop(0, "rgba(139, 92, 246, 0.88)");
    g.addColorStop(1, "rgba(139, 92, 246, 0.22)");
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.roundRect(x, y, bw, bh, [5, 5, 0, 0]); ctx.fill();
    ctx.fillStyle = "#94a3b8"; ctx.font = "12px Segoe UI"; ctx.textAlign = "center";
    ctx.fillText(d.band, cx, H - 10);
  }});

  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2.4; ctx.beginPath();
  data.forEach((d, i) => {{
    const cx = padL + step * (i + 0.5);
    const ry = padT + pH - (d.rate / maxR) * pH;
    if (i === 0) ctx.moveTo(cx, ry); else ctx.lineTo(cx, ry);
  }});
  ctx.stroke();

  data.forEach((d, i) => {{
    const cx = padL + step * (i + 0.5);
    const ry = padT + pH - (d.rate / maxR) * pH;
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath(); ctx.arc(cx, ry, 4.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#f1f5f9"; ctx.font = "bold 11px Segoe UI"; ctx.textAlign = "center";
    ctx.fillText(d.rate.toFixed(1) + "%", cx, ry - 8);
  }});
}}

function renderRoleTable() {{
  const sorted = [...currentRoles].sort((a, b) => {{
    const va = a[sortCol], vb = b[sortCol];
    if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  }});
  document.querySelector("#roleTable tbody").innerHTML = sorted.map(r => {{
    const cls = r.attrRate >= 22 ? "b-high" : (r.attrRate >= 14 ? "b-mod" : "b-low");
    const lbl = r.attrRate >= 22 ? "High Risk" : (r.attrRate >= 14 ? "Moderate" : "Healthy");
    return `
      <tr>
        <td><strong>${{r.JobRole}}</strong></td>
        <td>${{r.Department}}</td>
        <td>${{fmt(r.headcount)}}</td>
        <td>${{fmt(r.attrited)}}</td>
        <td><strong style="color:#fb7185">${{r.attrRate.toFixed(1)}}%</strong></td>
        <td><strong style="color:#34d399">${{r.retRate.toFixed(1)}}%</strong></td>
        <td>$${{fmt(r.avgSal)}}</td>
        <td>${{r.avgExp.toFixed(1)}} yrs</td>
        <td>${{r.otPct.toFixed(1)}}%</td>
        <td><span class="badge ${{cls}}">${{lbl}}</span></td>
      </tr>
    `;
  }}).join("");
}}

["deptFilter", "genderFilter", "otFilter"].forEach(id =>
  document.getElementById(id).addEventListener("change", refresh)
);
window.addEventListener("resize", refresh);
document.querySelectorAll("#roleTable th").forEach(th => {{
  th.addEventListener("click", () => {{
    const col = th.dataset.col;
    if (sortCol === col) sortAsc = !sortAsc;
    else {{ sortCol = col; sortAsc = false; }}
    renderRoleTable();
  }});
}});

renderCorrBars();
refresh();
</script>
</body>
</html>
"""

html_out = os.path.join(SCRIPT_DIR, "hr_dashboard.html")
with open(html_out, "w", encoding="utf-8") as fh:
    fh.write(html_content)
print(f"[Saved] {html_out}")
print("\nAll HR Analytics CSVs, 4 PNG Dashboards, and Interactive HTML Dashboard generated successfully!")

import sys, webbrowser
if "--open" in sys.argv:
    webbrowser.open(f"file:///{html_out.replace(os.sep, '/')}")
