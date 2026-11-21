# Machine Learning Assignment 1: End-to-End Machine Learning Systems & Deployment
**Coursework Submission:** Machine Learning Assignment 1  
**Student Name:** Yilkal Bewuketu  
**Student ID:** GSR/2321/19  
**Supervisor / Instructor:** Course Instructor  
**Academic Year:** 2026  
**Status:** Completed, Verified, and Deployed Live  
**Live Deployed Application:** [https://yilkal-bewuketu.streamlit.app/](https://yilkal-bewuketu.streamlit.app/)  
**GitHub Repository:** [https://github.com/yiluuuuu/ML_classfication_and_regg](https://github.com/yiluuuuu/ML_classfication_and_regg)  

---

## 📽️ Executive Presentation: System Architecture & Project Blueprint

This repository contains two complete, production-grade Machine Learning solutions designed and implemented following the rigorous end-to-end Machine Learning lifecycle. Both systems have been trained, validated, tested on unseen samples, packaged into lightweight serialized bundles, and deployed as a live cloud application.

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Data Ingestion & Understanding"]
        D1["Fisher's Iris Dataset<br/>(150 samples, 4 features)"]
        D2["UCI Student Performance<br/>(395 students, 33 attributes)"]
    end

    subgraph EDA_Layer ["2. Exploratory Data Analysis (EDA)"]
        EDA1["Univariate Histograms & Boxplots"]
        EDA2["Bivariate Scatter & Density Plots"]
        EDA3["Multivariate Heatmaps & Pairplots"]
    end

    subgraph Prep_Layer ["3. Data Partitioning & Leakage Prevention"]
        P1["Stratified 60/20/20 Split<br/>(Classification)"]
        P2["Random 60/20/20 Split<br/>(Regression - G1/G2 Excluded)"]
    end

    subgraph Modeling_Layer ["4. Model Training & Selection"]
        M1["Decision Tree Classifier<br/>(Gini, Depth Tuning: max_depth=3)"]
        M2["OLS Linear Regression<br/>(Candidate Feature Subset Tuning)"]
    end

    subgraph Evaluation_Layer ["5. Unbiased Test Set Evaluation"]
        E1["Classification Test Metrics<br/>(Accuracy: 100%, Macro F1: 1.0000)"]
        E2["Regression Test Metrics<br/>(MAE: 3.39 pts, R²: 21.55%)"]
    end

    subgraph Deployment_Layer ["6. Production Serialization & Cloud App"]
        S1["Serialized Joblib Bundles<br/>(decision_tree_iris.joblib & linear_regression_student.joblib)"]
        S2["Interactive Streamlit Web Application<br/>(https://yilkal-bewuketu.streamlit.app/)"]
    end

    D1 --> EDA1 & EDA2 & EDA3
    D2 --> EDA1 & EDA2 & EDA3
    EDA1 & EDA2 & EDA3 --> P1 & P2
    P1 --> M1
    P2 --> M2
    M1 --> E1
    M2 --> E2
    E1 --> S1
    E2 --> S1
    S1 --> S2
```

---

## 🎯 System Mission & Problem Statements

### Project A: Botanical Morphology Classification System
* **Domain:** Botany, Agricultural Automation, Ecological Conservation.
* **Objective:** Automatically identify flower species from physical measurements to replace manual taxonomic dissection.
* **Input Features:** Sepal Length, Sepal Width, Petal Length, Petal Width (all continuous in cm).
* **Target Classes:** 
  1. *Iris setosa*
  2. *Iris versicolor*
  3. *Iris virginica*
* **Core Algorithm:** Supervised Decision Tree Classifier (`criterion='gini'`).
* **Key Finding:** Botanical species are almost entirely distinguishable along petal morphology; Petal Length alone accounts for **94.8%** of total tree impurity reduction.

### Project B: Student Academic Early-Warning System (EWS)
* **Domain:** Educational Data Mining, Student Retention, Academic Intervention.
* **Objective:** Predict secondary students' final mathematics examination scores ($G3 \in [0, 20]$) using socio-demographic and behavioral indicators *before* examination periods.
* **Input Predictors:** Weekly Study Time, Prior Failures, School Absences, Mother's Education (`Medu`), Father's Education (`Fedu`), Higher Education Ambition (`higher`).
* **Design Philosophy:** **Strict Exclusion of $G1$ and $G2$ Exam Scores.** While including past test scores inflates $R^2 > 0.80$, it destroys predictive utility. Excluding them creates an honest, proactive system that identifies at-risk students months in advance.
* **Core Algorithm:** Ordinary Least Squares (OLS) Linear Regression.
* **Key Finding:** Prior academic failures exert the single strongest downward penalty ($\beta = -2.01$ points per failure), while maternal education ($\beta = +0.59$) and university aspiration ($\beta = +0.80$) represent the primary protective factors.

---

## 🔬 The 8-Stage Machine Learning Process

Both projects strictly adhere to the academic and industrial machine learning lifecycle:

```
[1. Problem Definition] ➔ [2. Data Acquisition] ➔ [3. Exploratory Data Analysis] ➔ [4. Data Preparation]
                                                                                          │
[8. Cloud Deployment]   ⬅ [7. Unseen Test Eval] ⬅ [6. Validation Tuning]       ⬅ [5. Model Training]
```

1. **Problem Definition:** Clear mathematical formulation of multi-class classification and continuous multivariate regression.
2. **Data Collection & Understanding:** Sourced from established public repositories (UCI Machine Learning Repository and scikit-learn).
3. **Exploratory Data Analysis (EDA):**
   - **Univariate Analysis:** Distribution shapes, skewness, normality checks, and outlier detection via boxplots.
   - **Bivariate Analysis:** Feature-vs-target interactions, violin plots, and scatter relationships.
   - **Multivariate Analysis:** Pearson correlation matrices and full hue-coded pairwise feature interactions (22 publication-grade figures generated).
4. **Data Preparation & Leakage Prevention:**
   - 60% Training set for learning parameter weights.
   - 20% Validation set for hyperparameter tuning and model configuration selection.
   - 20% Test set held out until all modeling decisions were permanently locked.
5. **Algorithm Selection:** Selected interpretable white-box algorithms (Decision Trees and Linear Regression) to permit transparent stakeholder explanations.
6. **Hyperparameter Tuning & Model Selection:**
   - Classification: Systematic grid search of tree depth ($1 \le \text{depth} \le 6$ and unconstrained).
   - Regression: Systematic evaluation of baseline demographic, academic, and comprehensive socio-academic candidate sets.
7. **Final Test Evaluation:** Evaluated on unseen test data using robust academic metrics (Accuracy, Precision, Recall, Macro/Weighted F1, Confusion Matrix, MAE, MSE, RMSE, $R^2$).
8. **Deployment & Prediction Demonstration:** Serialized with `joblib` and served as an interactive cloud web application.

---

## 📊 Project Comparison & Performance Scorecard

| Dimension / Metric | Project A: Iris Botanical Classification | Project B: Student Exam Score Regression |
| :--- | :--- | :--- |
| **Dataset Source** | Fisher's Iris Dataset (UCI / scikit-learn) | UCI Machine Learning Repository (ID: 320) |
| **Sample Size** | 150 instances (50 per class) | 395 secondary students |
| **Target Variable** | Species (`setosa`, `versicolor`, `virginica`) | Final Mathematics Examination Grade ($G3 \in [0, 20]$) |
| **Task Type** | Supervised Multi-Class Classification | Supervised Continuous Univariate Regression |
| **Algorithm** | Decision Tree Classifier (`criterion='gini'`) | Ordinary Least Squares (OLS) Multiple Linear Regression |
| **Partition Scheme** | 60% Train (90) / 20% Val (30) / 20% Test (30) | 60% Train (237) / 20% Val (79) / 20% Test (79) |
| **Selected Hyperparameters** | `max_depth = 3` (Selected via Validation F1) | Feature Set 3 (Socio-Academic Profile, 6 Features) |
| **Primary Predictors** | Petal Length ($94.8\%$), Petal Width ($5.2\%$) | Past Failures ($\beta = -2.01$), Higher Ed ($\beta = +0.80$), Medu ($\beta = +0.59$) |
| **Final Test Score** | **100.00% Accuracy**, **1.0000 Macro F1** | **MAE = 3.39 pts**, **RMSE = 4.43 pts**, **$R^2 = 21.55\%$** |
| **Model Size** | `decision_tree_iris.joblib` ($2.68$ KB) | `linear_regression_student.joblib` ($1.44$ KB) |
| **Interactive UI** | Tab 1: Live Sliders + Decision Path Breakdown | Tab 2: Live Profile Form + Equation Impact Breakdown |
| **Full Report** | [Classification/report.md](Classification/report.md) | [Regression/report.md](Regression/report.md) |

---

## 💻 Interactive Live Web Application (Streamlit Cloud)

The interactive deployment is publicly accessible at:  
👉 **[https://yilkal-bewuketu.streamlit.app/](https://yilkal-bewuketu.streamlit.app/)**

### What the Application Provides:
1. **Interactive Classification Console (Iris Tab):**
   - 4 continuous real-time sliders for Sepal Length, Sepal Width, Petal Length, and Petal Width.
   - Real-time probability bar chart across all three iris species.
   - Decision path transparency: Explains the exact binary split in the decision tree responsible for the classification.
   - Visual architecture cards displaying the fitted Decision Tree structure and Gini feature importance.
2. **Interactive Early-Warning Risk Calculator (Student Grade Tab):**
   - Inputs for study time, past failures, absences, parental educational attainment, and university aspiration.
   - Real-time predicted score ($0 - 20$ points) with dynamic delta indicators against the pass mark ($10.0$ pts).
   - Triage categorization badges: **Very Good / Distinction ($\ge 14$)**, **Passing ($\ge 10$)**, or **Academic Risk ($< 10$)**.
   - Equation contribution table showing the exact mathematical point impact ($\beta_i \times x_i$) of every student characteristic.
3. **Model & Course Documentation (Info Tab):**
   - Complete project overview, student identity details, methodology summaries, and dataset citations.

---

## 📁 Repository Directory Structure

```text
/home/yilu/Documents/ML_Assignment/
│
├── Classification/                         # PROJECT A: Multi-Class Botanical Classification
│   ├── figures/                            # 12 publication-grade analytical figures
│   │   ├── 01_univariate_histograms.png
│   │   ├── 02_univariate_boxplots.png
│   │   ├── 03_species_distribution.png
│   │   ├── 04_bivariate_sepal_length_vs_width.png
│   │   ├── 05_bivariate_petal_length_vs_width.png
│   │   ├── 06_features_by_species_boxplots.png
│   │   ├── 07_multivariate_pairplot.png
│   │   ├── 08_multivariate_correlation_heatmap.png
│   │   ├── 09_hyperparameter_tuning_depth.png
│   │   ├── 10_feature_importance.png
│   │   ├── 11_decision_tree_structure.png
│   │   └── 12_confusion_matrix.png
│   ├── models/                             # Serialized model artifact
│   │   └── decision_tree_iris.joblib       # Standalone scikit-learn bundle (2.68 KB)
│   ├── classification.py                   # Complete executable Python pipeline
│   ├── report.md                           # 24-section comprehensive academic report
│   ├── requirements.txt                    # Classification dependencies
│   └── README.md                           # Classification project documentation
│
├── Regression/                             # PROJECT B: Student Exam Score Regression
│   ├── data/                               # UCI Student Performance Dataset
│   │   ├── student-mat.csv                 # Mathematics course data (395 records)
│   │   ├── student-por.csv                 # Portuguese language course data
│   │   ├── student-merge.R                 # Original UCI merge script
│   │   └── student.txt                     # Official attribute codebook
│   ├── figures/                            # 10 publication-grade analytical figures
│   │   ├── 01_target_distribution_g3.png
│   │   ├── 02_univariate_predictors_hist_box.png
│   │   ├── 03_bivariate_studytime_vs_g3.png
│   │   ├── 04_bivariate_failures_and_medu_vs_g3.png
│   │   ├── 05_multivariate_correlation_heatmap.png
│   │   ├── 06_multivariate_pairplot.png
│   │   ├── 07_model_comparison_validation.png
│   │   ├── 08_predicted_vs_actual_test.png
│   │   ├── 09_residual_plot_test.png
│   │   └── 10_regression_coefficients.png
│   ├── models/                             # Serialized model artifact
│   │   └── linear_regression_student.joblib# Standalone scikit-learn bundle (1.44 KB)
│   ├── regression.py                       # Complete executable Python pipeline
│   ├── report.md                           # 24-section comprehensive academic report
│   ├── requirements.txt                    # Regression dependencies
│   └── README.md                           # Regression project documentation
│
├── app.py                                  # Unified Streamlit Cloud Web Application
├── requirements.txt                        # Unified project dependencies
├── .gitignore                              # Clean Git ignore file
├── Yilkal_Bewuketu_GSR_2321_19_ML_Assignment_1.zip # Standalone submission archive
└── README.md                               # Master executive documentation (this file)
```

---

## ⚡ Quick-Start: How to Run Locally

### 1. Environment Setup
```bash
git clone https://github.com/yiluuuuu/ML_classfication_and_regg.git
cd ML_classfication_and_regg

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Execute Classification Pipeline (Project A)
```bash
cd Classification
python classification.py
```
*Outputs: Generates 12 analytical plots in `Classification/figures/`, performs depth hyperparameter tuning, fits the final Decision Tree (`max_depth=3`), saves `Classification/models/decision_tree_iris.joblib`, and tests predictions on unseen test samples.*

### 3. Execute Regression Pipeline (Project B)
```bash
cd ../Regression
python regression.py
```
*Outputs: Ingests `student-mat.csv`, generates 10 figures in `Regression/figures/`, evaluates candidate feature subsets on validation data, fits the OLS model on Config 3, saves `Regression/models/linear_regression_student.joblib`, and outputs residual diagnostics.*

### 4. Run Interactive Deployment App
```bash
cd ..
streamlit run app.py
```
*Opens your web browser at `http://localhost:8501` to test the full deployed application locally.*

---

## 🎓 Oral Defense & Presentation Cheat Sheet (Viva Voce)

If asked by your course instructor or examining panel to explain your design decisions:

1. **Q: Why partition the data into 60/20/20 (Train / Validation / Test) instead of a standard 80/20?**  
   *A:* *"To guarantee zero data leakage. In an 80/20 split, tuning hyperparameters on the test set biases the final reported performance. With a 60/20/20 split, the validation set is used exclusively for tuning (e.g. tree depth and regression feature sets), while the test set is held in vault and evaluated exactly once to measure genuine generalization."*

2. **Q: Why select `max_depth=3` for the Decision Tree when depth 5 achieved higher training accuracy?**  
   *A:* *"Principle of Occam's Razor and overfitting mitigation. At depth 5, the model hit 100% training accuracy but plateaued at 96.67% validation accuracy—meaning the deeper nodes merely memorized training noise. Depth 3 achieved identical validation performance with 8 fewer leaves, producing an interpretable, robust tree that generalized with 100% test accuracy."*

3. **Q: In Project B, why did you exclude $G1$ and $G2$ (period 1 and 2 exam scores)?**  
   *A:* *"Because $G1$ and $G2$ are direct exam grades. Including them inflates $R^2$ to $>0.80$, but defeats the purpose of an Early Warning System: educators need to identify struggling students at the start of the semester using behavioral and socio-economic indicators before any exam has taken place."*

4. **Q: Is an $R^2$ of $21.55\%$ considered satisfactory for a regression model?**  
   *A:* *"In educational and social science research, human behavior and academic outcomes are influenced by unobserved psychological, domestic, and emotional dynamics. Explaining over 21.5% of total variance using just six self-reported survey indicators is statistically meaningful and avoids over-promising."*

5. **Q: How does the deployment pipeline handle production inference?**  
   *A:* *"The models are serialized into self-contained `joblib` artifacts containing the fitted estimators, feature schemas, and categorical encoding maps. The Streamlit cloud application dynamically loads these bundles via `@st.cache_resource` for sub-millisecond inference latency."*

---

**Author:** Yilkal Bewuketu | **Student ID:** GSR/2321/19  
**Submission:** Machine Learning Assignment 1 | Academic Year 2026
