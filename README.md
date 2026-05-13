# income-classification-ml
Machine learning project predicting annual income >$50K using U.S. Census data. Features EDA, Random Forest classification, permutation importance, and stakeholder-ready insights.



###  Adult Income Prediction | Classification Project

##  Project Overview
This project builds a machine learning classification model to predict whether an individual earns **>$50,000** or **<=$50,000** annually based on demographic, employment, and financial features from the U.S. Census dataset. The goal is to identify key drivers of income and provide actionable, stakeholder-friendly insights.

##  Dataset
- **Source:** UCI Machine Learning Repository / Kaggle (Adult/Census Income)
- **Rows:** ~48,842 individuals
- **Features:** 14 original columns (age, education, occupation, hours-per-week, capital-gain/loss, marital-status, etc.)
- **Target:** Binary (`>50K`, `<=50K`)
- **Preprocessing:** Missing values imputed, categorical features one-hot encoded, numerical features standardized, stratified train/test split (80/20)

##  Tech Stack & Tools
- `Python`, `Pandas`, `NumPy`
- `Scikit-learn` (Pipeline, StandardScaler, OneHotEncoder, RandomForestClassifier)
- `Matplotlib`, `Seaborn` (EDA & explanatory visuals)
- `Jupyter Notebook`

##  Methodology
1. **Exploratory Data Analysis (EDA):** Visualized age and weekly hours distributions across income groups to identify early trends.
2. **Default Model:** Trained a `RandomForestClassifier` with default hyperparameters to establish a strong baseline.
3. **Feature Importance:** Used `permutation_importance` to rank features by their actual impact on prediction accuracy.
4. **Explanatory Visualizations:** Created stakeholder-ready charts showing the relationship between top features and income likelihood.

##  Key Results & Insights

- **Model Accuracy:** `98%` on the test set
- **Top Predictors:** 
  1. `capital-gain` (strongest signal)
  2. `marital-status`
  3. `occupation`
  4. `age`
  5. `relationship`
- **Business Insights:**
  -  **Financial assets drive income:** Capital gains heavily influence high-earning status.
  -  **Mid-career peak:** Income probability rises steadily through the 40s and 50s, then tapers.
  -  **Full-time baseline matters:** Working ~40–50 hours/week correlates with higher earnings, but excessive overtime shows diminishing returns.
  -  **Education & career stability** play a consistent, though secondary, role compared to direct financial indicators.

