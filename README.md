# Student Habits and Academic Performance Prediction

### Data Mining Project

<p align="center">
  <b>Exploratory Data Analysis | Regression | Classification | Machine Learning</b>
</p>

---

## Overview

This project investigates the relationship between students' daily habits, lifestyle characteristics, and academic performance using data mining and machine learning techniques.

Using the `student_habits_performance.csv` dataset, the project explores how factors such as study time, sleep duration, social media usage, entertainment consumption, attendance, diet quality, and other personal characteristics relate to students' examination results.

The analysis is developed around two main predictive tasks:

1. **Regression:** Predicting students' examination scores using their behavioral and demographic characteristics.
2. **Classification:** Predicting whether a student passes or fails based on a predefined examination score threshold.

Multiple machine learning algorithms are implemented, optimized, and evaluated to investigate their predictive performance and compare different modeling approaches.

The project combines exploratory data analysis, data preprocessing, feature encoding, model training, hyperparameter optimization, and performance evaluation.

## Project Objectives

The main objectives are:

- Explore the distribution and characteristics of student performance data.
- Investigate relationships between students' habits and examination scores.
- Identify relevant patterns and potential influential features.
- Develop regression models for predicting numerical examination scores.
- Develop classification models for predicting pass/fail outcomes.
- Optimize model hyperparameters using cross-validation.
- Compare predictive performance using appropriate evaluation metrics.
- Visualize model predictions, classification performance, and feature importance.

## Dataset Description

The project uses the `student_habits_performance.csv` dataset.

Each observation represents an individual student, described through demographic, behavioral, educational, and lifestyle-related attributes.

### Main Features

| Feature | Description |
|---|---|
| `student_id` | Unique student identifier. |
| `age` | Student's age. |
| `gender` | Student's gender. |
| `study_hours_per_day` | Daily study duration. |
| `social_media_hours` | Daily social media usage. |
| `netflix_hours` | Daily Netflix consumption. |
| `sleep_hours` | Daily sleep duration. |
| `attendance_percentage` | Percentage of classes attended. |
| `part_time_job` | Whether the student has a part-time job. |
| `diet_quality` | Quality of the student's diet. |
| `parental_education_level` | Educational attainment of the student's parents. |
| `internet_quality` | Quality of internet access. |
| `extracurricular_participation` | Participation in extracurricular activities. |
| `exam_score` | Final examination score (prediction target). |

The `student_id` feature is excluded from predictive modeling because it serves only as an identifier.

## Exploratory Data Analysis (EDA)

The first stage of the project focuses on understanding the dataset and examining its statistical characteristics.

The analysis includes:

### 1. Dataset Inspection

- Examining the dataset structure and dimensions.
- Identifying numerical and categorical variables.
- Checking data types.
- Identifying missing observations.
- Reviewing descriptive statistics.

### 2. Distribution Analysis

Numerical variables are investigated using histograms and distribution plots to understand their statistical behavior.

Categorical variables are examined through frequency distributions and count plots.

### 3. Statistical Analysis

For selected numerical features, descriptive statistics are calculated, including:

- Minimum and maximum values.
- Mean values.
- Distribution characteristics.

The analysis specifically examines variables such as study duration, sleep duration, social media usage, entertainment consumption, attendance, and examination scores.

### 4. Outlier Investigation

The numerical variables are examined to identify unusual observations and understand their ranges and distributions.

## Data Preprocessing

Before applying machine learning algorithms, the dataset undergoes several preprocessing operations.

### Missing Value Handling

Missing values in `parental_education_level` are handled by assigning a separate category representing unavailable parental education information.

### Categorical Encoding

Categorical variables are transformed into numerical representations.

**Binary encoding:**

- `part_time_job`
- `extracurricular_participation`

These variables are mapped to binary values:

$$
\text{Yes}=1,\qquad \text{No}=0
$$

**Ordinal encoding:**

The following variables are mapped according to their ordered categories:

Diet quality:

$$
\text{Poor}=1,\quad
\text{Fair}=2,\quad
\text{Good}=3
$$

Parental education:

$$
\text{Missing}=1,\quad
\text{High School}=2,\quad
\text{Bachelor}=3,\quad
\text{Master}=4
$$

Internet quality:

$$
\text{Poor}=1,\quad
\text{Average}=2,\quad
\text{Good}=3
$$

**One-Hot Encoding:**

Gender is transformed into binary indicator variables using one-hot encoding with the first category dropped.

### Feature Scaling

StandardScaler is used in models that are sensitive to the scale of input features, particularly K-Nearest Neighbors, Gaussian Naive Bayes, and Logistic Regression.

## Regression Models

The first predictive task aims to estimate students' numerical examination scores.

Let:

- $X$ represent the feature matrix containing students' characteristics.
- $y$ represent the examination score.

The regression problem can be expressed as:

$$
\hat{y}=f(X)
$$

Where $f$ is the predictive function learned by the selected machine learning algorithm.

The following regression algorithms are implemented.

### 1. K-Nearest Neighbors (KNN) Regression

KNN predicts examination scores based on the scores of neighboring observations in the feature space.

The model is optimized using GridSearchCV.

The hyperparameter search includes:

| Hyperparameter | Candidate Values |
|---|---|
| Number of neighbors | 3, 5, 7, 9 |
| Weighting method | Uniform, Distance |
| Distance metric parameter | 1 (Manhattan), 2 (Euclidean) |

The model is evaluated using R² and Mean Squared Error (MSE).

Additional experiments investigate the effect of changing the number of neighbors.

### 2. Decision Tree Regression

Decision Tree Regression models nonlinear relationships between student characteristics and examination performance.

GridSearchCV is used to investigate different configurations.

The search includes:

- Maximum tree depth.
- Minimum number of samples per leaf.
- Splitting criterion.

The resulting model is visualized, and feature importance values are extracted to examine the contribution of different predictors.

### 3. Random Forest Regression

Random Forest combines multiple decision trees to produce predictions through ensemble learning.

The implementation uses GridSearchCV to optimize selected hyperparameters, including:

- Number of trees.
- Maximum tree depth.
- Minimum samples per leaf.
- Splitting criterion.

Model performance is evaluated using R² and MSE.

Feature importance and actual-versus-predicted plots are also generated.

### 4. Extra Trees Regression

Extra Trees Regression is implemented as an additional ensemble-learning approach.

The model uses 100 estimators and a restricted feature selection strategy.

A five-fold cross-validation procedure is performed to estimate its predictive error.

The analysis includes:

- Fold-level MSE.
- Mean cross-validation MSE.
- R² and RMSE on the complete training dataset.
- Feature importance ranking.
- Visualization of an individual tree.

## Classification Models

The second predictive task transforms examination scores into a binary classification problem.

Students are divided into two groups:

- Pass: examination score greater than or equal to 50.
- Fail: examination score below 50.

The target variable is defined as:

$$
\text{Passed}_i =
\begin{cases}
1 & \text{if } \text{ExamScore}_i \geq 50\\
0 & \text{if } \text{ExamScore}_i < 50
\end{cases}
$$

The classification problem is therefore expressed as:

$$
\hat{y}_{class}=f(X)
$$

Where the predicted class indicates whether a student passes or fails.

### 1. Gaussian Naive Bayes

Gaussian Naive Bayes is implemented as a probabilistic classification method.

The model assumes conditional independence between predictors given the target class and uses Gaussian distributions to estimate feature likelihoods.

Its performance is examined using:

- Accuracy.
- Confusion Matrix.
- Classification Report.

### 2. Logistic Regression

Logistic Regression is implemented to estimate the probability of a student passing the examination.

The model estimates:

$$
P(y=1\mid X)=
\frac{1}{1+e^{-(\beta_0+\beta^T X)}}
$$

The implementation uses GridSearchCV to explore different combinations of:

- Regularization strength.
- Regularization penalty.
- Optimization solver.
- Maximum number of iterations.
- Class weighting.

The analysis also investigates the relationship between the classification threshold, precision, and recall.

ROC and Precision-Recall curves are generated to evaluate classification behavior.

## Model Evaluation

Different evaluation metrics are used according to the predictive task.

### Regression Metrics

**Coefficient of Determination (R²)**

$$
R^2 =
1-
\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

**Mean Squared Error (MSE)**

$$
MSE =
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

**Root Mean Squared Error (RMSE)**

$$
RMSE=\sqrt{MSE}
$$

These metrics evaluate the accuracy of numerical examination score predictions.

### Classification Metrics

The classification models are evaluated using:

**Accuracy**

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

**Precision**

$$
Precision=\frac{TP}{TP+FP}
$$

**Recall**

$$
Recall=\frac{TP}{TP+FN}
$$

**F1-Score**

$$
F1=2\cdot\frac{Precision\cdot Recall}{Precision+Recall}
$$

**ROC-AUC**

The Area Under the Receiver Operating Characteristic Curve is used to measure the model's ability to distinguish between passing and failing students across classification thresholds.

### Visual Evaluation

The project generates several visualizations, including:

- Actual versus predicted examination scores.
- Regression model performance as a function of KNN neighbors.
- Decision tree visualization.
- Feature importance plots.
- Classification confusion matrices.
- Precision-Recall curves.
- ROC curves.
- Pass/fail distribution plots.

## Model Comparison

The project includes a comparative evaluation stage in which multiple algorithms are trained and evaluated using a common dataset split.

The models considered include:

| Model | Predictive Task |
|---|---|
| K-Nearest Neighbors | Regression |
| Decision Tree | Regression |
| Random Forest | Regression |
| Extra Trees | Regression |
| Gaussian Naive Bayes | Classification |
| Logistic Regression | Classification |

This comparison provides different perspectives on the predictive capabilities of distance-based, tree-based, ensemble, and probabilistic learning methods.

## Repository Structure

```text
DataMining/
│
├── DataMining_project.ipynb
├── datamining_project.py
│
├── student_habits_performance.csv
│
├── report.pdf
├── README.md
│
└── لینک کولب.txt
```

### File Descriptions

| File | Description |
|---|---|
| `DataMining_project.ipynb` | Main interactive Jupyter Notebook containing the data mining workflow. |
| `datamining_project.py` | Python script version of the project implementation. |
| `student_habits_performance.csv` | Dataset containing student characteristics and examination scores. |
| `report.pdf` | Project report documenting the study. |
| `لینک کولب.txt` | Google Colab notebook link. |

## Installation and Requirements

The project is implemented in Python.

Install the required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## Running the Project

Clone the repository:

```bash
git clone https://github.com/AbbyPolaris/DataMining.git
cd DataMining
```

Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Using Jupyter Notebook

```bash
jupyter notebook DataMining_project.ipynb
```

Open the notebook and execute the cells sequentially.

### Using Python

```bash
python datamining_project.py
```

Make sure `student_habits_performance.csv` is located in the working directory.

## Technologies

- **Python** — Main programming language.
- **Pandas** — Data manipulation and preprocessing.
- **NumPy** — Numerical computations.
- **Scikit-learn** — Machine learning algorithms, model selection, and evaluation.
- **Matplotlib** — Data visualization.
- **Seaborn** — Statistical visualization.
- **Jupyter Notebook** — Interactive analysis and experimentation.
- **Google Colab** — Cloud-based notebook environment.

## Team

Data Mining Course Project

Developed by:

- Abbas Ebrahimi
- Ava Sedighi
- Saba Abdi
- Mahan Kazemi

---

<p align="center">
  <b>Data Mining</b><br>
  Exploratory Analysis • Predictive Modeling • Machine Learning
</p>
