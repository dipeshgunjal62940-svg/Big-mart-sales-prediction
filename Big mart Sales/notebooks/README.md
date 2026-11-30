# Big Mart Sales Prediction

A Machine Learning project that predicts product sales across Big Mart outlets using historical sales data. The project covers data understanding, preprocessing, exploratory data analysis, feature engineering, model training, evaluation, and final sales prediction.

## Project Overview

The objective is to build a regression model that estimates Item Outlet Sales based on product and outlet-related features.

**Selected Model:** Tuned Gradient Boosting Regressor

## Project Objectives

- Understand and explore the Big Mart sales dataset.
- Handle missing values and inconsistent categorical values.
- Perform exploratory data analysis (EDA).
- Create useful features for prediction.
- Train and compare multiple regression models.
- Evaluate model performance.
- Generate predictions for the test dataset.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Project Structure

```text
Big mart Sales/
│
├── data/
│   └── raw/
│       ├── Train.csv
│       └── Test.csv
│
├── models/
│   └── Big_Mart_Sales_Model_Bundle.joblib
│
├── notebooks/
│   └── Big_Mart_Sales_Prediction.ipynb
│
├── outputs/
│   ├── Actual_vs_Predicted.png
│   ├── Big_Mart_Sales_Predictions.csv
│   ├── Feature_Importance.csv
│   ├── Feature_Importance.png
│   ├── Model_Evaluation_Results.csv
│   ├── Residual_Distribution.png
│   └── Residuals_vs_Predicted.png
│
├── src/
│   └── predict_big_mart.py
│
├── .gitignore
└── requirements.txt
```

## Machine Learning Workflow

1. Data Loading and Understanding
2. Exploratory Data Analysis
3. Data Cleaning and Preprocessing
4. Missing Value Treatment
5. Feature Engineering
6. Categorical Encoding and Feature Scaling
7. Model Training
8. Model Evaluation and Comparison
9. Final Model Training
10. Test Dataset Prediction

## Models Evaluated

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Tuned Gradient Boosting Regressor

## Model Performance

The tuned Gradient Boosting Regressor was selected based on validation performance.

| Evaluation Metric | Score |
|---|---:|
| R² Score | 0.6149 |
| MAE | 725.73 |
| RMSE | 1023.03 |

**Note:** These are validation results, not test-set evaluation scores.

## Key Findings

- Item MRP was the most influential feature in the final model.
- Outlet type and outlet-related features also contributed significantly to predictions.
- Missing values and zero visibility values were handled during preprocessing.
- Feature engineering helped prepare the data for machine learning.
- The final model was trained using the complete training dataset.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Big-mart-Sales
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
notebooks/Big_Mart_Sales_Prediction.ipynb
```

### 6. Generate Predictions Using the Saved Model

```bash
python src/predict_big_mart.py
```

The prediction file will be generated at:

```text
outputs/Big_Mart_Sales_Predictions.csv
```

## Model Artifacts

The trained model and preprocessing components are saved together in:

```text
models/Big_Mart_Sales_Model_Bundle.joblib
```

This bundle is used by the prediction script to generate sales predictions for new test data.

## Dataset

The project uses the Big Mart sales dataset containing product, outlet, and sales-related information.

Place the dataset files in:

```text
data/raw/
```

The files required are `Train.csv` and `Test.csv`.

Please ensure the dataset's original source and license permit redistribution before uploading the CSV files to GitHub.

## Future Improvements

- Hyperparameter optimization using advanced search techniques.
- Experiment with XGBoost and other boosting algorithms.
- Improve model performance through additional feature engineering.
- Develop an interactive sales prediction web application.
- Deploy the trained model using Streamlit or Flask.

## Author

**Dipesh Gunjal**

- GitHub: [dipeshgunjal62940-svg](https://github.com/dipeshgunjal62940-svg)
- LinkedIn: [Dipesh Gunjal](https://www.linkedin.com/in/dipesh-gunjal/)

---

*This project was developed as part of a Machine Learning internship project.*
