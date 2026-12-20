# Social Media Impact on Students’ Life

A multiclass machine learning project that predicts the dataset’s `Overall_Impact` label from student social media, sleep, wellbeing, and academic features.

## 1. Project title and one-line pitch

Predict the dataset's `Overall_Impact` category from student social media, sleep, wellbeing, and academic features.

## 2. Demo

The project includes a local Streamlit app in [`app.py`](app.py). It is not hosted online yet.

To view the demo, run the app using the commands in [How to run locally](#9-how-to-run-locally). The app is not hosted online yet. A screenshot or GIF can be added here after capturing the running app.

## 3. Problem statement and impact

The project explores whether recorded student and social media features can be used to predict one of three `Overall_Impact` labels: `Beneficial`, `Neutral`, or `Negative`.

A possible future use is as an exploratory aid for campus wellbeing educators planning general awareness sessions about topics such as sleep habits and social media use. The current project is a student prototype; it is not validated for real student support decisions.

## 4. Dataset

- **File used:** [`DATA/Social_media_impact_on_life.csv`](DATA/Social_media_impact_on_life.csv)
- **Size:** 4,500 records and 16 columns in the original file
- **Identifier removed:** `Student_ID` (unique for every row)
- **Model inputs:** 14 features after removing `Student_ID` and the target
- **Features:** `Age`, `Gender`, `Academic_Level`, `Primary_Platform`, `Daily_Usage_Hours`, `Weekend_Extra_Hours`, `Device_Type`, `Sleep_Duration_Hours`, `Sleep_Quality_Score`, `Late_Night_Usage`, `Social_Comparison_Frequency`, `Perceived_Stress_Score`, `Mental_Health_Index`, and `Academic_Performance_GPA`
- **Target:** `Overall_Impact`
- **Target counts:** Beneficial: 3,681 (81.8%); Neutral: 654 (14.5%); Negative: 165 (3.7%)
- **Source note:** The notebook does not document the original source or collection method for this CSV.

The target labels are supplied by the dataset. The notebook does not provide a formal rubric describing how each label was assigned.

## 5. Approach

1. Inspected data types, missing values, duplicate rows, summary statistics, and target counts.
2. Removed the unique `Student_ID` column and separated the input features and target.
3. Split the data with stratified `train_test_split` (80% training, 20% testing; `random_state=42`). This produced 3,600 training rows and 900 test rows.
4. Filled missing values in `Academic_Performance_GPA` and `Perceived_Stress_Score` with means calculated from the training data. Applied the same training means to the test data.
5. Encoded `Academic_Level` and `Social_Comparison_Frequency` with saved `LabelEncoder` objects. One-hot encoded `Gender`, `Primary_Platform`, `Device_Type`, and `Late_Night_Usage`.
6. Used Chi-square scores to examine feature association with the target.
7. Fit `StandardScaler` on the training data’s numeric columns and used it to transform the test data.
8. Applied SMOTE to `X_train` and `Y_train` only.
9. Trained and compared Logistic Regression, Decision Tree, and Random Forest models.
10. Saved the selected Logistic Regression model and preprocessing objects for the Streamlit app.

## 6. Results

Accuracy from the single stratified train/test split:

| Model | Resampled training accuracy | Test accuracy |
| --- | ---: | ---: |
| Logistic Regression | 99.23% | **98.00%** |
| Decision Tree | 100.00% | 95.78% |
| Random Forest (100 trees) | 100.00% | 96.78% |

Logistic Regression was selected and saved as `Project_model.pkl`. Accuracy is an overall score and does not show how well each individual target class was predicted.

## 7. Key insights and findings

- The target is imbalanced: the `Negative` class represents 3.7% of the records.
- In the notebook’s Chi-square screening, `Perceived_Stress_Score`, `Mental_Health_Index`, and `Daily_Usage_Hours` had the largest scores, followed by sleep-related features.
- Chi-square scores describe statistical association in this dataset. They do not show that a feature causes an impact.
- Logistic Regression had the highest test accuracy among the three models on this split.

## 8. Challenges faced

- **Missing numeric values:** Filled the missing GPA and perceived stress values using means computed from the training split.
- **Imbalanced target:** Used SMOTE on the training split only, keeping the test set unchanged.
- **Categorical inputs in the app:** An earlier unseen-label error was addressed by loading and using the saved encoders from training.
- **Input feature alignment:** The app reindexes one-hot encoded inputs to the feature columns expected by the trained model.
- **Logistic Regression convergence:** The notebook showed a convergence warning at the default `max_iter=100`. The saved model still produced the reported scores, but the warning should be reviewed before relying on the model further.

## 9. How to run locally

Open a terminal in the project folder. In Windows PowerShell:

```powershell
.\ML_Project\Scripts\Activate.ps1
pip install -r package.txt
streamlit run app.py
```

In Windows Command Prompt, activate the environment with:

```bat
ML_Project\Scripts\activate.bat
```

Then run:

```bat
pip install -r package.txt
streamlit run app.py
```

Streamlit prints the local URL in the terminal, usually `http://localhost:8501`.

## 10. Limitations and future improvements

- The dataset source, collection method, and label-assignment rules are not documented in the notebook.
- The `Negative` class is small, so overall accuracy may hide weak results for that class.
- Results are from one train/test split. Macro-F1, per-class precision and recall, and a confusion matrix were not reported in the notebook.
- The Logistic Regression convergence warning needs investigation.
- Before considering any real-world use, evaluate the model with cross-validation and class-specific metrics, tune it, and validate it on representative data collected for the intended setting.
- Do not use the prediction as a mental-health diagnosis, proof of causation, or for decisions about an individual student.

## 11. Tech stack and contact details

**Tech stack:** Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE in the notebook), joblib, and Streamlit.

**Contact:** Add your name, LinkedIn profile, and email address here before publishing the repository.
