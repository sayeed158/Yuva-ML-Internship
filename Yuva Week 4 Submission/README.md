# Yuva AI Pioneers Internship – Week 4: Student Performance Predictor

An end-to-end machine learning project: data preparation, model comparison, model serialization with Joblib, and a Flask API with a small web form.

Given a student's **age, study hours per day, attendance %, department and learning mode**, the app returns a **predicted final score** and the **probability of passing** (score of 65 or more).

> The dataset is synthetic and small (300 rows). This project demonstrates the workflow. Do not use it to make real decisions about students.

## Results (held-out test set, 60 students)

| Task                         | Chosen model        | Result                                                 |
| ---------------------------- | ------------------- | ------------------------------------------------------ |
| Final score (regression)     | Linear Regression   | MAE 8.30, RMSE 9.88, R² 0.36                           |
| Pass / fail (classification) | Logistic Regression | Accuracy 0.733, balanced accuracy 0.678, ROC-AUC 0.793 |

Baseline check: always predicting "Yes" gives accuracy 0.683 (and F1 0.812), so the classifier adds a modest gain. Models were compared with repeated cross-validation on the training rows only. All metrics (accuracy, precision, recall, F1, balanced accuracy, ROC-AUC, RMSE, MAE, R²) and the reasons for the model differences are in `report/Week4_Report.docx`. The extra numbers quoted there are saved in `outputs/supporting_numbers.csv` by `src/train.py`.

## Project structure

```
data/student_performance.csv        training data
src/train.py                        trains, compares, evaluates and saves the models
models/                             score_regressor.joblib, pass_classifier.joblib, model_metadata.json
app/app.py                          Flask application
app/templates/index.html            web form
tests/test_api.py                   9 automated tests
outputs/ images/                    result tables and figures
report/ presentation/ docs/         report, slides and API documentation
requirements.txt  Procfile          dependencies and start command for hosting
```

## Run it locally

```bash
cd "Yuva Week 4 Submission"   # only if you cloned the whole repository
pip install -r requirements.txt
python src/train.py          # optional: re-creates the model files (they are already included)
python app/app.py            # then open http://localhost:5000
pytest -q tests              # run the tests
```

With Gunicorn (as used on a host): `gunicorn --chdir app app:app`

## Try the API

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":22,"study_hours_per_day":4.5,"attendance_pct":80,"department":"Commerce","learning_mode":"Online"}'
```

Response (example):

```json
{
  "predicted_final_score": 70.6,
  "pass_probability": 0.77,
  "predicted_result": "Pass",
  "pass_mark": 65,
  "warnings": [],
  "note": "..."
}
```

Full endpoint documentation: `docs/API_Documentation.md`.

## Deploy (for example on Render)

1. Push the repository to GitHub (this project can stay inside the larger repository).
2. On Render choose **New → Web Service** and connect the repository.
3. Set **Root Directory** to `Yuva Week 4 Submission` (needed because the project is inside a larger repository).
4. Build command: `pip install -r requirements.txt` Start command: `gunicorn --chdir app app:app`
   (If the build fails on the Python version, set the environment variable `PYTHON_VERSION` to `3.12.3`.)
5. Open the generated URL. `/health` should return `{"status":"ok"}`.

## Design notes

- Imputation, scaling and one-hot encoding are inside the saved pipeline, so the model accepts raw input and there is no separate preprocessing code to keep in sync.
- `final_score` is not an input to the pass/fail model because the label is derived from it (target leakage).
- The classifier was selected on balanced accuracy and ROC-AUC, not F1 alone, because most students pass.
- The final saved models are refitted on all 300 rows; the test scores above come from models fitted on the 240-row training split.
- Load `.joblib` files only from trusted sources. The models were saved with scikit-learn 1.9.1, so `requirements.txt` pins `scikit-learn==1.9.1` (and matching joblib, NumPy and pandas versions). Loading them with a different scikit-learn version can give warnings or errors.
- Python 3.12 or newer is required (tested with Python 3.12).
