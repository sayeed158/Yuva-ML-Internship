# Week 3 – Unsupervised Learning and Model Evaluation

## Project overview
Student learning pattern analysis using K-Means and Hierarchical Clustering, plus a supervised classification experiment covering cross-validation, evaluation metrics and hyperparameter tuning.

## Dataset
`dataset/student_performance_week3.csv` contains 300 synthetic records (some missing values are included for preprocessing practice).

## Key design decisions
- Clustering uses study hours, attendance and final score; it excludes student ID and the pass/fail label.
- Classification predicts `passed` but excludes `final_score`, because the label is derived from a score threshold (this prevents target leakage).
- Numeric features are imputed with the median and scaled. Categorical features are imputed with the most frequent value and one-hot encoded.
- Preprocessing is inside Scikit-learn pipelines so test-fold information cannot influence training.
- Models are compared with repeated stratified cross-validation and checked against a "predict Yes for everyone" baseline.

## Main findings
- K-Means is stable across random seeds. Silhouette prefers k = 2, Davies-Bouldin prefers k = 4; k = 4 gives the more informative groups (including an at-risk group with a 2% pass rate).
- Single linkage gives a misleadingly good Davies-Bouldin score because it isolates one student in its own cluster.
- Logistic Regression is slightly ahead in cross-validation, but the gaps between models are within the fold-to-fold spread. Its F1 is about the same as always predicting "Yes", so ROC-AUC and class-wise errors are reported too.
- Study hours is the most important feature for both Logistic Regression and Random Forest.

## How to run

**Google Colab**
1. Upload `notebooks/Week3_Unsupervised_Learning_Model_Evaluation.ipynb` to Colab.
2. Upload `dataset/student_performance_week3.csv` using the folder panel on the left (it must appear under `/content`).
3. Run all cells (Runtime → Run all).

**On your own computer (Jupyter)**
The notebook reads `student_performance_week3.csv` from its own folder. Either copy the CSV next to the notebook, or change that line to `pd.read_csv("../dataset/student_performance_week3.csv")`. Install packages if needed: `pip install pandas numpy matplotlib scikit-learn scipy`.

**Extra analysis script (local only)**
```
cd notebooks
python week3_extended_analysis.py
```
This recreates the extra tables and figures. It reads `dataset/` and writes into `output/` and `images/`.

## Structure
- `dataset/` – CSV dataset
- `notebooks/` – main notebook and `week3_extended_analysis.py`
- `output/Clustering results/` – K-Means selection, profiles (k = 2 and 4), seed stability, linkage comparison, cluster assignments
- `output/Classification results/` – evaluation metrics, repeated CV, confusion matrix, KNN tuning
- `output/Additional analysis/` – logistic regression coefficients, permutation importance, run summary, and `report_supporting_numbers.csv` (data checks, baseline, thresholds and other numbers quoted in the report)
- `images/` – cluster, ROC, elbow/dendrogram and importance figures
- `report/` – Word report

The dataset is synthetic and only for learning; results should not be used to make real decisions about students.
