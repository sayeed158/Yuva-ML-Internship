# API documentation

Base URL (local): `http://localhost:5000`

## GET /health
Returns `{"status": "ok", "models_loaded": true}`.

## GET /model-info
Returns the model names, accepted departments and learning modes, the numeric ranges seen in training, the pass mark and the scikit-learn version used to train.

## POST /predict
`Content-Type: application/json`

| Field | Type | Rules |
|---|---|---|
| age | number | 15 to 60 |
| study_hours_per_day | number | 0 to 16 |
| attendance_pct | number | 0 to 100 |
| department | string | one of `Commerce`, `Computer Science`, `Mathematics` |
| learning_mode | string | one of `Offline`, `Online` |

All five fields are required.

### Success (200)
```json
{
  "predicted_final_score": 70.6,
  "pass_probability": 0.77,
  "predicted_result": "Pass",
  "pass_mark": 65,
  "warnings": [],
  "note": "Educational model trained on a small synthetic dataset. ..."
}
```
`predicted_result` is "Pass" when `pass_probability` is at least 0.5. The predicted score is clipped to 0–100. `warnings` lists any input that is valid but outside the training range (the prediction is then an extrapolation).

### Error (400)
```json
{"error": "Invalid input", "details": ["'attendance_pct' is required.", "'department' must be one of [...]."]}
```
Returned for missing fields, non-numeric values, values outside the hard limits, unknown categories, or a body that is not a JSON object.
