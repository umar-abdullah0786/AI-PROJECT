# Symptom Triage Assistant (ML-only)

Air University, Kamra Campus - Department of Computer Science - Artificial Intelligence (BSCS-F24B VB)
Complex Computing Activity (CCA), Fall 2026 - Instructor: Mustajab Hussain

**Team:** Umar Abdullah (245387), Jawad Mustafa (245195)

A Streamlit app where the user selects symptoms and receives (1) the three most likely conditions,
(2) an urgency level (Emergency / See a doctor soon / Routine) and (3) an explanation.
It is **not a doctor** and gives no diagnosis or prescriptions.

## Algorithms (all from the permitted list)
Decision Tree, KNN, Logistic Regression and ANN (MLP) are trained and compared; **Logistic Regression** is deployed
(tie with ANN on robustness, simpler and faster). No NLP, no speech recognition, no external AI service.

## Quick start
```bash
pip install -r requirements.txt
python -m src.train_eval      # nested CV + saves models/final_model.joblib + reports/results.json (~30 s)
python -m src.make_figures    # report figures -> reports/figures
python -m pytest -q tests     # 8 unit tests
streamlit run app.py          # open http://localhost:8501
```
A trained model (`models/final_model.joblib`) is already included, so `streamlit run app.py` works immediately.

## Example
Input: `chest pain, vomiting, breathlessness, sweating` -> Heart attack (98%), urgency **Emergency**.
Input: `cough` only -> low-confidence warning, urgency escalated to "See a doctor soon" by the safety rule.
Empty / unknown input -> clear error message (no crash).

## Layout
| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI |
| `src/data.py` | loading, cleaning, de-duplication, urgency tiers |
| `src/augment.py` | symptom-dropout augmentation (training folds only) |
| `src/train_eval.py` | nested CV, robustness tests, triage analysis, final model |
| `src/predict.py` | inference, safety rule, explanation, follow-up questions |
| `tests/` | unit tests |
| `data/` | dataset CSVs (see source below) |
| `reports/` | `results.json`, out-of-fold predictions, figures |
| `docs/` | report PDF, slides PPTX, workflow diagram, UI screenshots |

## Data source
Public disease-symptom dataset downloaded from
https://github.com/anujdutt9/Disease-Prediction-from-Symptoms (`dataset/training_data.csv`, `test_data.csv`); confirm and cite the original author.
The data is largely synthetic and contains 4,616 duplicate rows; **all reported results use the 304 unique rows**
(see report section 07 and 09). Results are not clinically validated.

## Links
Report: `docs/` - Live demo: _add URL if deployed_ - Repository: _add GitHub URL_
