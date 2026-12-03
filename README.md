# 🎩 Job Genie

Placement chances ka andaaza, aur unhe badhane ke liye ek 4-week plan.

🔗 **Live app:** https://job-genie.streamlit.app/

## What it does

1. You enter CGPA, 10th/12th marks, aptitude score, internships, projects, certifications, soft skills, extracurriculars and placement training.
2. A trained model estimates the probability of getting placed.
3. The app shows which single change would raise that probability the most (one more internship, a better aptitude score, …), by re-running the model on the changed profile.
4. Gemini turns the profile and those gaps into a 4-week plan in simple Hinglish.
5. A career-coach chat tab answers open questions.

## Model

| | Test ROC-AUC | Test accuracy | Test F1 |
|---|---|---|---|
| Logistic regression (scaled) | 0.873 | 0.800 | 0.763 |
| **Monotonic gradient boosting (used)** | **0.874** | **0.799** | **0.756** |

- Data: Kaggle placement dataset, 10,000 synthetic students (9,928 after removing duplicate rows), 42% placed. `data/placementdata.csv`.
- 80/20 stratified split, 5-fold CV on the training part; the model is chosen on the held-out 20%.
- The gradient-boosting model is **monotonic**: a higher CGPA, more projects, a higher score, etc. can never lower the predicted chance.
- Training data covers CGPA 6.5–9.1, aptitude 60–90, 10th 55–90 and 12th 57–88. For inputs outside these ranges the app shows a note that the estimate is less reliable.

Full numbers: `metrics.json`. Retrain with `python train.py`.

## What was fixed (Dec 2026)

The earlier version gave the same answer for very different students (CGPA 5 and CGPA 9.9 both showed 99.31%). Three bugs caused it:

- The notebook scaled the data before training but never saved the scaler, so the app sent unscaled numbers to the model.
- The app sent features in a different order from the one the model was trained on.
- The chosen model, `BernoulliNB(binarize=0.1)`, turned every positive number into 1.

Now scaling lives inside a saved scikit-learn `Pipeline`, inputs are built by name in one place (`model_utils.py`) that both training and the app use, and tests check the order, monotonicity and that CGPA changes the result. The retired `gemini-1.5-flash` model was replaced, and the app no longer crashes if the AI call fails.

## Project structure

```
app.py            Streamlit app
model_utils.py    feature list, input building, predict, what-if (shared by app and training)
train.py          trains, compares two models, saves final_model.pkl + metrics.json
final_model.pkl   saved Pipeline + metadata (scikit-learn 1.9.1)
data/             training data
tests/            pytest checks for the model and inputs
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q tests
```

For AI suggestions, create `.streamlit/secrets.toml`:

```toml
GOOGLE_API_KEY = "your-key"
# optional, to switch model:
# GEMINI_MODEL = "gemini-3.5-flash"
```

## Limitations

The dataset is synthetic, so the probability is a rough guide, not a prediction about a real company or campus. It does not know your branch, college or the job market.

Made by **Aviral Meharishi** · [LinkedIn](https://www.linkedin.com/in/aviralmeharishi/) · aviralmeharishi@gmail.com
