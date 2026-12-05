# 🎩 Job Genie

**Placement chances ka andaaza, aur unhe badhane ka 4-week plan.**

### 👉 [Open the live app: job-genie.streamlit.app](https://job-genie.streamlit.app/)

<sub>Free hosting puts the app to sleep when nobody uses it. If you see a "Zzzz" page, click the button and it is back in about a minute.</sub>

[![Live app](https://img.shields.io/badge/Live%20app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://job-genie.streamlit.app/)
[![tests](https://github.com/aviralmeharishi/Job-Genie/actions/workflows/tests.yml/badge.svg)](https://github.com/aviralmeharishi/Job-Genie/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)

[![Job Genie screenshot](assets/screenshot.png)](https://job-genie.streamlit.app/)

## Features

- **Placement probability** from CGPA, 10th/12th marks, aptitude score, internships, projects, certifications, soft skills, extracurriculars and placement training.
- **"Kya karne se farak padega"**: the app re-runs the model with one change at a time (one more project, +10 aptitude, …) and ranks the changes by how much they raise your chance.
- **AI plan**: Gemini turns your profile and your biggest gaps into a 4-week plan in simple Hinglish.
- **Career coach chat** with history.
- **Honest limits**: if an input is outside the range the model was trained on, the app says so.

## Model

| Model | Test ROC-AUC | Test accuracy | Test F1 |
|---|---|---|---|
| Logistic regression | 0.873 | 0.800 | 0.763 |
| **Monotonic gradient boosting (used)** | **0.874** | **0.799** | **0.756** |

- **Data:** Kaggle placement dataset, 10,000 synthetic students (9,928 after removing duplicates), 42% placed.
- **Validation:** 80/20 stratified split, 5-fold CV on the training part, final choice on the held-out 20%.
- **Monotonic:** a higher CGPA, more projects or a better score can never lower the predicted chance.
- **Coverage:** CGPA 6.5–9.1, aptitude 60–90, 10th 55–90, 12th 57–88.

## Fixed in Dec 2026

The first version showed 99.31% for both CGPA 5 and CGPA 9.9. The scaler used in training was never saved, the app sent features in a different order, and the model (`BernoulliNB(binarize=0.1)`) turned every positive number into 1. Now scaling sits inside a saved `Pipeline`, one shared module builds inputs by name for both training and the app, and tests check all of this on every push.

## Project structure

```
app.py              Streamlit app
model_utils.py      features, input building, predict, what-if (used by app and training)
train.py            trains and compares two models, saves the winner
model/              final_model.pkl + metrics.json
data/               training data
tests/              pytest checks (order, monotonicity, sanity)
assets/             screenshot
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py      # the app
python train.py           # retrain the model
pytest -q tests           # run the checks
```

## Limitations

The dataset is synthetic, so the number is a rough guide, not a promise. The model does not know your branch, college or the job market.

---

Made by **Aviral Meharishi** · [LinkedIn](https://www.linkedin.com/in/aviralmeharishi/) · aviralmeharishi@gmail.com
