import streamlit as st

from model_utils import load_bundle, out_of_range, predict, what_if

st.set_page_config(page_title="Job Genie", page_icon="🎩")



def secret(name, default=None):
    # st.secrets raises if there is no secrets file or the TOML is invalid
    try:
        return st.secrets.get(name, default)
    except Exception as e:
        st.session_state["secrets_error"] = type(e).__name__
        return default


# Tried in order. "gemini-flash-latest" is Google's alias that always points
# to the current Flash model, so it survives model retirements.
MODELS = [m for m in [secret("GEMINI_MODEL"), "gemini-flash-latest", "gemini-2.5-flash"] if m]
TIMEOUT_MS = 25_000
LABELS = {
    "CGPA": "CGPA",
    "Internships": "Internships",
    "Projects": "Projects",
    "Workshops/Certifications": "Workshops / certifications",
    "AptitudeTestScore": "Aptitude score",
    "SoftSkillsRating": "Soft skills rating",
    "SSC_Marks": "10th %",
    "HSC_Marks": "12th %",
}


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_resource
def make_client(key: str):
    from google import genai
    from google.genai import types
    try:
        opts = types.HttpOptions(timeout=TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1))
    except Exception:  # older SDK without retry_options
        opts = types.HttpOptions(timeout=TIMEOUT_MS)
    return genai.Client(api_key=key, http_options=opts)


def get_client():
    # read the key on every run, so a key added later works without a reboot
    key = secret("GOOGLE_API_KEY")
    return make_client(key.strip()) if key else None


def ask_gemini(prompt: str) -> str:
    client = get_client()
    if client is None:
        if st.session_state.get("secrets_error"):
            return ("⚠️ App ke Secrets padhe nahi ja sake. Format check karo: "
                    '`GOOGLE_API_KEY = "your-key"` (quotes ke saath).')
        return "⚠️ AI suggestions band hain: `GOOGLE_API_KEY` secrets mein nahi mila."
    last = None
    for model in MODELS:
        try:
            resp = client.models.generate_content(model=model, contents=prompt)
            if resp.text:
                return resp.text
            last = "empty response"
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
            if "timeout" in last.lower() or "timed out" in last.lower():
                break  # don't keep the user waiting on another model
    return f"⚠️ AI suggestions abhi nahi mil paaye ({last}). Prediction upar sahi hai."


def suggestions_prompt(student, prob, gains):
    lines = "\n".join(f"- {LABELS.get(k, k)}: {v}" for k, v in student.items())
    top = "\n".join(f"- {label}: {d*100:+.1f} points" for label, d in gains[:3])
    return f"""You are a practical career mentor for Indian college students.
Student profile:
{lines}
Model's placement probability: {prob*100:.0f}%.
What the model says would help most:
{top}

Write in simple Hinglish (Roman script, everyday words, not pure Hindi).
Give: 1) a two-line honest read of the profile, 2) a 4-week plan with one
concrete task per week, built around the biggest gaps above, 3) one line of
encouragement. No generic advice that ignores the profile. Use only the
point changes listed above; never promise a final probability. Max 200 words."""


bundle = get_bundle()

st.title("🎩 Job Genie")
st.caption("Placement chances ka andaaza + agle 4 hafton ka plan · An Aviral Meharishi creation")

tab1, tab2 = st.tabs(["📊 Placement check", "🤖 Career coach chat"])

with tab1:
    with st.form("student"):
        c1, c2 = st.columns(2)
        cgpa = c1.number_input("CGPA", 0.0, 10.0, 7.7, 0.1)
        apt = c2.number_input("Aptitude test score (0-100)", 0, 100, 80)
        ssc = c1.number_input("10th % (SSC)", 0.0, 100.0, 70.0, 0.5)
        hsc = c2.number_input("12th % (HSC)", 0.0, 100.0, 73.0, 0.5)
        intern = c1.slider("Internships", 0, 6, 1)
        proj = c2.slider("Projects", 0, 10, 2)
        work = c1.slider("Workshops / certifications", 0, 10, 1)
        soft = c2.slider("Soft skills (out of 5)", 0.0, 5.0, 4.4, 0.1)
        extra = c1.radio("Extracurricular activities?", ["Yes", "No"], index=0, horizontal=True)
        train = c2.radio("Placement training li hai?", ["Yes", "No"], index=0, horizontal=True)
        go = st.form_submit_button("✨ Meri chances dikhao")

    if go:
        student = {
            "CGPA": cgpa, "Internships": intern, "Projects": proj,
            "Workshops/Certifications": work, "AptitudeTestScore": apt,
            "SoftSkillsRating": soft, "ExtracurricularActivities": extra,
            "PlacementTraining": train, "SSC_Marks": ssc, "HSC_Marks": hsc,
        }
        prob = predict(bundle, student)
        msg = f"**Placement probability: {prob*100:.0f}%**"
        (st.success if prob >= 0.5 else st.warning)(
            msg + ("  \nAchhi position hai, isse aur pakka karo." if prob >= 0.5
                   else "  \nAbhi gap hai, par neeche wale steps se ye badhega."))

        far = out_of_range(bundle, student)
        if far:
            notes = ", ".join(f"{LABELS.get(f, f)} {v:g} (data mein {lo:g}-{hi:g})" for f, v, lo, hi in far)
            st.info(f"ℹ️ Ye values training data ki range se bahar hain: {notes}. Inke liye andaaza kam bharosemand hai.")

        gains = what_if(bundle, student)
        st.subheader("Kya karne se sabse zyada farak padega")
        for label, d in gains:
            st.write(f"- **{label}**: {d*100:+.1f} points")

        st.subheader("🧠 AI plan")
        with st.spinner("Plan ban raha hai..."):
            st.markdown(ask_gemini(suggestions_prompt(student, prob, gains)))

    with st.expander("Model ke baare mein"):
        m = bundle["metrics"][bundle["name"]]
        st.write(
            f"Model: `{bundle['name']}` · test ROC-AUC {m['test_roc_auc']} · "
            f"test accuracy {m['test_accuracy']} · F1 {m['test_f1']}. "
            "Dataset synthetic Kaggle placement data hai (10,000 students), "
            "isliye result ek andaaza hai, guarantee nahi.")

with tab2:
    st.write("👋 Jobs, skills, resume ya interview — kuch bhi poochho.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, text in st.session_state.chat:
        st.chat_message(role).markdown(text)
    q = st.chat_input("Jaise: Data analyst ke liye kaunse skills chahiye?")
    if q:
        st.session_state.chat.append(("user", q))
        st.chat_message("user").markdown(q)
        history = "\n".join(f"{r}: {t}" for r, t in st.session_state.chat[-8:])
        prompt = ("You are Job Genie, a friendly career coach for Indian students. "
                  "Answer in simple Hinglish, practical and specific, under 150 words.\n\n"
                  f"Conversation so far:\n{history}\nassistant:")
        with st.spinner("Soch raha hoon..."):
            ans = ask_gemini(prompt)
        st.session_state.chat.append(("assistant", ans))
        st.chat_message("assistant").markdown(ans)
