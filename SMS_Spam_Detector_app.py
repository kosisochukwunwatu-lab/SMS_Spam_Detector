import joblib
import streamlit as st
from text_cleaner import clean_sms  # Required so pickle/joblib can resolve the preprocessor

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("SMS_Spam_Detector_Model.pkl")

model = load_model()
spam_idx = list(model.classes_).index("spam")

st.title("📩 SMS Spam Detector")
st.write("Paste an SMS message below to check whether it is **Spam** or **Ham (legitimate)**.")

# Sidebar threshold control
threshold = st.sidebar.slider(
    "Spam probability threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Lower values catch more spam; higher values reduce false alarms."
)

# Sample buttons for quick testing
col1, col2 = st.columns(2)
if col1.button("Try Spam Example"):
    st.session_state["sms_input"] = (
        "WINNER!! You have been selected to receive a £900 prize reward. "
        "Call 09061701461 now to claim. Valid 12hrs only."
    )
if col2.button("Try Ham Example"):
    st.session_state["sms_input"] = (
        "Hey, are we still meeting at 6 for dinner? Let me know if you're running late."
    )

sms_text = st.text_area(
    "SMS Message",
    key="sms_input",
    height=130,
    placeholder="Type or paste an SMS message here..."
)

if st.button("Analyze Message", type="primary"):
    if not sms_text.strip():
        st.warning("Please enter an SMS message first.")
    else:
        spam_prob = float(model.predict_proba([sms_text])[0][spam_idx])
        is_spam = spam_prob >= threshold

        st.divider()
        if is_spam:
            st.error(f"🚨 **SPAM DETECTED** ({spam_prob:.1%} spam probability)")
        else:
            st.success(f"✅ **HAM — Legitimate Message** ({spam_prob:.1%} spam probability)")

        st.progress(spam_prob)

        with st.expander("See preprocessed text fed to the model"):
            st.code(clean_sms(sms_text) or "(empty after stopword removal)")