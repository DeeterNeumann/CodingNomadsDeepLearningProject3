import streamlit as sl
import requests
import pandas as pd

# URL of FastAPI prediction endpoint
API_URL = "http://127.0.0.1:8000/predict"

# Basic page config
sl.set_page_config(
    page_title="GoEmotions Text Classifier",
    layout="centered"
)

sl.title("GoEmotions Text Emotion Classifier")
sl.write(
    "Enter some text, have your emotions predicted."
)

# test input area
user_text = sl.text_area(
    "Text to analyze",
    height=150,
    placeholder="e.g., I'm feeling nervous about my emotions being analyzed."
)

sl.caption(
    "The backend currently uses a probability threshold of 0.5 to decide which "
    "emotions are 'active'."
)

if sl.button("Analyze"):
    if not user_text.strip():
        sl.warning("Please enter some text before analyzing")
    else:
        with sl.spinner("Calling the model..."):
            try:
                #send requet to FastAPI
                resp = requests.post(API_URL, json={"text": user_text})
            except Exception as e:
                sl.error(f"Error connectiong to API: {e}")
            else:
                if resp.status_code != 200:
                    sl.error(f"API returned status {resp.status_code}: {resp.text}")
                else:
                    data = resp.json()
                    active = data.get("active_labels", [])
                    top_k = data.get("top_k", [])

                    sl.subheader("Active Emotions (probability >/= 0.5)")
                    if active:
                        for lp in active:
                            sl.write(f"- **{lp['label']}**: {lp['prob']:.3f}")
                    else:
                        sl.write("_No emotions passed the threshold._")
                    sl.subheader("Top Emotions (highest probabilities)")
                    if top_k:
                        # show as text
                        for lp in top_k:
                            sl.write(f"- **{lp['label']}**: {lp['prob']:.3f}")
                        
                        # bar chart for top_k
                        sl.markdown("#### Top emotions chart")
                        df = pd.DataFrame({
                            "Emotion": [lp["label"] for lp in top_k],
                            "Probability": [lp["prob"] for lp in top_k],
                        }).set_index("Emotion")
                        sl.bar_chart(df)
                    else:
                        sl.write("_No top-k predictions returned._")
