Perfect — here is a fully updated, startup-style README including Option A for the model download section.
You can copy/paste this directly into your README.md.

⸻

🚀 GoEmotions Text Classifier

FastAPI Inference API + Streamlit User Interface

GoEmotions Text Classifier is an end-to-end machine learning application that transforms raw text into structured emotional insights using a fine-tuned FastAI AWD-LSTM model trained on the GoEmotions label set. The system features a production-ready FastAPI backend for serving predictions and a Streamlit-based UI that enables real-time emotion analysis and visualization. This project demonstrates a clean, modern deployment architecture suitable for NLP-driven products such as customer-feedback analytics, sentiment dashboards, conversational intelligence tools, and mental-health tech applications.

⸻

🔽 Download the Model Checkpoint

To run the application, you must download the exported FastAI model checkpoint used by the FastAPI backend.

Download link:
👉 https://drive.google.com/drive/folders/1-3wwZMscKPZPVPMkSUi3nyAHS-CZSmuX?usp=share_link

After downloading, place the file here:

models/best_go_emotions_classifier.pkl

This file is intentionally excluded from the repository due to size limits.

⸻

🌟 Key Features

🔥 Real-Time Emotion Analysis

Predicts across 28 human emotion categories, including joy, gratitude, anger, curiosity, sadness, and more.
Outputs include:
	•	Active emotions (prob ≥ 0.5)
	•	Top-K ranked emotions by probability
	•	Clean JSON responses for easy integration

⸻

⚡ Modern FastAPI Backend

Provides a scalable inference API featuring:
	•	Automatic request validation with Pydantic
	•	Preloaded model for low-latency inference
	•	Interactive API documentation at /docs
	•	Clean separation from UI for flexible deployment

⸻

🎨 Streamlit Frontend UI

A fast, intuitive interface built for demos and stakeholder exploration:
	•	Input any text and generate emotion predictions
	•	Shows active emotions and ranked top-k probabilities
	•	Bar-chart visualization of emotion likelihoods

⸻

🧠 Fine-Tuned NLP Model (FastAI ULMFiT)

This project uses a fine-tuned AWD-LSTM model trained via the ULMFiT approach:
	•	Language model adaptation
	•	Progressive unfreezing
	•	Multi-label emotion classification
	•	Best-performing checkpoint exported for inference

⸻

📁 Project Structure

api/
    nlp_rnn_api.py        # FastAPI backend (model inference)
ui/
    streamlit_app.py      # Streamlit frontend (interactive UI)
models/
    best_go_emotions_classifier.pkl   # Must be downloaded separately
requirements.txt          # Python dependencies
README.md                 # Project documentation


⸻

🚀 Getting Started

1️⃣ Clone the Repository

git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>


⸻

2️⃣ Create & Activate a Virtual Environment

python3 -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows


⸻

3️⃣ Install Dependencies

pip install -r requirements.txt


⸻

▶️ Running the Application

Start the FastAPI Backend

uvicorn api.nlp_rnn_api:app --reload

Backend will run at:

http://127.0.0.1:8000

Explore interactive docs:

http://127.0.0.1:8000/docs


⸻

Launch the Streamlit Frontend

In a second terminal:

streamlit run ui/streamlit_app.py

Streamlit UI will open at:

http://localhost:8501

Enter text → Get predictions → Explore emotional insights.

⸻

🧩 Example API Request

POST /predict

{
  "text": "I am overwhelmed, but hopeful things improve soon."
}

Response:

{
  "active_labels": [
    {"label": "sadness", "prob": 0.82},
    {"label": "nervousness", "prob": 0.71}
  ],
  "top_k": [
    {"label": "sadness", "prob": 0.82},
    {"label": "nervousness", "prob": 0.71},
    {"label": "remorse", "prob": 0.41},
    {"label": "neutral", "prob": 0.19},
    {"label": "joy", "prob": 0.05}
  ]
}


⸻

🏗️ Why This Project Matters

This repository demonstrates how to move an NLP model from research into a production-style environment using:
	•	Exported ML models
	•	Inference servers (FastAPI)
	•	Modern UI frameworks (Streamlit)
	•	Clean, modular architecture

It serves as an ideal template for:
	•	Emotion-aware chatbots
	•	Customer sentiment analytics
	•	Content moderation systems
	•	Wellbeing/mental-health applications
	•	Prototyping and experimentation

⸻

🛠️ Tech Stack
	•	Python 3.10+
	•	FastAPI — backend inference
	•	Streamlit — interactive UI
	•	FastAI 2.7 — model training & export
	•	PyTorch — deep learning backbone
	•	Uvicorn — ASGI server

⸻

📜 License

MIT License — open for personal and commercial use.

