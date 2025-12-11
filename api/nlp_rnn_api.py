from fastapi import FastAPI
from pydantic import BaseModel
from fastai.text.all import load_learner
from pathlib import Path
from typing import List




# Pydantic Models

class TextIn(BaseModel):
    text: str

class LabelProb(BaseModel):
    label: str
    prob: float

class PredictionOut(BaseModel):
    active_labels: List[LabelProb]
    top_k: List[LabelProb]

# Load fastai model once at startup

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_go_emotions_classifier.pkl"
print(f"Loading model from: {MODEL_PATH}")

learn = load_learner(MODEL_PATH)

# Explicit GoEmotions Label list (hopefully matches training order)
labels = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
]

# # robustly extract label vocab as a list of strings
# vocab = learn.dls.vocab

# # if multiple vocabs (e.g., [text_vocab, label_vocab]),
# # assume last one is label vocab
# if isinstance(vocab, (list, tuple)):
#     label_vocab = vocab[-1]
# else:
#     label_vocab = vocab
    
# # convert into plain straings
# labels = [str(o) for o in list(label_vocab)]

# Create FastAPI app

app = FastAPI(title="GoEmotions Classifier API")

@app.get("/")
def root():
    return {"message": "GoEmotions API is running"}

@app.post("/predict", response_model=PredictionOut)
def predict(payload: TextIn):
    """
    Take raw text, return:
    - active_labels: labels with prob >= threshold
    - top_k: top-K labels by probability
    """
    text = payload.text

    # Fastai's MultiCategory prediction:
    # dec: decoded prediction (MultiCategory object, e.g., ['joy', 'admiration'])
    # dec_idx: indices of those labels
    # probs: tensor of probabilities for *all* labels
    dec, dec_idx, probs = learn.predict(text)

    probs = probs.tolist() # conver tensor -> Python list

    # Threshold for which emotions we consider "active"
    threshold = 0.5
    active = [
        LabelProb(label=label, prob=float(p))
        for label, p in zip(labels, probs)
        if p >= threshold
    ]

    # also compute top-k labels
    k = 5
    label_probs = list(zip(labels, probs))
    label_probs.sort(key=lambda x: x[1], reverse=True)
    top_k = [
        LabelProb(label=label, prob=float(p))
        for label, p in label_probs[:k]
    ]

    return PredictionOut(active_labels=active, top_k=top_k)
