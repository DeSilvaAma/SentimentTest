import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import re
import emoji
import torch.nn.functional as F

# -----------------------------
# 1. Text cleaning function
# -----------------------------
def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'^[^a-zA-Z]+', '', text)
    text = re.sub(r'\s*[\*\-+•]\s*', '. ', text)
    text = re.sub(r'\.{2,}', '.', text)
    text = emoji.replace_emoji(text, replace='')
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -----------------------------
# 2. Load model & tokenizer
# -----------------------------
model_path = "sentiment_model\sentiment_model"  # relative path to downloaded model
device = torch.device('cpu')     # force CPU

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.to(device)
model.eval()

# Classes mapping
class_names = {0: "negative", 1: "neutral", 2: "positive"}

# -----------------------------
# 3. Prediction function
# -----------------------------
def predict_sentiment(text):
    text = clean_text(text)
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=128,
        return_tensors='pt'
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1).squeeze().tolist()
    
    result = {class_names[i]: round(prob, 4) for i, prob in enumerate(probs)}
    return result

# -----------------------------
# 4. Streamlit UI
# -----------------------------
st.title("Sentiment Analysis")
st.write("Enter text below to get sentiment probabilities:")

user_input = st.text_area("Text", "")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text!")
    else:
        predictions = predict_sentiment(user_input)
        st.subheader("Predicted Probabilities:")
        st.json(predictions)
        predicted_class = max(predictions, key=predictions.get)
        st.success(f"Predicted Sentiment: {predicted_class}")
