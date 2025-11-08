
import streamlit as st
import joblib
import numpy as np
import onnxruntime as ort
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==============================
# ✅ 1. Load TF-IDF Model
# ==============================
@st.cache_resource
def load_tfidf():
    model = joblib.load("models/tfidf/tfidf_model.joblib")
    vectorizer = joblib.load("models/tfidf/tfidf_vectorizer.joblib")
    return model, vectorizer

# ==============================
# ✅ 2. Load BiLSTM Lite (TFLite version)
# ==============================
@st.cache_resource
def load_bilstm_lite():
    interpreter = tf.lite.Interpreter(model_path="models/bilstm_lite/bilstm_model.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    tokenizer = joblib.load("models/bilstm_lite/tokenizer.joblib")
    labels = joblib.load("models/bilstm_lite/labels.joblib")["classes"]
    return interpreter, input_details, output_details, tokenizer, labels

def predict_bilstm_tflite(interpreter, input_details, output_details, tokenizer, text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=50, padding='post')
    padded = padded.astype(np.int32)
    interpreter.set_tensor(input_details[0]['index'], padded)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])[0]
    return preds

# ==============================
# ✅ 3. Load TinyBERT ONNX Model
# ==============================
@st.cache_resource
def load_tinybert():
    session = ort.InferenceSession("models/tinybert/tinybert_quant.onnx")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("models/tinybert")
    label_encoder = joblib.load("models/tinybert/labels.joblib")
    return session, tokenizer, label_encoder["classes"]

# ==============================
# 🎛️ Streamlit UI 
# ==============================
st.title("🤖 Customer Intent Classification (TF-IDF | BiLSTM | TinyBERT)")

model_choice = st.radio("Choose a model:", 
                        ["TF-IDF + Logistic Regression", "BiLSTM (TFLite)", "TinyBERT (ONNX)"])

user_input = st.text_area("Enter customer message:", height=120)

if st.button("Predict"):
    if not user_input.strip():
        st.warning("⚠ Please enter some text!")
    else:
        if model_choice == "TF-IDF + Logistic Regression":
            model, vectorizer = load_tfidf()
            x = vectorizer.transform([user_input])
            st.success(f"✅ Predicted Intent: **{model.predict(x)[0]}**")

        elif model_choice == "BiLSTM (TFLite)":
            interpreter, input_details, output_details, tokenizer, labels = load_bilstm_lite()
            probs = predict_bilstm_tflite(interpreter, input_details, output_details, tokenizer, user_input)
            st.success(f"✅ Predicted Intent: **{labels[np.argmax(probs)]}**")

        else:
            session, tokenizer, labels = load_tinybert()
            inputs = tokenizer(user_input, return_tensors="np", padding="max_length", truncation=True, max_length=64)
            outputs = session.run(None, {
                "input_ids": inputs["input_ids"], 
                "attention_mask": inputs["attention_mask"]
            })
            st.success(f"✅ Predicted Intent: **{labels[int(np.argmax(outputs[0]))]}**")
