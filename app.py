import streamlit as st
from transformers import BartTokenizer, BartForConditionalGeneration


# Load tokenizer and model
tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn')
model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')

# Web Title
st.title("🧠 Text Summarizer using BART")
# Input box
input_text = st.text_area("✍️ Enter your paragraph:", height=100)


# Button
if st.button("🔍 Summarize"):
    if input_text:
        inputs = tokenizer([input_text], max_length=1024, return_tensors='pt', truncation=True)
        summary_ids = model.generate(inputs['input_ids'], max_length=150, min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True)
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        st.subheader("🔹 Summary:")
        st.success(summary)
    else:
        st.warning("Please enter some text to summarize.")