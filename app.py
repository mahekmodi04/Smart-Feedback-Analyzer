import streamlit as st
import pandas as pd
from textblob import TextBlob
from dotenv import load_dotenv
import requests
import os

from wordcloud import WordCloud
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO

# Load environment variables
load_dotenv()

# Set page title
st.set_page_config(page_title="Feedback Analyzer", layout="centered")
st.title("📝 IntelliFeedback: Smart Feedback Analyzer")

# Upload CSV file
uploaded_file = st.file_uploader("Upload your Feedback CSV file", type="csv")

# Sentiment analysis function
def analyze_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0.2:
        return "Positive"
    elif polarity < -0.2:
        return "Negative"
    else:
        return "Neutral"

# Generate summary using Groq API (OpenAI-compatible)
def generate_summary(feedback_list):
    text = "\n".join(feedback_list)

    prompt = (
        f"The following is user feedback collected from a survey:\n\n{text}\n\n"
        "Please do the following:\n"
        "1. Summarize the most common issues and positive feedback in 4-6 bullet points.\n"
        "2. At the end, provide **3 specific and actionable suggestions** to improve the product based on this feedback.\n"
    )

    api_key = st.secrets["GROQ_API_KEY"]
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    body = {
        "model": "llama3-70b-8192",
        "messages": [
            {"role": "system", "content": "You are an expert product feedback analyst."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7
    }

    response = requests.post(url, headers=headers, json=body)

    if response.status_code == 200:
        return response.json()['choices'][0]['message']['content'].strip()
    else:
        st.error(f"❌ Error {response.status_code}: {response.text}")
        return ""

# Generate PDF from summary text
def generate_pdf(summary_text):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()
    elements = []

    for line in summary_text.split("\n"):
        elements.append(Paragraph(line, styles['Normal']))
        elements.append(Spacer(1, 12))

    doc.build(elements)
    buffer.seek(0)
    return buffer

# Main logic
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### ✅ Uploaded Feedback Data")
    st.dataframe(df.head())

    # Let user select feedback column
    st.write("### 🛠️ Select Feedback Column")
    feedback_col = st.selectbox("Choose the column containing feedback/comments:", df.columns)

    # Let user optionally select name column (or None)
    st.write("### 🧾 Optional: Select Name Column")
    name_col = st.selectbox("Choose the column with names (optional):", ["None"] + list(df.columns))

    # Sentiment analysis
    df['Sentiment'] = df[feedback_col].astype(str).apply(analyze_sentiment)

    st.write("### 💬 Sentiment Analysis")
    if name_col != "None":
        st.dataframe(df[[name_col, feedback_col, 'Sentiment']])
    else:
        st.dataframe(df[[feedback_col, 'Sentiment']])

    # Sentiment distribution chart
    st.write("### 📊 Sentiment Distribution")
    sentiment_counts = df['Sentiment'].value_counts()
    st.bar_chart(sentiment_counts)

    # ✅ Word Cloud - Updated and Safe
    st.write("### ☁️ Word Cloud of Feedback")
    if df[feedback_col].dtype == "object" and df[feedback_col].str.len().mean() > 10:
        all_text = " ".join(df[feedback_col].dropna().astype(str).tolist())
        if all_text.strip():
            wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)
            fig, ax = plt.subplots()
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis("off")
            st.pyplot(fig)
        else:
            st.warning("The selected column doesn't contain enough text for a word cloud.")
    else:
        st.warning("Please select a valid feedback or comment column to display the word cloud.")

    # AI summary + download PDF
    if st.button("🧠 Generate AI Summary"):
        with st.spinner("Analyzing with Groq (LLaMA3)..."):
            summary = generate_summary(df[feedback_col].astype(str).tolist())
        st.write("### 🤖 AI Summary & Recommendations")
        st.markdown(summary)

        st.success("✅ Summary generated successfully!")

        pdf_file = generate_pdf(summary)
        st.download_button(
            label="📄 Download Summary as PDF",
            data=pdf_file,
            file_name="feedback_summary.pdf",
            mime="application/pdf"
        )

    # Footer Branding
    st.markdown("---")
    st.markdown("🔧 *App built by **Mahek** 💡*")
