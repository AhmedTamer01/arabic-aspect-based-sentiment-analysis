# Arabic Aspect-Based Sentiment Analysis 🧠📝

An advanced Natural Language Processing (NLP) pipeline designed to extract aspect-level sentiments from Arabic text. This project was developed as a competitive entry for the DeepX Hackathon, placing in the **Top 5 out of 150 teams**.

## 🚀 Project Overview

Standard sentiment analysis simply classifies an entire sentence as positive or negative. **Aspect-Based Sentiment Analysis (ABSA)** goes much further by identifying *what* the user is talking about (the aspect) and *how* they feel about it (the sentiment). 

For example, in the review *"The food was amazing but the service was terrible"*, the model detects:
- **Food**: Positive
- **Service**: Negative

This system handles the morphological complexity of the Arabic language, utilizing state-of-the-art transformer models to accurately parse dialects, emojis, and mixed-language reviews.

## ⚙️ Methodology & Architecture

The architecture consists of a multi-stage pipeline:
1. **Data Preprocessing**: Deep cleaning of Arabic text, removing diacritics (tashkeel), handling elongation (tatweel), and normalizing characters using custom regex and unicode functions.
2. **Language Detection & Translation**: Leveraging **NLLB (No Language Left Behind - 600M)** to detect non-Arabic or heavily mixed text and translate it for uniform processing.
3. **Model Fine-Tuning**: The core classification engine is built on top of **AraBERT** (`aubmindlab/bert-base-arabertv02`), fine-tuned specifically on a multi-label classification objective using PyTorch.
4. **Classification Strategy**: The model predicts across 8 predefined aspects (e.g., food, service, price, cleanliness) and assigns a polarity (positive, negative, neutral) to each detected aspect.

## 📊 Dataset

The model was trained and evaluated on the DeepX provided dataset, comprising thousands of annotated restaurant and service reviews. The data includes highly imbalanced real-world text from social media and review platforms.

## 🛠️ Tech Stack & Libraries Used

- **Frameworks:** PyTorch, Transformers (Hugging Face)
- **Models:** AraBERTv02, NLLB-200-Distilled-600M
- **NLP Utilities:** Langdetect, SentencePiece, Sacremoses
- **Data Handling:** Pandas, NumPy
- **Optimization:** AdamW Optimizer, Linear Schedule with Warmup

## 🏆 Key Results

- Successfully handled highly imbalanced and noisy social media text.
- Integrated seamless fallback translation for mixed English/Franco-Arabic reviews.
- Placed in the **Top 5** out of 450+ participants in the DeepX Hackathon.

---
*This repository is part of my AI Engineer / Data Scientist Portfolio.*
