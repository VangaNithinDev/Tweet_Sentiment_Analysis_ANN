# ✦ Twitter Sentiment Analysis using Artificial Neural Networks

An AI-powered web application that analyzes tweets and classifies their sentiment into **Positive, Negative, or Neutral** using a trained Artificial Neural Network (ANN).

Built with Python, TensorFlow, and Streamlit, this application provides an interactive interface for analyzing tweet sentiment and exploring prediction probabilities.

---

## 🚀 Project Overview

Social media platforms generate massive amounts of user opinions every day. Understanding these opinions can help organizations identify customer satisfaction, public reactions, and emerging trends.

This project uses Natural Language Processing (NLP) and Deep Learning to automatically identify the sentiment expressed in a tweet.

The application accepts raw tweet text and predicts one of three sentiment categories:

- 🔴 **Negative** – Expresses dissatisfaction, criticism, or negative emotions.
- 🟡 **Neutral** – Expresses information or opinions without strong positive or negative emotions.
- 🟢 **Positive** – Expresses happiness, satisfaction, or positive emotions.

## ✨ Features

- **Three-Class Sentiment Classification:** Predicts Positive, Negative, and Neutral sentiment.
- **ANN-Based Prediction:** Uses a trained Artificial Neural Network model.
- **Text Preprocessing:** Uses the model's integrated TextVectorization layer to process raw tweet text.
- **Prediction Confidence:** Displays the probability score for each sentiment class.
- **Interactive Dashboard:** Clean and responsive Streamlit interface.
- **Prediction History:** Maintains a history of recent sentiment analyses.
- **CSV Export:** Download prediction history for further analysis.
- **Sample Tweets:** Test the application using predefined examples.

## 🧠 Model Architecture

The project uses an Artificial Neural Network (ANN) for sentiment classification.

The model architecture includes:

1. **TextVectorization:** Converts raw text into numerical sequences.
2. **Embedding Layer:** Learns dense vector representations of words.
3. **Global Pooling Layer:** Extracts meaningful information from word embeddings.
4. **Dense Layers:** Learn patterns associated with different sentiment classes.
5. **Output Layer:** Produces probabilities for the three sentiment categories using Softmax.

The trained model is saved in Keras format (`model.keras`) and loaded by the Streamlit application.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| NLP | TextVectorization |
| Data Processing | NumPy, Pandas |
| Visualization | Streamlit Charts |
| Web Application | Streamlit |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
Twitter-Sentiment-Analysis/
│
├── app.py
├── app_alternative.py
├── model.keras
├── model.pkl
├── requirements.txt
└── README.md
```

**File descriptions:**

- `app.py` – Main Streamlit application (Sentiment AI Studio).
- `app_alternative.py` – Alternative Streamlit application (TweetPulse Analytics).
- `model.keras` – Trained ANN model used for sentiment prediction.
- `model.pkl` – Additional project artifact.
- `requirements.txt` – Python dependencies.
- `README.md` – Project documentation.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Twitter-Sentiment-Analysis.git
```

### 2. Navigate to the Project Directory

```bash
cd Twitter-Sentiment-Analysis
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Run the Application

For the main application:

```bash
python -m streamlit run app.py
```

For the alternative application:

```bash
python -m streamlit run app_alternative.py
```

The application will open in your browser.

## 📊 How to Use

1. Open the Streamlit application.
2. Enter a tweet in the text input area or select a sample tweet.
3. Click **Analyze Sentiment**.
4. View the predicted sentiment.
5. Explore the probability scores for all three sentiment classes.
6. Review recent predictions.
7. Download the prediction history as a CSV file if required.

## ☁️ Deployment on Streamlit Community Cloud

1. Push your project files to a GitHub repository.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Sign in using your GitHub account.
4. Select **Create app**.
5. Choose your repository and branch.
6. Set the main file path to `app.py`.
7. In Advanced Settings, select a compatible Python version (Python 3.11).
8. Deploy the application.

To deploy the alternative design, create another Streamlit app using `app_alternative.py` as the main file.

**Important:** Ensure `model.keras` and `requirements.txt` are available in the repository. The model file must be in the same directory as the application unless you modify the model path.

## 📌 Future Improvements

- Expand the model with additional deep learning architectures such as LSTM and GRU.
- Improve model performance through hyperparameter tuning.
- Introduce batch sentiment analysis for multiple tweets.
- Add sentiment trend visualizations.
- Integrate real-time social media data for sentiment monitoring.

## 👨‍💻 Author

**Vanga Nithin Dev**

- GitHub: [Your GitHub Profile](https://github.com/YOUR_USERNAME)
- LinkedIn: [Your LinkedIn Profile](https://www.linkedin.com/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Built with Python, TensorFlow, and Streamlit.**
