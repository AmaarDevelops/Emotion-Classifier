💬 Emotion Classification from Text

Project Overview

This is a full-stack machine learning and Natural Language Processing project that demonstrates the end-to-end development of an emotion classification model and its deployment as a functional web application. The goal is to accurately predict the emotion (e.g., joy, sadness, anger) from a user-provided text input.

This project showcases a complete machine learning pipeline, from data preprocessing and NLP model training to building a backend API and a responsive frontend.

🛠️ Technical Stack & Skills

This project highlights a diverse skill set in both machine learning (NLP) and web development:

Machine Learning and Natural Langauge Processing (ML, NLP):

Languages: Python

Libraries: Scikit-learn, Pandas, NLTK, Matplotlib

Techniques: Natural Language Processing (NLP), Text Vectorization (Bag-of-Words and TF-IDF), Model Evaluation (Accuracy, Confusion Matrix)

Algorithms: Random Forest Classifier, Logistic Regression, Naive Bayes

Deployment (Web Development):

Backend: Flask (Python micro-framework)

Frontend: HTML, CSS, JavaScript

Data Transfer: JSON, RESTful API principles

🧠 Methodology & Project Workflow

Data Preparation: The text data was cleaned through a series of preprocessing steps, including converting to lowercase, removing punctuation, and filtering out common English stopwords.

Text Vectorization: The cleaned text was converted into numerical data using CountVectorizer (Bag-of-Words) and TfidfVectorizer for model training.

Model Training & Evaluation: Multiple classification models were trained and rigorously compared. The Random Forest Classifier with Bag-of-Words achieved the highest accuracy, at 89.16%.

Model Persistence: The best-performing model and its corresponding vectorizer were saved to disk using joblib to allow for efficient loading in the web application.

API Development: A lightweight RESTful API was created using Flask to serve the model. This API accepts new text input via a POST request and returns the predicted emotion.

Frontend Development: A user-friendly web interface was built using HTML, CSS, and JavaScript. The frontend sends the user's text to the Flask API and dynamically displays the result, providing a complete, interactive user experience.

🎯 Key Achievements

Developed a highly accurate NLP model from scratch.

Successfully implemented a full-stack, end-to-end machine learning application.

Demonstrated proficiency in building a web API to serve a machine learning model.

Created a clean and responsive user interface for seamless interaction.

🚀 How to Run the Project

Prerequisites: Ensure you have Python and pip installed.

Clone the Repository: Download the project files.

Install Dependencies: From your terminal, install the required libraries:
pip install Flask Flask-Cors scikit-learn nltk joblib

Download NLTK Data: The Python script handles this automatically, but you may need to run python app.py once to download the necessary files.

Start the Backend Server: In your terminal, navigate to the project directory and run:
python app.py

Launch the Frontend: Open the index.html file in your web browser. You can now type a sentence and get an instant emotion prediction!

💡 Future Enhancements

Train the model on a larger and more diverse dataset.

Explore deep learning models (e.g., RNNs, Transformers) for even higher accuracy.

Add user authentication and a database to store and track past predictions.

Enhance the frontend with a more dynamic display for each emotion.
