from flask import Flask,request,render_template,jsonify
import joblib
import os
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from flask_cors import CORS


try:
    nltk.data.find('corpora/stopwords')
    print('NLTK data is already download')
except nltk.downloader.DownloadError:
    print('Downloading Nltk daata..')
    nltk.download('stopwords')
    nltk.download('punkt')
    print('NLTK data downloaded')


def remove_punctuation(txt):
    return txt.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(txt):
    return "".join([i for i in txt if not i.isdigit()])

def remove_emojis(txt):
    return txt.encode('ascii', 'ignore').decode('ascii')

def remove_stopwords(txt):
    stop_words = set(stopwords.words('english'))
    try:
        words = word_tokenize(txt)
    except TypeError as e:
        print(f"Skipping row due to TypeError: {e}")
        return "" 
    
    cleaned_words = [word for word in words if word not in stop_words]
    return ' '.join(cleaned_words)   


app=Flask(__name__)
CORS(app)

try:
    vectorizer = joblib.load('bow_vectorizer.joblib')
    model = joblib.load('emotion_classifier_best_model.joblib')
    print('Models loaded successfully')
except OSError as e:
    print(f"error looking models :- {e}")
    model,vectorizer = None,None

emotion_labels = ['sadness','anger','love','surprise','fear','joy']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict',methods=['POST'])
def predict():
    if not model or not vectorizer:
        return jsonify({'error' : 'Models file not found'})
    
    data = request.get_json(force=True)
    text_input = data.get('text','')

    if not text_input:
        return jsonify({'error' : 'no Text input'}) , 400
    
    try:
        preprocessed_text = remove_punctuation(text_input)
        preprocessed_text = remove_emojis(text_input)
        preprocessed_text = remove_stopwords(text_input)
        preprocessed_text = remove_numbers(text_input)

        vectorized_text = vectorizer.transform([preprocessed_text])

        prediction_index = model.predict(vectorized_text)[0]

        prediction_emotion = emotion_labels[prediction_index]

        return jsonify({'emotion' : prediction_emotion})
    except Exception as e:
        return jsonify({'error' : str(e)}),500
    
if __name__ == '__main__':
    app.run(debug=True)
    

