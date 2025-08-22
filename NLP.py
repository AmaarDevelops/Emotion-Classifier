import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import joblib


import os

try:
    # Set the NLTK_DATA path to a common directory in the user's home folder.
    nltk_data_path = os.path.join(os.path.expanduser('~'), 'nltk_data')
    if not os.path.exists(nltk_data_path):
        os.makedirs(nltk_data_path)
    nltk.data.path.append(nltk_data_path)

    print("Attempting to download NLTK data...")

    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True) 
    nltk.download('stopwords', quiet=True)
    print("NLTK data is now downloaded and ready.")
except Exception as e:
    print(f"An error occurred during NLTK setup: {e}")

# Load the dataset
df = pd.read_csv('train.txt', sep=';', header=None, names=['text', 'emotion'])

# Visualization before numerical mapping 
# It's important to visualize the data before converting categorical

plt.figure(figsize=(10, 6))
sns.countplot(y='emotion', data=df, palette='viridis', order=df['emotion'].value_counts().index)
plt.title('Distribution of Emotions')
plt.xlabel('Count')
plt.ylabel('Emotion')







plt.show()


unique_emotions = df['emotion'].unique()
emotion_numbers = {em: i for i, em in enumerate(unique_emotions)}
df['emotion'] = df['emotion'].map(emotion_numbers)

df['text'] = df['text'].apply(lambda x: x.lower())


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

df['text'] = df['text'].apply(remove_punctuation)
df['text'] = df['text'].apply(remove_numbers)
df['text'] = df['text'].apply(remove_emojis)
df['text'] = df['text'].apply(remove_stopwords)

initial_rows = len(df)
df['text'].replace('', np.nan, inplace=True) 
df.dropna(subset=['text'], inplace=True) 
final_rows = len(df)
print(f"Dropped {initial_rows - final_rows} rows with empty text after cleaning.")

x = df['text']
y = df['emotion']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=42)

# Bag of words Naive Bayes

vectorizer_bow = CountVectorizer()
x_train_bow = vectorizer_bow.fit_transform(x_train)
x_test_bow = vectorizer_bow.transform(x_test)

naive_bayes = MultinomialNB()
naive_bayes.fit(x_train_bow, y_train)

y_pred_nb = naive_bayes.predict(x_test_bow)
acc_nb = accuracy_score(y_pred_nb, y_test)
confusion_matrix_nv_bow = confusion_matrix(y_test,y_pred_nb)

print('Acccuracy Naive Bayes :-', acc_nb)
print('Confusion Matrix of naive bayes BOW :-', confusion_matrix_nv_bow)

# TF-IDF Naive Bayes

vectorizer_tf = TfidfVectorizer()
x_train_tf = vectorizer_tf.fit_transform(x_train)
x_test_tf = vectorizer_tf.transform(x_test)

tf_naive = MultinomialNB()
tf_naive.fit(x_train_tf, y_train)

y_pred_model = tf_naive.predict(x_test_tf)
acc_model = accuracy_score(y_pred_model, y_test)
confusion_matrix_tf_nb = confusion_matrix(y_test,y_pred_model)


print('Prediction of TF-IDF Naive bayes :-', y_pred_model)
print('acc model tf-idf :-', acc_model)
print('Confusion matrix of naive bayes TF-IDF :-', confusion_matrix(y_test,y_pred_model))


#Bag of words Logistic Regression

model_lg = LogisticRegression(random_state=42)
model_lg.fit(x_train_bow,y_train)

y_pred_lg_bow = model_lg.predict(x_test_bow)
accuracy_lg_bow = accuracy_score(y_pred_lg_bow,y_test)
confusion_matrix_lg_bow = confusion_matrix(y_test,y_pred_lg_bow)

print('Prediction of Logistic Regression BOW :-', y_pred_lg_bow)
print('Accuracy of logistic regression bow :-',accuracy_lg_bow)
print('Confusion Matrix of Logistic Regression BOW :-',confusion_matrix_lg_bow)


#TF-IDF FOR Logistic Regression

model_lg_tf = LogisticRegression(random_state=42)
model_lg_tf.fit(x_train_tf,y_train)

y_pred_lg_tf = model_lg_tf.predict(x_test_tf)
accuracy_lg_tf = accuracy_score(y_pred_lg_tf,y_test)
confusion_matrix_lg_tf = confusion_matrix(y_test,y_pred_lg_tf)

print('Prediction for LG TF-IDF :-', y_pred_lg_tf)
print('Accuracy for TF-IDF of Logistic Regression :-',accuracy_lg_tf)
print('Confusion Matrix of Logistic Regression TF-IDF :-', confusion_matrix_lg_tf)

#BOW with Random Forest

model_rf = RandomForestClassifier()
model_rf.fit(x_train_bow,y_train)

y_pred_rf_bow = model_rf.predict(x_test_bow)
accuracy_rf_bow = accuracy_score(y_test,y_pred_rf_bow)
confusion_matrix_rf_bow = confusion_matrix(y_test,y_pred_rf_bow)

print('Prediction of random forest Bow :-', y_pred_rf_bow)
print('Accuracy of random forest bow :-', accuracy_rf_bow)
print('Confusion Matrix random forest bow:-',confusion_matrix_rf_bow)

#TF-IDF With Random Forest

model_rf_tf = RandomForestClassifier()
model_rf_tf.fit(x_train_tf,y_train)

y_pred_rf_tf = model_rf_tf.predict(x_test_tf)
accuracy_rf_tf = accuracy_score(y_test,y_pred_rf_tf)
confusion_matrix_rf_tf = confusion_matrix(y_test,y_pred_rf_tf)

print('Y prediction of random forest TF :-',y_pred_rf_tf)
print('Accuracy of Random Forest with TF :-',accuracy_rf_tf)
print('Confusion matrix of random forest TF :-',confusion_matrix_rf_tf)


#  Printing the Results
print('\n1st line (preprocessed):-', df.iloc[0]['text'])
print('Unique Emotions (before mapping):-', unique_emotions)
print('Null Values in the final DataFrame:-', df.isnull().sum())

print('\n ')

print('Final cleaned DataFrame head:')
print(df.head())

#JobLib Dumping

best_model = model_rf
best_vectorizer = vectorizer_bow

joblib.dump(best_model,'emotion_classifier_best_model.joblib')
joblib.dump(best_vectorizer,'bow_vectorizer.joblib')


