import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

#data = pd.read_csv(r'C:\Users\Microsoft\Desktop\SPAM\spam.csv')
data = pd.read_csv('spam.csv')



data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham','spam'],['Not Spam','Spam'])

mess = data['Message']
cat = data['Category']

(mess_train,mess_test,cat_train,cat_test) = train_test_split(mess,cat,test_size=0.2)

cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(mess_train)

#creating Model
model = MultinomialNB()
model.fit(features,cat_train)

#testing the model
test_features = cv.transform(mess_test)
print(model.score(test_features,cat_test))

#predicting the output
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

st.title("Spam Detection App")
input_message = st.text_input("Enter a message to check if it's spam or not:")

if st.button("Predict"):
   output = predict(input_message)
   st.markdown(f"The message is classified as: **{output[0]}**")


