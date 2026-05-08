import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()

def preprocess_text(text):

    # Lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    words = text.split()

    cleaned_words = []

    for word in words:

        if word not in stop_words:

            stemmed_word = stemmer.stem(word)

            cleaned_words.append(
                stemmed_word
            )

    cleaned_text = " ".join(
        cleaned_words
    )

    return cleaned_text