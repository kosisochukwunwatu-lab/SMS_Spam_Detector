# text_cleaner.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
stop_words.discard("not")
ps = PorterStemmer()


def clean_sms(text: str) -> str:
  text = re.sub("[^a-zA-Z]", " ", str(text))
  words = text.lower().split()
  words = [ps.stem(w) for w in words if w not in stop_words]
  return " ".join(words)