import nltk
import parsivar
import langid
from tkinter import Tk, filedialog
from pathlib import Path
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

def choose_file(title):
    root=Tk()
    root.withdraw()
    path=filedialog.askopenfilename(title=title,filetypes=[("PDF files","*.pdf")])
    root.destroy()
    if not path:
        raise SystemExit("فایلی انتخاب نشد")
    return path

def doc_opener(path):
    text = ""
    reader = PdfReader(path)
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def detect_lang(text):
    result,confidence = langid.classify(text)
    return result

def token_farsi(text):
    normalizer=parsivar.Normalizer()
    tokenizer=parsivar.Tokenizer()
    folder=Path(__file__).resolve().parent
    path=folder / "persian_stopwords.txt"
    if not path.exists():
        path=folder.parent / "stopwords" / "persian_stopwords.txt"
    stop_words=set(normalizer.normalize(w) for w in path.read_text(encoding="utf-8").splitlines())
    text=normalizer.normalize(text)
    tokens=tokenizer.tokenize_words(text)
    filtered=[w for w in tokens if w not in stop_words and w.replace("\u200c","").isalpha()]
    return filtered

def token_eng(text):
    token_eng =nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered = [w.lower() for w in token_eng if w.lower() not in stop_words and w.isalpha()]
    return filtered

def tf_idf(tokens1,tokens2):
    vectorizer = TfidfVectorizer(analyzer=lambda tokens: tokens)
    matrix = vectorizer.fit_transform([tokens1,tokens2])
    return matrix

def cosinos_similarity(matrix):
    score = cosine_similarity(matrix[0:1], matrix[1:2])
    return score[0][0]

stp1 = doc_opener(choose_file("سند اول"))
stp2 = doc_opener(choose_file("سند دوم"))
lang1 = detect_lang(stp1)
lang2 = detect_lang(stp2)

if lang1 != lang2 or lang1 not in ("fa","en"):
    raise SystemExit("هر دو سند باید فارسی یا انگلیسی باشند")

tokenizer_func = token_farsi if lang1 == "fa" else token_eng
tokens1 = tokenizer_func(stp1)
tokens2 = tokenizer_func(stp2)

if not tokens1 or not tokens2:
    raise SystemExit("متنی از فایل استخراج نشد")

matrix = tf_idf(tokens1,tokens2)
stp3 = cosinos_similarity(matrix)
print(stp3)
