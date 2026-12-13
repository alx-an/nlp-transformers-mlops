"""Задания 1–9. Вывод матрицы и результатов сохраняется рядом с программой."""

import csv, json, random, os
from pathlib import Path
import nltk
from nltk.corpus import brown, names, movie_reviews, stopwords
from nltk.stem import (
    PorterStemmer,
    LancasterStemmer,
    SnowballStemmer,
    WordNetLemmatizer,
)
from nltk.tokenize import RegexpTokenizer, WordPunctTokenizer
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from gensim import corpora, models

out = Path(__file__).parent
r = {}
text = "Dr. Green can't attend today. She'll join the 3.30 train!"
r["1"] = dict(
    text=text,
    sentence=nltk.sent_tokenize(text),
    word=nltk.word_tokenize(text),
    punct=WordPunctTokenizer().tokenize(text),
)
words = [
    "calves",
    "studies",
    "studying",
    "running",
    "better",
    "leaves",
    "relational",
    "went",
]
r["2"] = [
    [
        w,
        *[
            s.stem(w)
            for s in [PorterStemmer(), LancasterStemmer(), SnowballStemmer("english")]
        ],
    ]
    for w in words
]
lemma = WordNetLemmatizer()
r["3"] = [[w, lemma.lemmatize(w, "n"), lemma.lemmatize(w, "v")] for w in words]
words = brown.words()[:1000]
chunks = [" ".join(words[i : i + 100]) for i in range(0, 1000, 100)]
r["4"] = [s[:50] for s in chunks]
vector = CountVectorizer()
matrix = vector.fit_transform(chunks)
vocab = vector.get_feature_names_out()
with (out / "bag-of-words.csv").open("w", encoding="utf-8-sig", newline="") as fp:
    writer = csv.writer(fp)
    writer.writerow(["chunk", *vocab])
    for i, row in enumerate(matrix.toarray()):
        writer.writerow([i + 1, *row])
freq = matrix.toarray().sum(0)
r["5"] = dict(
    shape=matrix.shape,
    nonzero=matrix.nnz,
    top=[
        [vocab[i], int(freq[i]), matrix.toarray()[:, i].tolist()]
        for i in freq.argsort()[-5:][::-1]
    ],
)
cats = [
    "sci.space",
    "rec.sport.hockey",
    "comp.graphics",
    "rec.autos",
    "talk.politics.guns",
]
data = fetch_20newsgroups(
    subset="train",
    categories=cats,
    remove=("headers", "footers", "quotes"),
    data_home=os.getenv("SCIKIT_LEARN_DATA"),
)
pipe = make_pipeline(CountVectorizer(), TfidfTransformer(), MultinomialNB()).fit(
    data.data, data.target
)
questions = [
    "The spacecraft reached lunar orbit.",
    "The goalie stopped the puck.",
    "This rendering algorithm shades polygons.",
    "My car needs a new transmission.",
    "The proposed gun law restricts firearms.",
]
r["6"] = dict(
    classes=data.target_names,
    count=len(data.data),
    examples=list(
        zip(questions, [data.target_names[i] for i in pipe.predict(questions)])
    ),
)
# Отдельная оценка на стандартном тесте. Векторизаторы уже обучены.
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

test_news = fetch_20newsgroups(
    subset="test",
    categories=cats,
    remove=("headers", "footers", "quotes"),
    data_home=os.getenv("SCIKIT_LEARN_DATA"),
)
pred_news = pipe.predict(test_news.data)
r["6"]["test"] = dict(
    count=len(pred_news),
    accuracy=accuracy_score(test_news.target, pred_news),
    macro_f1=f1_score(test_news.target, pred_news, average="macro"),
    confusion=confusion_matrix(test_news.target, pred_news).tolist(),
)
rows = [
    (name.lower(), c) for c in ["male", "female"] for name in names.words(c + ".txt")
]
# Одно написание имени целиком попадает в одну часть выборки.
unique = sorted({name for name, c in rows})
random.Random(41).shuffle(unique)
train_names = set(unique[: int(len(unique) * 0.8)])
probes = ["Ilariona", "Marvik", "Terenia", "Alverik"]
r["7"] = []
for n in range(1, 6):

    def feature(name):
        return {"suffix": name.lower()[-n:]}

    tr = [(feature(w), c) for w, c in rows if w in train_names]
    te = [(feature(w), c) for w, c in rows if w not in train_names]
    model = nltk.NaiveBayesClassifier.train(tr)
    r["7"].append(
        dict(
            n=n,
            accuracy=nltk.classify.accuracy(model, te),
            probes={w: model.classify(feature(w)) for w in probes},
            train=len(tr),
            test=len(te),
        )
    )


def features(tokens):
    return {w.lower(): True for w in tokens if w.isalpha()}


tr, te = [], []
for label in movie_reviews.categories():
    keys = list(movie_reviews.fileids(label))
    random.Random(41).shuffle(keys)
    split = int(0.8 * len(keys))
    for i, key in enumerate(keys):
        (tr if i < split else te).append((features(movie_reviews.words(key)), label))
model = nltk.NaiveBayesClassifier.train(tr)
manual = [
    "A charming and beautiful film with wonderful performances.",
    "The boring plot and awful acting ruined the evening.",
    "A slow opening leads to a delightful final scene.",
]
r["8"] = dict(
    train=len(tr),
    test=len(te),
    accuracy=nltk.classify.accuracy(model, te),
    words=[k for k, v in model.most_informative_features(20)],
    examples=[],
)
for txt in manual:
    p = model.prob_classify(features(nltk.word_tokenize(txt)))
    r["8"]["examples"].append([txt, p.max(), p.prob("pos"), p.prob("neg")])
tokenizer = RegexpTokenizer(r"[A-Za-z]+")
stem = SnowballStemmer("english")
stop = set(stopwords.words("english"))
sentences = nltk.sent_tokenize((out / "lab02_data.txt").read_text(encoding="utf8"))
tokens = [
    [stem.stem(w) for w in tokenizer.tokenize(s.lower()) if w not in stop]
    for s in sentences
]
dictionary = corpora.Dictionary(tokens)
lda = models.LdaModel(
    [dictionary.doc2bow(t) for t in tokens],
    num_topics=2,
    id2word=dictionary,
    passes=25,
    random_state=41,
)
r["9"] = [[[w, float(p)] for w, p in lda.show_topic(i, topn=5)] for i in range(2)]
(out / "nlp-results.json").write_text(
    json.dumps(r, indent=2, ensure_ascii=False), encoding="utf8"
)
print("Brown / CountVectorizer")
print("chunk", *vocab)
for i, row in enumerate(matrix.toarray(), 1):
    print(i, *row)
print(json.dumps(r, ensure_ascii=False, indent=2))
