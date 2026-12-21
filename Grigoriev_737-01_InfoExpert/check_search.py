"""Проверка лексической части 04_rag на опубликованном каталоге."""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
QUESTIONS = (
    "Как скопировать файл из базы данных?",
    "Как удалить файл?",
    "Как объявить переменную?",
    "Как создать журнал?",
    "Как переименовать файл?",
)


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("_", " ")).strip()


def main():
    path = ROOT / "data/metadata/final_document_catalog.json"
    docs = json.loads(path.read_text(encoding="utf-8-sig"))
    titles = [" ".join(map(normalize, d["Названия"])) for d in docs]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, norm="l2"
    )
    matrix = vectorizer.fit_transform(titles)
    print(f"Статей {matrix.shape[0]}, признаков {matrix.shape[1]}")
    for question in QUESTIONS:
        query = vectorizer.transform([normalize(question)])
        scores = (matrix @ query.T).toarray().ravel()
        i = np.argsort(-scores)[0]
        print(question)
        if scores[i] <= 0:
            print("  Совпадений нет")
            continue
        print(f"  {docs[i]['Страница']} · {docs[i]['Названия'][0]} · {scores[i]:.4f}")


if __name__ == "__main__":
    main()
