#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_vector_db.py — сборка векторной базы по всем документам папки ./данные.

Зачем нужен: ноутбук показывает механику построчно на одном документе,
а этот скрипт — «рабочая обвязка»: одной командой пересобирает картотеку
по ВСЕМ файлам корпуса (TXT, PDF, DOCX и старый DOC, включая подпапки).

Запуск (из папки задания_2_локальный_rag):
    python build_vector_db.py
"""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

# Страховка для Windows с 8 ГБ ОЗУ: OpenBLAS (внутри numpy) может упасть
# с "Memory allocation failed", выделяя память под потоки. До тяжёлых импортов.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pypdf import PdfReader
from docx import Document                          # python-docx: чтение .docx
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm

# --- настройки (совпадают с ноутбуком) ---
DATA = Path("данные")                                   # корпус документов (ищет и в подпапках)
DB_PATH = "./chroma_db"                                 # где живёт векторная база
COLLECTION = "clinical_guidelines"                      # имя коллекции («картотека»)
CHUNK_SIZE, OVERLAP = 1000, 200                         # размер чанка и перекрытие
EMB_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"     # модель эмбеддингов (CPU, ~0,5 ГБ)


def split_text_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Чанкинг с перекрытием, разрез по границам абзацев/предложений.
    Та же функция, что в ноутбуке, — дублируем: скрипт должен
    работать автономно, без импорта из ноутбука."""
    if not text:
        return []
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = start + chunk_size                            # кандидат на конец чанка
        if end < n:
            paragraph_end = text.rfind("\n\n", start + chunk_size // 2, end + 100)  # конец абзаца
            if paragraph_end != -1 and paragraph_end > start:
                end = paragraph_end + 2
            else:
                sentence_end = text.rfind(".", start + chunk_size // 2, end + 100)    # конец предложения
                if sentence_end != -1 and sentence_end > start:
                    end = sentence_end + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = end - overlap                               # шаг назад — перекрытие
    return chunks


def read_any(path: Path) -> str:
    """Читает документ в текст: TXT напрямую, PDF — снятием текстового слоя,
    DOCX — через python-docx, старый DOC — через внешний конвертер (см. read_doc)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        doc = Document(str(path))                 # абзацы Word-документа
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if suffix == ".doc":
        return read_doc(path)
    return path.read_text(encoding="utf-8")


def read_doc(path: Path) -> str:
    """Старый бинарный .doc (Word 97–2003) — не архив, как .docx, поэтому
    читаем через внешний конвертер. Пробуем по очереди:
    antiword → catdoc → LibreOffice → Microsoft Word (Windows).
    Если ничего нет — понятная ошибка с инструкцией."""
    for tool in ("antiword", "catdoc"):                      # лёгкие конвертеры (Linux/macOS)
        exe = shutil.which(tool)
        if exe:
            out = subprocess.run([exe, str(path)], capture_output=True)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.decode("utf-8", errors="replace")
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:                                              # LibreOffice (есть и под Windows)
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([soffice, "--headless", "--convert-to", "txt:Text",
                            "--outdir", tmp, str(path)], capture_output=True, timeout=120)
            txt = Path(tmp, path.stem + ".txt")
            if txt.exists():
                return txt.read_text(encoding="utf-8", errors="replace")
    try:                                                     # Windows с установленным Word
        import win32com.client
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        try:
            doc = word.Documents.Open(str(path.resolve()))
            text = doc.Content.Text
            doc.Close(False)
        finally:
            word.Quit()
        return text
    except Exception:
        pass
    raise RuntimeError(
        f"Не смог прочитать {path.name}: старый формат .doc требует конвертер. "
        f"Установите LibreOffice (бесплатно, https://www.libreoffice.org/download/) "
        f"или antiword/catdoc, либо пересохраните файл как .docx и повторите сборку.")


def main():
    files = sorted([*DATA.rglob("*.txt"), *DATA.rglob("*.pdf"),
                    *DATA.rglob("*.docx"), *DATA.rglob("*.doc")])
    # В общем репозитории эти материалы относятся к работе Абрамова.
    course_dir = DATA / "клинические_рекомендации"
    files = [f for f in files
             if f != course_dir / "Abramov_A_I_календарь_эпидсезона.txt"
             and course_dir / "мои_данные" not in f.parents]
    if not files:
        print(f"В папке {DATA} не найдено ни одного .txt, .pdf, .docx или .doc — "
              f"положите документы и повторите.")
        sys.exit(1)
    print(f"Найдено документов: {len(files)}")

    client = chromadb.PersistentClient(path=DB_PATH)
    # пересобираем коллекцию с нуля: удаляем старую (если была) и создаём чистую
    try:
        client.delete_collection(COLLECTION)
        print(f"Старая коллекция {COLLECTION} удалена (пересборка с нуля)")
    except Exception:
        pass
    collection = client.get_or_create_collection(COLLECTION)

    print(f"Загружаю модель эмбеддингов {EMB_MODEL} (первый запуск скачает ~0,5 ГБ)...")
    model = SentenceTransformer(EMB_MODEL)

    total_chunks = 0
    for f in tqdm(files, desc="Документы"):
        try:
            text = read_any(f)
        except Exception as e:
            print(f"  ! {f.name}: {e}")
            continue
        if len(text.strip()) < 50:
            print(f"  ! {f.name}: текста почти нет ({len(text)} символов) — если это PDF, "
                  f"похоже на скан без текстового слоя (нужен OCR); если DOCX/DOC — "
                  f"файл пуст или не прочитался. Пропускаю.")
            continue
        chunks = split_text_into_chunks(text)
        # normalize_embeddings=True: векторы приводим к длине 1 — тогда дистанция
        # в Chroma (L2²) лежит в диапазоне 0..4 и порог отказа 1.2 осмыслен
        embs = model.encode(chunks, normalize_embeddings=True).tolist()
        collection.add(
            ids=[f"{f.stem}__{i}" for i in range(len(chunks))],   # уникальный id чанка
            embeddings=embs,
            documents=chunks,
            metadatas=[{"source": f.name}] * len(chunks),         # откуда чанк — для цитат
        )
        total_chunks += len(chunks)
        print(f"  + {f.name}: {len(text)} символов → {len(chunks)} чанков")

    metas = collection.get()["metadatas"] or []
    sources = sorted({m["source"] for m in metas})
    print(f"\nГотово: коллекция '{COLLECTION}' в {DB_PATH}")
    print(f"Документов в базе: {len(sources)}, чанков: {collection.count()}")
    print("Файлы:", ", ".join(sources))
    print("Теперь можно работать с ноутбуком и ассистентом (rag_assistant.py).")


if __name__ == "__main__":
    main()
