#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_vector_db.py — сборка векторной базы по всем документам папки ./данные/свои_документы.

Зачем нужен: ноутбук показывает механику построчно на одном документе,
а этот скрипт — «рабочая обвязка»: одной командой пересобирает картотеку
по файлам выбранного корпуса (TXT, PDF, DOCX и старый DOC, включая подпапки).

Запуск (из папки задания_2_локальный_rag):
    python build_vector_db.py
"""

from pathlib import Path
import os
import re
import hashlib
import shutil
import subprocess
import tempfile

# Страховка для Windows с 8 ГБ ОЗУ: OpenBLAS (внутри numpy) может упасть
# с "Memory allocation failed", выделяя память под потоки. До тяжёлых импортов.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from pypdf import PdfReader
from docx import Document                          # python-docx: чтение .docx
from sentence_transformers import SentenceTransformer
import chromadb

# --- настройки (совпадают с ноутбуком) ---
DATA = Path("данные/свои_документы")                                   # корпус документов (ищет и в подпапках)
DB_PATH = "./chroma_db"                                 # где живёт векторная база
COLLECTION = "clinical_guidelines_loginov"                      # имя коллекции («картотека»)
CHUNK_SIZE, OVERLAP = 1000, 200                         # размер чанка и перекрытие
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
LOCAL_MODEL = Path("models") / MODEL_NAME
EMB_MODEL = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else "sentence-transformers/" + MODEL_NAME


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


def fragments(path, model):
    """Фрагменты PDF хранят номер страницы и помещаются в окно MiniLM."""
    if path.suffix.lower() != ".pdf":
        for chunk in split_text_into_chunks(read_any(path)):
            yield chunk, {"source": path.name}
        return

    # Оставляем место для служебных токенов. Шаг учитывает перекрытие.
    limit = model.max_seq_length - 2
    overlap = min(24, limit // 4)
    for page_num, page in enumerate(PdfReader(path).pages, 1):
        content = page.extract_text() or ""
        content = re.sub(r"^\s*\d+\s*\n", "", content)
        content = " ".join(content.split())
        if len(content) < 40:
            continue
        tokens = model.tokenizer(content, add_special_tokens=False,
                                 return_offsets_mapping=True, truncation=False,
                                 verbose=False)
        offsets = tokens["offset_mapping"]
        for start in range(0, len(offsets), limit - overlap):
            end = min(start + limit, len(offsets))
            text = content[offsets[start][0]:offsets[end-1][1]].strip()
            if text:
                yield text, {"source": path.name, "page": page_num}
            if end == len(offsets):
                break


def main(model=None):
    """Обновить коллекцию, пересчитывая векторы только для изменённых файлов."""
    files = sorted(f for f in DATA.rglob("*")
                   if f.suffix.lower() in {".txt", ".pdf", ".docx", ".doc"})
    if not files:
        raise FileNotFoundError(f"В {DATA} нет документов для индексации.")
    if model is None:
        model = SentenceTransformer(EMB_MODEL, device="cpu")
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(COLLECTION, embedding_function=None)
    sources = {f.name for f in files}
    existing = collection.get(include=["metadatas"])
    stale = [key for key, meta in zip(existing["ids"], existing["metadatas"])
             if meta["source"] not in sources]
    if stale:
        collection.delete(ids=stale)

    for path in files:
        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        previous = collection.get(where={"source": path.name}, include=["metadatas"])
        saved = previous["metadatas"]
        if saved and all(item.get("sha256") == fingerprint for item in saved):
            print(f"{path.name} — {len(saved)} фрагм. (в базе)")
            continue
        pairs = list(fragments(path, model))
        if not pairs:
            raise ValueError(f"{path.name}: текст не извлечён")
        texts, metadata = zip(*pairs)
        print(f"{path.name} — {len(texts)} фрагм.", flush=True)
        vectors = model.encode(list(texts), normalize_embeddings=True, batch_size=24,
                               show_progress_bar=False)
        if previous["ids"]:
            collection.delete(ids=previous["ids"])
        collection.add(
            ids=[f"{path.name}__{i}" for i in range(len(texts))],
            embeddings=vectors.tolist(), documents=list(texts),
            metadatas=[dict(m, sha256=fingerprint) for m in metadata],
        )
    print(f"Всего документов: {len(sources)}, фрагментов: {collection.count()}")


if __name__ == "__main__":
    main()
