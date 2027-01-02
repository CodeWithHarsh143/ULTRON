import os
from docx import Document as DocxDocument
from pypdf import PdfReader
import hashlib
from utils.console import error, success, warning
from schemas.rag import DocumentContent
import uuid


def extract_text_from_docx(file_path: str) -> str:
    doc = DocxDocument(file_path)
    return "\n".join(para.text or "" for para in doc.paragraphs)


def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


EXTRACTORS = {
    ".pdf": extract_text_from_pdf,
    ".docx": extract_text_from_docx,
    ".txt": extract_text_from_txt,
}


def extract_text_from_document(file_path: str) -> str:
    extension = os.path.splitext(file_path)[1].lower()
    extractor = EXTRACTORS.get(extension)
    if extractor is None:
        raise ValueError(f"Unsupported file type: {extension}")
    return extractor(file_path)


def create_document_id(file_path):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, file_path))


def generate_document_hash(content: str) -> str:
    # generating content text to binary using utf-8 library
    # if content of file is same then ID is also same else it will be different [Useful for rag applications]
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_documents(folder: str) -> list[DocumentContent]:
    try:
        names = sorted(os.listdir(folder))
    except OSError as e:
        # Color: Red
        error(f"Cannot read folder {folder}: {e}")
        raise

    documents: list[DocumentContent] = []

    for name in names:
        if os.path.splitext(name)[1].lower() not in EXTRACTORS:
            continue

        try:
            text = extract_text_from_document(os.path.join(folder, name))
        except Exception as e:  # pypdf/docx kai tarah ke errors dete hain
            # Color: Red
            error(f"Skipping {name}: {type(e).__name__}: {e}")
            continue

        if not text.strip():
            # Color: Yellow
            warning(f"Skipping {name}: no text found (scanned PDF?)")
            continue
        document_id: str = create_document_id(os.path.join(folder, name))
        document_hash: str = generate_document_hash(text)
        documents.append(
            DocumentContent(
                document_id=document_id,
                document_hash=document_hash,
                source=name,
                text=text,
                size=len(text),
            )
        )

    # Color: Green
    success(f"Loaded {len(documents)} documents from {folder}")
    return documents
