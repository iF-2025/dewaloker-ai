import io
import re
from collections.abc import Callable
from functools import lru_cache
from typing import Any
from zipfile import ZipFile

from defusedxml.ElementTree import fromstring  # type: ignore[import-untyped]
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXT = "text/plain"
CV_MIME = {PDF, DOCX, TEXT}
MAX_CV_BYTES = 5 * 1024 * 1024

PROFILES = {
    "Pengembangan perangkat lunak": (
        "Python",
        "JavaScript",
        "TypeScript",
        "React",
        "Node.js",
        "Golang",
        "Java",
        "Git",
        "Docker",
        "REST API",
        "testing",
        "HTML",
        "CSS",
    ),
    "Data dan analitik": (
        "SQL",
        "Python",
        "Excel",
        "Power BI",
        "Tableau",
        "statistik",
        "data analysis",
        "machine learning",
        "pandas",
        "dashboard",
        "analisis data",
    ),
    "Administrasi dan operasional": (
        "Microsoft Office",
        "Excel",
        "administrasi",
        "pengarsipan",
        "inventori",
        "pencatatan",
        "data entry",
        "logistik",
        "operasional",
        "pengadaan",
    ),
    "Desain dan konten": (
        "Figma",
        "Canva",
        "Photoshop",
        "Illustrator",
        "UI/UX",
        "desain grafis",
        "copywriting",
        "video editing",
        "Adobe Premiere",
        "portofolio",
    ),
    "Pemasaran dan penjualan": (
        "digital marketing",
        "SEO",
        "CRM",
        "Google Ads",
        "Meta Ads",
        "penjualan",
        "pemasaran",
        "social media",
        "sales",
        "lead generation",
    ),
    "Layanan pelanggan": (
        "customer service",
        "layanan pelanggan",
        "helpdesk",
        "Zendesk",
        "komunikasi",
        "penanganan keluhan",
        "reservasi",
        "hospitality",
        "kasir",
    ),
    "Keuangan dan akuntansi": (
        "akuntansi",
        "pembukuan",
        "rekonsiliasi",
        "perpajakan",
        "audit",
        "Excel",
        "SAP",
        "laporan keuangan",
        "accounting",
    ),
    "Rekrutmen dan SDM": (
        "rekrutmen",
        "HRIS",
        "sumber daya manusia",
        "Human Resources",
        "payroll",
        "onboarding",
        "talent acquisition",
        "administrasi karyawan",
    ),
}

SECTIONS = {
    "Ringkasan profil": r"profil(?:\s+singkat)?|ringkasan|tentang saya|summary|about me",
    "Pengalaman atau proyek": r"pengalaman(?:\s+kerja)?|proyek|experience|projects?",
    "Pendidikan": r"pendidikan|education|academic background",
    "Keterampilan": r"keterampilan|keahlian|skills|kompetensi",
}

SUGGESTIONS = {
    "Ringkasan profil": (
        "Tambahkan ringkasan profil",
        "Gunakan 2–3 kalimat untuk menyebutkan fokus, pengalaman, dan kontribusi yang relevan.",
    ),
    "Pengalaman atau proyek": (
        "Tunjukkan pengalaman atau proyek",
        "Jelaskan peran, tindakan, dan hasil. "
        "Proyek kuliah, kegiatan, serta pengalaman sukarela bisa digunakan.",
    ),
    "Pendidikan": (
        "Cantumkan pendidikan",
        "Tambahkan nama lembaga, program, serta tahun kelulusan atau perkiraan kelulusan.",
    ),
    "Keterampilan": (
        "Kelompokkan keterampilan",
        "Pilih keterampilan yang benar-benar pernah digunakan dan hubungkan dengan contoh konkret.",
    ),
}

ALL_SKILLS = tuple(dict.fromkeys(skill for skills in PROFILES.values() for skill in skills))
SKILL_PATTERNS = {
    skill: re.compile(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", re.IGNORECASE)
    for skill in ALL_SKILLS
}
CONTACT_PATTERN = re.compile(
    r"\b(?:https?://|www\.)\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", re.IGNORECASE
)


class CVInputError(ValueError):
    pass


class Section(BaseModel):
    name: str
    found: bool


class Direction(BaseModel):
    name: str
    skills: list[str]


class Suggestion(BaseModel):
    title: str
    detail: str


class CVReview(BaseModel):
    sections: list[Section]
    skills: list[str]
    directions: list[Direction]
    suggestions: list[Suggestion]


def pdf_text(data: bytes) -> str:
    if not data.startswith(b"%PDF-"):
        raise CVInputError("Berkas belum terbaca sebagai PDF.")
    reader = PdfReader(io.BytesIO(data), strict=True)
    if reader.is_encrypted:
        raise CVInputError("Buka proteksi kata sandi PDF sebelum mengunggah.")
    if len(reader.pages) > 8:
        raise CVInputError("Gunakan CV dengan maksimal delapan halaman.")
    parts = []
    for page in reader.pages:
        contents = page.get_contents()
        if contents and len(contents.get_data()) > 2 * 1024 * 1024:
            raise CVInputError("Halaman PDF terlalu kompleks. Simpan ulang sebagai PDF teks.")
        parts.append(page.extract_text() or "")
    return "\n".join(parts)


def docx_text(data: bytes) -> str:
    with ZipFile(io.BytesIO(data)) as archive:
        content = archive.getinfo("word/document.xml")
        if content.file_size > 2 * 1024 * 1024:
            raise CVInputError("Dokumen Word terlalu kompleks. Simpan versi CV yang lebih ringkas.")
        with archive.open(content) as handle:
            root = fromstring(handle.read(2 * 1024 * 1024 + 1))
    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    return "\n".join(
        "".join(element.text or "" for element in paragraph.iter(word + "t"))
        for paragraph in root.iter(word + "p")
    )


def text_input(data: bytes) -> str:
    return data.decode("utf-8-sig")


def read_cv(data: bytes, mime: str) -> str:
    readers: dict[str, Callable[[bytes], str]] = {PDF: pdf_text, DOCX: docx_text, TEXT: text_input}
    try:
        text = readers[mime](data)
    except CVInputError:
        raise
    except Exception as error:
        raise CVInputError(
            "Berkas belum bisa dibaca. Unggah ulang versi PDF, DOCX, atau TXT."
        ) from error
    text = text.strip()
    if len(text) > 35_000:
        raise CVInputError("Isi CV terlalu panjang. Gunakan CV yang ringkas.")
    if len(re.findall(r"\w+", text)) < 12:
        raise CVInputError("Teks CV terlalu sedikit. Gunakan dokumen teks yang bisa disalin.")
    return text


@lru_cache(maxsize=1)
def role_model() -> tuple[Any, Any]:
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    vectors = vectorizer.fit_transform([" ".join(skills) for skills in PROFILES.values()])
    return vectorizer, vectors


def review_cv(text: str) -> CVReview:
    skills_text = CONTACT_PATTERN.sub(" ", text)
    skills = [skill for skill, pattern in SKILL_PATTERNS.items() if pattern.search(skills_text)]
    vectorizer, vectors = role_model()
    skill_text = " ".join(skills)
    similarity = (vectorizer.transform([skill_text]) @ vectors.T).toarray()[0]

    ranked = []
    for index, (name, abilities) in enumerate(PROFILES.items()):
        matched = [skill for skill in skills if skill in abilities]
        if len(matched) >= 2 and similarity[index] >= 0.16:
            ranked.append((float(similarity[index]), Direction(name=name, skills=matched[:6])))
    ranked.sort(key=lambda item: item[0], reverse=True)

    sections = [
        Section(name=name, found=bool(re.search(rf"(?im)^\s*(?:{pattern})\b", text)))
        for name, pattern in SECTIONS.items()
    ]
    tips = [
        Suggestion(title=SUGGESTIONS[section.name][0], detail=SUGGESTIONS[section.name][1])
        for section in sections
        if not section.found
    ]
    if not re.search(r"\b\d+(?:[.,]\d+)?\s*(?:%|pelanggan|proyek|kali|orang|hari|users?)", text):
        tips.append(
            Suggestion(
                title="Jelaskan dampak pekerjaan",
                detail=(
                    "Sebutkan hasil nyata yang bisa diverifikasi, "
                    "seperti jumlah proyek atau waktu yang berhasil dihemat."
                ),
            )
        )
    if not skills:
        tips.append(
            Suggestion(
                title="Tulis keterampilan dengan istilah yang spesifik",
                detail="Cantumkan alat atau metode yang pernah digunakan, beserta contohnya.",
            )
        )
    if not tips:
        tips.append(
            Suggestion(
                title="Sesuaikan CV dengan lowongan tujuan",
                detail="Utamakan pengalaman yang relevan dan klaim yang bisa dijelaskan.",
            )
        )
    return CVReview(
        sections=sections,
        skills=skills,
        directions=[row[1] for row in ranked[:3]],
        suggestions=tips,
    )
