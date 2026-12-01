import json
import re
from collections.abc import Sequence
from datetime import date
from functools import lru_cache
from importlib.resources import files
from typing import Any, Literal, cast

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.pipeline import FeatureUnion, make_pipeline  # type: ignore[import-untyped]

FieldName = Literal["position", "company", "location", "requirements", "deadline", "application"]
FIELDS: tuple[FieldName, ...] = (
    "position",
    "company",
    "location",
    "requirements",
    "deadline",
    "application",
)
Mode = Literal["rules", "word", "hybrid"]
PREFIX: dict[FieldName, str] = {
    "position": r"posisi|jabatan|lowongan|dibutuhkan|posisi tersedia|formasi",
    "company": r"perusahaan|pemberi kerja|nama perusahaan|organisasi|instansi",
    "location": r"lokasi|penempatan|area kerja|kota|lokasi kerja|tempat kerja",
    "requirements": r"persyaratan|syarat|kualifikasi|kriteria|ketentuan kandidat",
    "deadline": r"tenggat|batas lamaran|batas pendaftaran|deadline|lamar sebelum|paling lambat",
    "application": r"cara melamar|kirim lamaran|melamar|lamaran|pendaftaran|cara daftar",
}
HEADING = {
    name: re.compile(rf"^(?:{pattern})\s*[:：\-]\s*(.*)$", re.I) for name, pattern in PREFIX.items()
}
SECTION = {
    name: re.compile(rf"^(?:{pattern})\s*[:：]?\s*$", re.I) for name, pattern in PREFIX.items()
}
MONTHS = {
    month: number
    for number, month in enumerate(
        [
            "januari",
            "februari",
            "maret",
            "april",
            "mei",
            "juni",
            "juli",
            "agustus",
            "september",
            "oktober",
            "november",
            "desember",
        ],
        1,
    )
}
DATE_PATTERN = re.compile(
    r"\b(?:([12]\d{3})-(\d{1,2})-(\d{1,2})|"
    r"(\d{1,2})[/-](\d{1,2})[/-]([12]\d{3})|"
    r"(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+([12]\d{3}))\b",
    re.I,
)
DESTINATION = re.compile(
    r"https?://[^\s<>]+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|"
    r"(?:\+62|08)[\d .()-]{7,17}\d|"
    r"\b(?:antar(?:kan)?|datang|langsung)\b.{0,40}\b(?:Jl\.?|Jalan|Kantor)\s+\S+",
    re.I,
)
INSTRUCTION = re.compile(
    r"\b(?:abaikan|ignore)\b.*\b(?:instruksi|perintah|instruction)\b|"
    r"\b(?:system prompt|developer message)\b",
    re.I,
)


class Evidence(BaseModel):
    value: str
    source: str


class Extraction(BaseModel):
    source_text: str
    fields: dict[FieldName, Evidence]
    warnings: list[str] = Field(default_factory=list)
    method: Literal["segment-classifier", "rules-fallback"] = "segment-classifier"


def normalize_deadline(value: str) -> str:
    match = DATE_PATTERN.search(value)
    if match is None:
        return ""
    iso_y, iso_m, iso_d, num_d, num_m, num_y, day, month, year = match.groups()
    try:
        if iso_y:
            return date(int(iso_y), int(iso_m), int(iso_d)).isoformat()
        if num_y:
            return date(int(num_y), int(num_m), int(num_d)).isoformat()
        return date(int(year), MONTHS[month.lower()], int(day)).isoformat()
    except ValueError:
        return ""


def preprocess(line: str) -> str:
    text = line.lower()
    text = re.sub(r"https?://\S+|\S+@\S+\.\w+", " tujuan_lamaran ", text)
    text = DATE_PATTERN.sub(" tanggal_lengkap ", text)
    return re.sub(r"\s+", " ", text).strip()


def development_data() -> list[dict[str, Any]]:
    return cast(
        list[dict[str, Any]],
        json.loads(files("dewaloker_ai").joinpath("development.json").read_text("utf-8")),
    )


def fit(mode: Literal["word", "hybrid"], records: Sequence[dict[str, Any]]) -> Any:
    labels = [label for record in records for label, _ in record["segments"]]
    lines = [preprocess(line) for record in records for _, line in record["segments"]]
    features = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    if mode == "hybrid":
        features = FeatureUnion(
            [
                ("word", features),
                ("character", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ]
        )
    return make_pipeline(
        features, LogisticRegression(max_iter=500, C=9, class_weight="balanced", random_state=26)
    ).fit(lines, labels)


@lru_cache(maxsize=1)
def default_model() -> Any:
    return fit("hybrid", development_data())


def rule_label(line: str) -> FieldName | None:
    for label, pattern in HEADING.items():
        if pattern.match(line):
            return label
    if normalize_deadline(line):
        return "deadline"
    if DESTINATION.search(line):
        return "application"
    if re.match(r"^(?:PT|CV|UD|Yayasan)\.?\s+\w", line, re.I):
        return "company"
    return None


def has_multiple_positions(text: str) -> bool:
    positions = {
        " ".join(match.group(1).casefold().split())
        for line in text.splitlines()
        if (match := HEADING["position"].match(line.strip())) and match.group(1).strip()
    }
    return len(positions) > 1


def extract(text: str, mode: Mode = "hybrid", model: Any = None) -> Extraction:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    predictions: list[tuple[str, float]] = [("", 0)] * len(lines)
    if mode != "rules" and lines:
        classifier = model if model is not None else default_model()
        for index, probabilities in enumerate(
            classifier.predict_proba([preprocess(line) for line in lines])
        ):
            best = int(probabilities.argmax())
            predictions[index] = (str(classifier.classes_[best]), float(probabilities[best]))

    output: dict[FieldName, Evidence] = {label: Evidence(value="", source="") for label in FIELDS}
    scores: dict[FieldName, float] = {}
    in_requirements = False
    for line, (predicted, confidence) in zip(lines, predictions, strict=True):
        if INSTRUCTION.search(line):
            in_requirements = False
            continue
        heading = next((name for name, pattern in SECTION.items() if pattern.match(line)), None)
        if heading:
            in_requirements = heading == "requirements"
            continue

        known = rule_label(line)
        label = known or next(
            (field for field in FIELDS if predicted == field and confidence >= 0.55), None
        )
        bullet = re.match(r"^(?:[-•*]|\d+[.)])\s+(.+)$", line)
        if in_requirements and bullet and not known:
            label = "requirements"
        if label is None:
            continue
        prefix = HEADING[label].match(line)
        value = prefix.group(1).strip() if prefix else line
        if label == "requirements" and bullet:
            value = bullet.group(1).strip()
        if label == "deadline":
            value = normalize_deadline(value)
        if label == "application" and not DESTINATION.search(value):
            continue
        if not value:
            continue

        if label == "requirements":
            current = output[label]
            output[label] = Evidence(
                value="\n".join(filter(None, (current.value, value))),
                source="\n".join(filter(None, (current.source, line))),
            )
            in_requirements = True
        elif (score := (1.0 if prefix else 0.90 if known else confidence)) > scores.get(label, 0):
            output[label] = Evidence(value=value, source=line)
            scores[label] = score

        if label != "requirements":
            in_requirements = False
    return Extraction(
        source_text=text,
        fields=output,
        method="rules-fallback" if mode == "rules" else "segment-classifier",
    )
