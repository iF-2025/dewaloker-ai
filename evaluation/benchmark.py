"""Evaluate synthetic items without fitting or selecting on the final set."""

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from dewaloker_ai.extraction import FIELDS, Mode, development_data, extract, fit
from dewaloker_ai.ocr import read_poster

HERE = Path(__file__).parent
MODES: tuple[Mode, ...] = ("rules", "word", "hybrid")


def text_of(record: dict[str, Any]) -> str:
    return "\n".join(segment for _, segment in record["segments"])


def render(text: str) -> bytes:
    font = ImageFont.load_default(size=40)
    width = int(max(font.getlength(line) for line in text.splitlines())) + 100
    image = Image.new("RGB", (width, 90 + 64 * len(text.splitlines())), "#fff")
    ImageDraw.Draw(image).multiline_text((50, 43), text, font=font, fill="#151515", spacing=15)
    output = BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def score(records: list[dict[str, Any]], predicted: list[dict[str, str]]) -> dict[str, Any]:
    pairs = list(zip(records, predicted, strict=True))
    by_field = {}
    correct = available = missing = missing_detected = 0
    for field in FIELDS:
        tp = fp = fn = absent = detected = 0
        for row, result in pairs:
            expected = normalize(row["gold"][field])
            actual = normalize(result[field])
            if expected:
                tp += int(expected == actual)
                fn += int(expected != actual)
            else:
                absent += 1
                detected += int(not actual)
            fp += int(bool(actual) and actual != expected)
        correct += tp
        available += tp + fn
        missing += absent
        missing_detected += detected
        by_field[field] = {
            "precision": rate(tp, tp + fp),
            "recall": rate(tp, tp + fn),
            "f1": rate(2 * tp, 2 * tp + fp + fn),
            "missing": absent,
            "false_positive": fp,
        }
    return {
        "accuracy": rate(correct, available),
        "correct": correct,
        "available": available,
        "missing": missing,
        "missing_detected": missing_detected,
        "per_field": by_field,
        "cases": [
            {
                "id": row["id"],
                "errors": [
                    field
                    for field in FIELDS
                    if normalize(row["gold"][field]) != normalize(result[field])
                ],
            }
            for row, result in pairs
        ],
    }


def predict(text: str, mode: Mode, model: Any = None) -> dict[str, str]:
    return {key: field.value for key, field in extract(text, mode, model).fields.items()}


def evaluate(ocr: bool, export: Path | None) -> dict[str, Any]:
    development = development_data()
    final = json.loads((HERE / "final.json").read_text("utf-8"))
    development_results = {}
    for mode in MODES:
        predictions = []
        for record in development:
            group = record["duplicate_group"] or record["id"]
            training = [
                row for row in development if (row["duplicate_group"] or row["id"]) != group
            ]
            model = fit(mode, training) if mode != "rules" else None
            predictions.append(predict(text_of(record), mode, model))
        development_results[mode] = score(development, predictions)

    selected = max(("hybrid", "word"), key=lambda mode: development_results[mode]["accuracy"])
    combined = development + final
    transcriptions = [
        read_poster(render(text_of(row))) if ocr and row["kind"] == "poster" else text_of(row)
        for row in combined
    ]
    final_results = {}
    combined_results = {}
    for mode in MODES:
        model = fit(mode, development) if mode != "rules" else None
        predicted = [predict(text, mode, model) for text in transcriptions]
        final_results[mode] = score(final, predicted[len(development) :])
        combined_results[mode] = score(combined, predicted)
    if export is not None:
        import joblib

        joblib.dump(fit(selected, development), export, compress=3)
    return {
        "dataset": "synthetic",
        "ocr_on_poster_cases": ocr,
        "development_count": len(development),
        "held_out_count": len(final),
        "selected": selected,
        "selection": "Highest leave-group-out accuracy on development; hybrid wins ties.",
        "development": development_results,
        "final": final_results,
        "combined_includes_training_material": combined_results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr", action="store_true", help="run Tesseract on synthetic posters")
    parser.add_argument("--report", type=Path, help="write JSON to this file")
    parser.add_argument("--export-model", type=Path, help="export the selected model with joblib")
    options = parser.parse_args()
    output = json.dumps(evaluate(options.ocr, options.export_model), ensure_ascii=False, indent=2)
    if options.report:
        options.report.write_text(output + "\n", encoding="utf-8")
    else:
        sys.stdout.write(output + "\n")
