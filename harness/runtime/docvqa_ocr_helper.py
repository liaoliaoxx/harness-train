#!/usr/bin/env python3
"""Best-effort OCR helper copied into each DocVQA workspace.

Tries EasyOCR when local weights exist. Otherwise uses RapidOCR
(onnxruntime, models vendored in the package) because this machine
cannot download EasyOCR GitHub releases. Falls back to pytesseract.
"""

import os
import sys
from pathlib import Path

from PIL import Image


MODEL_DIR = Path.home() / ".EasyOCR" / "model"


def read_image(path):
    image = Image.open(path)
    print("image_path", path.name)
    print("mode", image.mode)
    print("size", image.size[0], image.size[1])
    return image


def easyocr_weights_ready():
    needed = ("craft_mlt_25k.pth", "english_g2.pth")
    return all((MODEL_DIR / name).is_file() for name in needed)


def ocr_easyocr(path):
    import easyocr
    import numpy as np

    reader = easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False,
        download_enabled=False,
        model_storage_directory=str(MODEL_DIR),
    )
    array = np.array(Image.open(path).convert("RGB"))
    rows = reader.readtext(array, detail=1, paragraph=False)
    lines = []
    for row in rows:
        if len(row) >= 2 and str(row[1]).strip():
            lines.append(str(row[1]).strip())
    return "\n".join(lines).strip()


def ocr_rapidocr(path):
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    result, _elapsed = engine(str(path))
    lines = []
    for row in result or []:
        if isinstance(row, (list, tuple)) and len(row) >= 2 and str(row[1]).strip():
            lines.append(str(row[1]).strip())
    return "\n".join(lines).strip()


def ocr_pytesseract(image):
    import pytesseract
    return (pytesseract.image_to_string(image) or "").strip()


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "document.png")
    if not path.is_file():
        print("ocr_engine unavailable")
        print("missing_image:", path)
        sys.exit(2)
    image = read_image(path)
    errors = []

    if easyocr_weights_ready():
        try:
            text = ocr_easyocr(path)
            print("ocr_engine easyocr")
            print(text or "[empty]")
            return
        except Exception as error:
            errors.append("easyocr {}: {}".format(type(error).__name__, error))
    else:
        errors.append("easyocr skipped: local weights missing under {}".format(MODEL_DIR))

    try:
        text = ocr_rapidocr(path)
        print("ocr_engine rapidocr")
        print(text or "[empty]")
        return
    except Exception as error:
        errors.append("rapidocr {}: {}".format(type(error).__name__, error))

    try:
        text = ocr_pytesseract(image)
        print("ocr_engine pytesseract")
        print(text or "[empty]")
        return
    except Exception as error:
        errors.append("pytesseract {}: {}".format(type(error).__name__, error))

    print("ocr_engine unavailable")
    for item in errors:
        print(item)
    sys.exit(1)


if __name__ == "__main__":
    os.environ.setdefault("EASYOCR_MODULE_PATH", str(Path.home() / ".EasyOCR"))
    main()
