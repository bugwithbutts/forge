import argparse
import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO


CASE_ENDINGS = (
    "а", "я", "у", "ю", "ом", "ем", "ём", "ой", "ей", "ёй", "ою", "ею", "ёю",
    "е", "ы", "и", "ов", "ев", "ёв", "ам", "ям", "ами", "ями", "ах", "ях",
)
HYPHENS = ("-", "‐", "‑")
ORDINAL_ENDINGS = ("й", "м", "х", "го", "му", "ми")


def detect_delimiter(source: TextIO) -> str:
    header = source.readline()
    source.seek(0)
    try:
        return csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
    except csv.Error:
        return ","


def load_abbreviations(path: Path) -> dict[str, str]:
    abbreviations = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, delimiter=detect_delimiter(source), strict=True)
        columns = {name.strip().casefold(): name for name in rows.fieldnames or []}
        if not {"abbreviation", "meaning"} <= columns.keys():
            raise ValueError(f"{path}: нужны столбцы abbreviation и meaning")

        for row in rows:
            short = (row[columns["abbreviation"]] or "").strip()
            meaning = (row[columns["meaning"]] or "").strip()
            if not short or not meaning:
                raise ValueError(f"{path}:{rows.line_num}: заполните сокращение и значение")
            if short in abbreviations and abbreviations[short] != meaning:
                raise ValueError(f"{path}:{rows.line_num}: разные значения для «{short}»")
            abbreviations[short] = meaning
    return abbreviations


def expand_csv(source: Path, dictionary: Path, output: Path) -> None:
    if output.resolve() in {source.resolve(), dictionary.resolve()}:
        raise ValueError("Выходной CSV должен отличаться от обоих входных файлов")

    abbreviations = load_abbreviations(dictionary)
    meanings = abbreviations.copy()
    for short, meaning in abbreviations.items():
        for ending in CASE_ENDINGS:
            for separator in ("", *HYPHENS):
                meanings.setdefault(f"{short}{separator}{ending}", meaning)
        if short[-1].isdigit():
            for ending in ORDINAL_ENDINGS:
                for separator in HYPHENS:
                    meanings.setdefault(f"{short}{separator}{ending}", meaning)

    pattern = None
    if meanings:
        # Сначала проверяем более длинные варианты, например «ГК РФ» перед «ГК».
        terms = "|".join(re.escape(term) for term in sorted(meanings, key=len, reverse=True))
        pattern = re.compile(rf"(?<!\w)(?:{terms})(?!\w)")

    def expand(match: re.Match[str]) -> str:
        short = match.group()
        return f"{short} ({meanings[short]})"

    with TemporaryDirectory(dir=output.parent) as directory:
        temporary_csv = Path(directory) / output.name
        with source.open(encoding="utf-8-sig", newline="") as input_file:
            delimiter = detect_delimiter(input_file)
            rows = csv.reader(input_file, delimiter=delimiter, strict=True)
            header = next(rows, [])
            columns = [name.strip().casefold() for name in header]
            column = "chunks" if "chunks" in columns else "chunk"
            if column not in columns:
                raise ValueError(f"{source}: нужен столбец «chunks» или «chunk»")
            chunk_index = columns.index(column)

            with temporary_csv.open("w", encoding="utf-8-sig", newline="") as output_file:
                writer = csv.writer(output_file, delimiter=delimiter)
                writer.writerow(header)
                for row in rows:
                    if row and len(row) != len(header):
                        raise ValueError(f"{source}:{rows.line_num}: неверное число полей")
                    if row and pattern is not None:
                        row[chunk_index] = pattern.sub(expand, row[chunk_index])
                    writer.writerow(row)
        temporary_csv.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Добавить расшифровки сокращений в чанки CSV.")
    parser.add_argument("input", type=Path, help="CSV со столбцом chunks или chunk")
    parser.add_argument("dictionary", type=Path, help="CSV со столбцами «сокращение» и «значение»")
    parser.add_argument("output", type=Path, help="Выходной CSV")
    args = parser.parse_args()

    try:
        expand_csv(args.input, args.dictionary, args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
