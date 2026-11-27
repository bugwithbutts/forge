import argparse
import re
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import pandas as pd


NUMBER_PATTERN = re.compile(
    r"^\s*(\d+(?:[.\t ]+\d+)*)(?:[.\t ]+|$)"
)
CSV_COLUMNS = ["chunk", "metadata", "title"]


def get_numbering(line: str) -> list[int]:
    """Извлекает числа из нумерации в начале строки."""

    match = NUMBER_PATTERN.match(line)

    if not match:
        return []

    return [
        int(number)
        for number in re.findall(r"\d+", match.group(1))
    ]


def chunk_text(text: str, title: str) -> pd.DataFrame:
    chunks = []

    metadata_lines = []
    chunk_lines = []

    current_section = None
    current_subsection = None

    def save_chunk():
        if chunk_lines:
            chunk = "\n".join(chunk_lines).strip()
            metadata = "\n".join(metadata_lines).strip()

            if chunk:
                chunks.append({
                    "chunk": chunk,
                    "metadata": metadata,
                    "title": title,
                })

            chunk_lines.clear()

    def save_section():
        # Если у родительского пункта нет подпунктов,
        # сохраняем его как самостоятельный чанк.
        if metadata_lines and current_subsection is None:
            chunks.append({
                "chunk": "\n".join(metadata_lines).strip(),
                "metadata": "",
                "title": title,
            })

    for line in text.splitlines():

        line = line.strip()
        numbers = get_numbering(line)
        level = len(numbers)

        # Пункт первого уровня
        if level == 1:

            save_chunk()
            save_section()

            current_section = numbers[0]
            current_subsection = None
            metadata_lines = [line]

        # Подпункт второго уровня
        elif level == 2 and numbers[0] == current_section:

            save_chunk()

            current_subsection = numbers[1]
            chunk_lines = [line]

        # Вложенные подпункты, списки и обычный текст
        else:

            if current_subsection is not None:
                chunk_lines.append(line)

            else:
                metadata_lines.append(line)

    # Сохраняем последний блок
    save_chunk()
    save_section()

    return pd.DataFrame(
        chunks,
        columns=CSV_COLUMNS,
    )


def convert_file(source: Path, destination: Path) -> None:
    text = source.read_text(encoding="utf-8-sig")
    df = chunk_text(text, source.stem)
    df.to_csv(destination, index=False, encoding="utf-8-sig")
    print(f"Количество чанков: {len(df)}")
    print(f"Результат сохранён: {destination}")


def merge_csv_files(sources: list[Path], destination: Path) -> None:
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary_csv = Path(directory) / destination.name
        with temporary_csv.open("w", encoding="utf-8-sig", newline="") as merged:
            merged.write(",".join(CSV_COLUMNS) + "\n")
            for source in sources:
                with source.open(encoding="utf-8-sig", newline="") as csv_file:
                    next(csv_file)  # Заголовок уже записан в общий файл.
                    copyfileobj(csv_file, merged)
        temporary_csv.replace(destination)
    print(f"Общий CSV сохранён: {destination}")


def main():
    parser = argparse.ArgumentParser(description="Разбить TXT-файлы на чанки и сохранить в CSV.")
    parser.add_argument("input", type=Path, help="TXT-файл или папка с TXT-файлами")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="Выходной CSV для одного файла или папка для пакетной обработки. По умолчанию рядом с входными файлами.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Дополнительно собрать CSV из текущего запуска в merged.csv",
    )
    args = parser.parse_args()

    if args.input.is_file():
        if args.merge:
            parser.error("--merge используется для папки с TXT-файлами")
        output = args.output or args.input.with_suffix(".csv")
        if output.resolve() == args.input.resolve():
            parser.error("Входной и выходной файлы должны различаться")
        convert_file(args.input, output)
        return

    if not args.input.is_dir():
        parser.error(f"Файл или папка не найдены: {args.input}")

    sources = sorted(
        (path for path in args.input.iterdir() if path.is_file() and path.suffix.lower() == ".txt"),
        key=lambda path: (path.name.casefold(), path.name),
    )
    if not sources:
        parser.error(f"В папке нет TXT-файлов: {args.input}")

    output_dir = args.output or args.input
    if output_dir.exists() and not output_dir.is_dir():
        parser.error(f"Для пакетной обработки укажи выходную папку: {output_dir}")
    destinations = [output_dir / source.with_suffix(".csv").name for source in sources]
    if len(set(destinations)) != len(destinations):
        parser.error("Несколько TXT-файлов имеют одинаковые имена без расширения")

    merged_csv = output_dir / "merged.csv"
    if args.merge:
        number = 1
        while merged_csv in destinations:
            merged_csv = output_dir / f"merged_{number}.csv"
            number += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    for source, destination in zip(sources, destinations, strict=True):
        convert_file(source, destination)

    if args.merge:
        merge_csv_files(destinations, merged_csv)


if __name__ == "__main__":
    main()
