# Скрипты

Команды запускаются из корня проекта. Для скриптов поиска установите
`pip install -r script/requirements.txt` и подготовьте БД по
[инструкции RAG](../rag/README.md). Оба скрипта `*_solution` из списка
читают вопросы из `questions.csv` (`id,question`) и ищут чанки в PostgreSQL.

- `python -m script.no_llm_solution` — сохранит найденные фрагменты в `submission.csv`.
- `python script/rag_review.py questions.csv results.csv` — соберёт `rag_review.html` с результатами поиска.
- `python script/txt_to_csv.py script/txt-files script/csv-files --merge` — разобьёт TXT на чанки и соберёт `merged.csv`.
- `python -m script.local_solution` — сгенерирует ответы на вопросы и сохранит их в `submission.csv`.
- `python script/expand_abbreviations.py dataset/merged.csv dataset/glossary.csv dataset/extended.csv` — добавит расшифровки сокращений, включая формы с окончаниями. Колонки словаря — `abbreviation,meaning`.
- `python -m script.prompt_injection_probe --list` — выведет список проверок устойчивости агента к промпт-инъекциям. Для запуска одной проверки укажи `--case ID`.
