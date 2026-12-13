# Веса для инференса

В этой папке семь чекпойнтов на 2,59 ГБ. После клонирования загрузите их командой `git lfs pull` из корня репозитория.

| Файл | Где используется |
| --- | --- |
| `rubert-tiny2.pt` | Малое решение |
| `conversational.pt` | Среднее решение и базовая модель ансамбля |
| `realty.pt` | Модель извлечения цены для Realty |
| `joint-transport.pt` | Модель совместной оценки границ для Transport |
| `qwen-direct.pt` | Адаптер Qwen для Goods и Transport |
| `qwen-realty.pt` | Адаптер Qwen для Realty |
| `qwen-services.pt` | Адаптер Qwen для Services |

Ансамблю также нужен базовый Qwen3-8B. Положите снимок в `models/qwen3-8b/` или задайте `model_dir` в ноутбуке. [Снимок Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
