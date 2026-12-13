# Базовые модели

Здесь модели RuBERT, которые выделяют цену в репликах покупателя. В малом и среднем решениях их ответ сразу идёт в CSV. В ансамбле он служит базой для уточнения через Qwen.

| Файл | Что в нём |
| --- | --- |
| [rubert.py](rubert.py) | Обучение и инференс RuBERT-tiny2 и Conversational RuBERT |
| [spans.py](spans.py) | Токенизация диалога, разметка границ и восстановление исходного текста цены |
| [specialists.py](specialists.py) | Дообучение Conversational RuBERT на Realty |
| [joint_span.py](joint_span.py) | Совместная оценка границ цены для Transport |
| [services_windows.py](services_windows.py) | Повторный поиск цены в коротких окнах, если в Services получился `NONE` |
