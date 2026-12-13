"""Подготовка диалогов и восстановление границ дословной цены."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol, TypeAlias

import torch
from transformers import (
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.tokenization_utils_base import BatchEncoding

PreparedDialogue: TypeAlias = tuple[
    BatchEncoding, list[tuple[int, int]], list[tuple[int, int, str]], int, str
]
ScoredSpan: TypeAlias = tuple[str, float]


class DialogueRow(Protocol):
    """Описать категорию и JSON с репликами для извлечения фрагментов."""

    vertical: str
    payload: str


class LabeledDialogueRow(DialogueRow, Protocol):
    """Добавить эталонную цену к полям диалога."""

    target: str


def encode_dialogue(
    tokenizer: PreTrainedTokenizerBase, row: DialogueRow, *, buyer_only: bool = False
) -> PreparedDialogue:
    """Токенизировать диалог, сохранив позиции реплик покупателя в тексте.

    Параметры:
        tokenizer: Токенизатор RuBERT, возвращающий границы токенов в символах.
        row: Строка с категорией vertical и JSON-репликами в payload.
        buyer_only: Исключить реплики продавца до токенизации.

    Возвращает:
        Вход модели, границы токенов и реплик, позиция CLS и исходный текст.
    """
    pieces = [f"Category: {row.vertical}\nDialog:\n"]
    turns: list[tuple[int, int, str]] = []
    for message in json.loads(row.payload):
        if buyer_only and message["side"]:
            continue
        role = "Seller" if message["side"] else "Buyer"
        start = sum(map(len, pieces)) + len(role) + 2
        message_text = message["text"]
        pieces.append(f"{role}: {message_text}\n")
        if not message["side"]:
            turns.append((start, start + len(message_text), message_text))
    text = "".join(pieces)

    encoded = tokenizer(
        text, truncation=True, max_length=512, return_offsets_mapping=True
    )
    offsets = encoded.pop("offset_mapping")
    cls = encoded["input_ids"].index(tokenizer.cls_token_id)
    return encoded, offsets, turns, cls, text


def label_dialogue(
    prepared: PreparedDialogue, target: str
) -> tuple[BatchEncoding, int, int] | None:
    """Найти границы токенов эталонной цены внутри реплики покупателя.

    Параметры:
        prepared: Диалог с позициями токенов и реплик из encode_dialogue.
        target: Дословная эталонная цена или NONE.

    Возвращает:
        Вход модели и границы цены. Для NONE обе границы указывают на CLS.
        Если токенизация обрезала фрагмент, возвращается None.
    """
    encoded, offsets, turns, cls, _ = prepared
    if target == "NONE":
        return encoded, cls, cls
    for start, _, message_text in turns:
        at = message_text.find(target)
        while at >= 0:
            char_start, char_end = start + at, start + at + len(target)
            first = next(
                (
                    i
                    for i, pair in enumerate(offsets)
                    if pair[0] == char_start and pair[1] > pair[0]
                ),
                None,
            )
            last = next(
                (
                    i
                    for i, pair in enumerate(offsets)
                    if pair[1] == char_end and pair[1] > pair[0]
                ),
                None,
            )
            if first is not None and last is not None and first <= last:
                return encoded, first, last
            at = message_text.find(target, at + 1)
    return None


def scored_spans(
    prepared: PreparedDialogue,
    start_logits: Sequence[float],
    end_logits: Sequence[float],
    turns: Sequence[tuple[int, int, str]] | None = None,
) -> Iterator[ScoredSpan]:
    """Перебрать фрагменты цены по порядку реплик и токенов.

    Параметры:
        prepared: Подготовленный диалог из encode_dialogue.
        start_logits: Оценки начала фрагмента для каждого токена.
        end_logits: Оценки конца фрагмента для каждого токена.
        turns: Реплики покупателя для поиска. None использует все его реплики.

    Возвращает:
        Фрагменты и их оценки относительно ответа NONE.
    """
    _, offsets, all_turns, cls, text = prepared
    null_score = start_logits[cls] + end_logits[cls]
    selected_turns = all_turns if turns is None else turns
    for turn_start, turn_end, _ in selected_turns:
        valid = [
            i
            for i, (left, right) in enumerate(offsets)
            if right > left >= turn_start and right <= turn_end
        ]
        for index, start in enumerate(valid):
            for end in valid[index : index + 24]:
                margin = float(start_logits[start] + end_logits[end] - null_score)
                yield text[offsets[start][0] : offsets[end][1]], margin


def training_features(
    tokenizer: PreTrainedTokenizerBase,
    rows: Iterable[LabeledDialogueRow],
    *,
    buyer_only: bool = False,
) -> list[BatchEncoding]:
    """Собрать входы для обучения модели на эталонных границах цены.

    Параметры:
        tokenizer: Токенизатор выбранной модели RuBERT.
        rows: Диалоги с эталонной ценой в поле target.
        buyer_only: Исключить реплики продавца.
    """
    features = []
    for row in rows:
        prepared = encode_dialogue(tokenizer, row, buyer_only=buyer_only)
        labeled = label_dialogue(prepared, row.target)
        if labeled is not None:
            inputs, start, end = labeled
            inputs["start_positions"], inputs["end_positions"] = start, end
            features.append(inputs)
    return features


def predict_spans(
    model: PreTrainedModel,
    collator: DataCollatorWithPadding,
    encoded_rows: Sequence[PreparedDialogue],
    device: torch.device,
) -> list[ScoredSpan]:
    """Выбрать один фрагмент с максимальной оценкой для каждого диалога.

    Параметры:
        model: RuBERT с обученной головой начала и конца фрагмента.
        collator: Функция дополнения токенов до одной длины в пакете.
        encoded_rows: Подготовленные диалоги из encode_dialogue.
        device: Устройство модели.

    Возвращает:
        Лучшие фрагменты и их оценки относительно ответа NONE.
    """
    predictions: list[ScoredSpan] = []
    model.eval()

    for base in range(0, len(encoded_rows), 32):
        rows = encoded_rows[base : base + 32]
        batch = collator([row[0] for row in rows])
        inputs = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            output = model(**inputs)

        starts = output.start_logits.cpu().numpy()
        ends = output.end_logits.cpu().numpy()

        for index, row in enumerate(rows):
            best_text, best_margin = "NONE", float("-inf")
            for text, margin in scored_spans(row, starts[index], ends[index]):
                if margin > best_margin:
                    best_text, best_margin = text, margin
            predictions.append((best_text, best_margin))
    return predictions
