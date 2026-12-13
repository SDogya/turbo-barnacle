"""Повторный поиск цен Services в окнах вокруг реплик покупателя."""

import json
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from common import PriceArray
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DataCollatorWithPadding,
)
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .spans import DialogueRow, ScoredSpan, encode_dialogue, scored_spans


def _score_rows(
    rows: Iterable[DialogueRow],
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    collator: DataCollatorWithPadding,
    batch_size: int,
    buyer_indices: Sequence[int] | None = None,
) -> Iterator[tuple[int, Iterator[ScoredSpan]]]:
    """Получить фрагменты и оценки по диалогам, не сохраняя логиты всего набора.

    Параметры:
        rows: Диалоги или вырезанные окна в порядке обработки.
        model: Модель RuBERT на CPU.
        tokenizer: Токенизатор этой модели.
        collator: Функция дополнения токенов до одной длины.
        batch_size: Максимум диалогов за один вызов модели.
        buyer_indices: Номер центральной реплики покупателя в каждом окне. None проверяет все реплики покупателя.
    """
    source = iter(rows)
    base = 0
    while chunk := list(islice(source, batch_size)):
        prepared = [encode_dialogue(tokenizer, row) for row in chunk]
        batch = collator([row[0] for row in prepared])
        with torch.no_grad():
            output = model(**{key: value for key, value in batch.items()})
        starts = output.start_logits.cpu().numpy()
        ends = output.end_logits.cpu().numpy()
        for index, row in enumerate(prepared):
            turns = (
                None if buyer_indices is None else [row[2][buyer_indices[base + index]]]
            )
            yield base + index, scored_spans(row, starts[index], ends[index], turns)
        base += len(chunk)


def _local_candidates(
    frame: pd.DataFrame,
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    collator: DataCollatorWithPadding,
    batch_size: int,
) -> list[ScoredSpan]:
    """Проверить окна вокруг реплик покупателя и оставить лучший фрагмент на диалог.

    Параметры:
        frame: Диалоги Services, для которых ищем пропущенную цену.
        model: RuBERT с обученной головой границ на CPU.
        tokenizer: Токенизатор этой модели.
        collator: Функция дополнения токенов до одной длины.
        batch_size: Число окон за один вызов модели.
    """
    windows: list[SimpleNamespace] = []
    owners: list[int] = []
    buyer_indices: list[int] = []
    for i, row in enumerate(frame.itertuples(index=False)):
        messages = json.loads(row.payload)
        for j, message in enumerate(messages):
            if message["side"]:
                continue
            first = max(0, j - 2)
            window = messages[first : min(len(messages), j + 2)]
            buyer_indices.append(sum(not item["side"] for item in messages[first:j]))
            windows.append(
                SimpleNamespace(
                    vertical=row.vertical,
                    payload=json.dumps(window, ensure_ascii=False),
                )
            )
            owners.append(i)
    best: list[ScoredSpan] = [("NONE", float("-inf")) for _ in range(len(frame))]
    for window_index, spans in _score_rows(
        windows, model, tokenizer, collator, batch_size, buyer_indices
    ):
        owner = owners[window_index]
        for text, margin in spans:
            if margin > best[owner][1]:
                best[owner] = text, margin
    return best


def predict_services(
    frame: pd.DataFrame,
    baseline: PriceArray,
    conversational_checkpoint: Path,
) -> PriceArray:
    """Повторно поискать цену в Services для диалогов, где база вернула NONE.

    Параметры:
        frame: Диалоги категории Services.
        baseline: Ответы базы в порядке frame.
        conversational_checkpoint: Чекпойнт Conversational RuBERT с весами и базовым порогом.

    Возвращает:
        Базовые ответы с восстановленными суммами.
    """
    checkpoint = torch.load(
        conversational_checkpoint, map_location="cpu", weights_only=True
    )
    threshold = checkpoint["threshold"] + 4
    model_name = "DeepPavlov/rubert-base-cased-conversational"
    revision = "adcef1f96fcd01a251690eb44bfd11d8e2a093dc"
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    collator = DataCollatorWithPadding(tokenizer)
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    model = AutoModelForQuestionAnswering.from_config(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    eligible = np.flatnonzero(baseline == "NONE")
    best = _local_candidates(frame.iloc[eligible], model, tokenizer, collator, 32)
    result = baseline.copy()
    for index, (text, margin) in zip(eligible, best):
        if margin >= threshold:
            result[index] = text
    return result
