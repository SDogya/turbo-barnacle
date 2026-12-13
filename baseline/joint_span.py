"""Модель с совместной оценкой начала и конца цены."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import PriceArray, read_rows
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.tokenization_utils_base import BatchEncoding

from .spans import encode_dialogue, label_dialogue

MAX_ANSWER_TOKENS = 24


def _lattice(
    model: PreTrainedModel,
    inputs: dict[str, torch.Tensor],
    turns: torch.Tensor,
    cls: torch.Tensor,
    projections: tuple[torch.nn.Linear, torch.nn.Linear] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Оценить пары токенов, лежащие внутри одной реплики покупателя.

    Параметры:
        model: RuBERT с головой оценки границ.
        inputs: Токены и маски одного пакета диалогов на устройстве модели.
        turns: Номер реплики покупателя для каждого токена. Ноль пропускаем.
        cls: Позиции CLS для оценки ответа NONE.
        projections: Две проекции границ. None использует сумму независимых оценок.

    Возвращает:
        Оценки пар токенов, маска допустимых пар и оценки NONE.
    """
    device = turns.device
    hidden = model.bert(**inputs).last_hidden_state
    logits = model.qa_outputs(hidden)
    batch, length = turns.shape
    starts = torch.arange(length, device=device)[:, None]
    ends = starts + torch.arange(MAX_ANSWER_TOKENS, device=device)[None, :]
    safe = ends.clamp(max=length - 1)
    valid = (
        (turns[:, :, None] > 0)
        & (turns[:, :, None] == turns[:, safe])
        & (ends < length)
    )
    scores = logits[:, :, 0, None] + logits[:, safe, 1]
    if projections is not None:
        u, v = projections
        left, right = u(hidden), v(hidden)
        scores = scores + (left[:, :, None, :] * right[:, safe, :]).sum(-1)
    rows = torch.arange(batch, device=device)
    null = logits[rows, cls, 0] + logits[rows, cls, 1]
    if projections is not None:
        null = null + (u(hidden)[rows, cls] * v(hidden)[rows, cls]).sum(-1)
    return scores, valid, null


def _infer_spans(
    frame: pd.DataFrame,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    collator: DataCollatorWithPadding,
    device: torch.device,
    projections: tuple[torch.nn.Linear, torch.nn.Linear] | None,
) -> list[tuple[str, float]]:
    """Найти лучший фрагмент и его отрыв от ответа NONE для каждого диалога.

    Параметры:
        frame: Диалоги в нужном порядке.
        model: Модель с обученной головой оценки границ.
        tokenizer: Токенизатор этой модели.
        collator: Функция дополнения токенов до одной длины.
        device: Устройство модели.
        projections: Две проекции для совместной оценки границ. None использует независимые оценки.
    """
    model.eval()
    if projections is not None:
        for projection in projections:
            projection.eval()
    eval_batch_size = 32
    outputs = []
    for base in range(0, len(frame), eval_batch_size):
        encoded = [
            encode_dialogue(tokenizer, row)
            for row in frame.iloc[base : base + eval_batch_size].itertuples(index=False)
        ]
        batch = collator([item[0] for item in encoded])
        length = batch["input_ids"].shape[1]
        turn_ids = []
        for _, offsets, turns, _, _ in encoded:
            ids = [0] * length
            for turn_id, (start, end, _) in enumerate(turns, start=1):
                for i, (left, right) in enumerate(offsets):
                    if right > left >= start and right <= end:
                        ids[i] = turn_id
            turn_ids.append(ids)
        turns = torch.tensor(turn_ids, device=device)
        cls = torch.tensor([item[3] for item in encoded], device=device)
        inputs = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            scores, valid, null = _lattice(model, inputs, turns, cls, projections)
            margins = scores - null[:, None, None]
            best, indices = (
                margins.masked_fill(~valid, float("-inf")).flatten(1).max(dim=1)
            )
        for i, (_, offsets, _, _, text) in enumerate(encoded):
            if not torch.isfinite(best[i]):
                outputs.append(("NONE", float("-inf")))
            else:
                start = indices[i].item() // MAX_ANSWER_TOKENS
                end = start + indices[i].item() % MAX_ANSWER_TOKENS
                outputs.append(
                    (text[offsets[start][0] : offsets[end][1]], best[i].item())
                )
    return outputs


def predict_transport(
    frame: pd.DataFrame,
    conversational_checkpoint: Path,
    joint_checkpoint: Path,
) -> PriceArray:
    """Применить сохранённую модель совместной оценки границ к Transport.

    Параметры:
        frame: Диалоги категории Transport.
        conversational_checkpoint: Чекпойнт Conversational RuBERT, из которого берём базовый порог.
        joint_checkpoint: Файл с RuBERT и двумя обученными проекциями границ.

    Возвращает:
        Цены или NONE в порядке frame.
    """
    model_name = "DeepPavlov/rubert-base-cased-conversational"
    revision = "adcef1f96fcd01a251690eb44bfd11d8e2a093dc"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = torch.load(conversational_checkpoint, map_location="cpu", weights_only=True)
    joint = torch.load(joint_checkpoint, map_location="cpu", weights_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    collator = DataCollatorWithPadding(tokenizer)
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    model = AutoModelForQuestionAnswering.from_config(config)
    model.load_state_dict(joint["model"])
    model.to(device).eval()
    u = torch.nn.Linear(config.hidden_size, 16, bias=False)
    v = torch.nn.Linear(config.hidden_size, 16, bias=False)
    u.load_state_dict(joint["u"])
    v.load_state_dict(joint["v"])
    u.to(device)
    v.to(device)
    outputs = _infer_spans(frame, model, tokenizer, collator, device, (u, v))
    threshold = base["threshold"] + 1
    return np.asarray(
        [text if margin >= threshold else "NONE" for text, margin in outputs],
        dtype=object,
    )


def train_joint_span(
    data_dir: Path, conversational_checkpoint: Path, output_path: Path
) -> Path:
    """Обучить Joint Span на исходной обучающей выборке одну эпоху.

    Параметры:
        data_dir: Каталог с исходным файлом train.csv.
        conversational_checkpoint: Файл best_checkpoint.pt с базовыми весами и порогом.
        output_path: Путь для сохранения модели и проекций в формате .pt.

    Возвращает:
        Путь к сохранённому чекпойнту Joint Span.
    """
    seed = 42
    data_dir = Path(data_dir)
    conversational_checkpoint = Path(conversational_checkpoint)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_name = "DeepPavlov/rubert-base-cased-conversational"
    revision = "adcef1f96fcd01a251690eb44bfd11d8e2a093dc"
    batch_size = 8
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    train_df = read_rows(data_dir / "train.csv")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    collator = DataCollatorWithPadding(tokenizer)
    checkpoint = torch.load(
        conversational_checkpoint, map_location="cpu", weights_only=True
    )

    train_features = []
    for row in train_df.itertuples(index=False):
        prepared = encode_dialogue(tokenizer, row)
        labeled = label_dialogue(prepared, row.target)
        if labeled is None:
            continue
        inputs, gold_start, gold_end = labeled
        _, offsets, turns, cls, _ = prepared
        turn_ids = [0] * len(offsets)
        gold_spans = []
        for turn_id, (start, end, text) in enumerate(turns, start=1):
            for i, (left, right) in enumerate(offsets):
                if right > left >= start and right <= end:
                    turn_ids[i] = turn_id
            if row.target != "NONE":
                at = text.find(row.target)
                while at >= 0:
                    char_start, char_end = start + at, start + at + len(row.target)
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
                        gold_spans.append((first, last))
                    at = text.find(row.target, at + 1)
        if row.target == "NONE":
            gold_spans.append((cls, cls))
        inputs["start_positions"], inputs["end_positions"] = gold_start, gold_end
        gold_spans = [(a, b) for a, b in gold_spans if b - a < MAX_ANSWER_TOKENS]
        if gold_spans:
            train_features.append((inputs, turn_ids, gold_spans, cls))

    def collate_training(
        items: list[tuple[BatchEncoding, list[int], list[tuple[int, int]], int]],
    ) -> tuple[BatchEncoding, torch.Tensor, list[list[tuple[int, int]]], torch.Tensor]:
        """Дополнить пакет входов и сохранить разметку пар границ.

        Параметры:
            items: Входы модели, номера реплик, эталонные пары границ и позиции CLS.

        Возвращает:
            Дополненный пакет, номера реплик, допустимые эталонные пары и позиции CLS.
        """
        batch = collator([item[0] for item in items])
        length = batch["input_ids"].shape[1]
        turns = torch.tensor(
            [item[1] + [0] * (length - len(item[1])) for item in items]
        )
        return (
            batch,
            turns,
            [item[2] for item in items],
            torch.tensor([item[3] for item in items]),
        )

    torch.manual_seed(seed)
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_name, revision=revision, use_safetensors=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    for parameter in model.bert.embeddings.parameters():
        parameter.requires_grad_(False)
    for layer in model.bert.encoder.layer[:8]:
        for parameter in layer.parameters():
            parameter.requires_grad_(False)
    u = torch.nn.Linear(model.config.hidden_size, 16, bias=False).to(device)
    v = torch.nn.Linear(model.config.hidden_size, 16, bias=False).to(device)
    torch.nn.init.zeros_(v.weight)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": 5e-6},
            {"params": list(u.parameters()) + list(v.parameters()), "lr": 0.0001},
        ]
    )
    scaler = torch.cuda.amp.GradScaler()
    loader = DataLoader(
        train_features, batch_size=batch_size, shuffle=True, collate_fn=collate_training
    )

    def joint_loss(
        scores: torch.Tensor,
        valid: torch.Tensor,
        null: torch.Tensor,
        gold_spans: list[list[tuple[int, int]]],
        cls: torch.Tensor,
    ) -> torch.Tensor:
        """Вычислить loss по всем допустимым эталонным позициям цены.

        Параметры:
            scores: Оценки пар токенов.
            valid: Маска пар в пределах одной реплики покупателя.
            null: Оценки ответа NONE.
            gold_spans: Эталонные пары границ для диалогов пакета.
            cls: Позиции CLS, представляющие ответ NONE.

        Возвращает:
            Средний отрицательный логарифм вероятности эталонных ответов.
        """
        batch_size, _, width = scores.shape
        flat = scores.masked_fill(~valid, float("-inf")).reshape(batch_size, -1)
        all_scores = torch.cat([null[:, None], flat], dim=1)
        gold = torch.zeros_like(all_scores, dtype=torch.bool)
        for row, spans in enumerate(gold_spans):
            for start, end in spans:
                if start == int(cls[row]) and end == int(cls[row]):
                    gold[row, 0] = True
                elif end - start < width and bool(valid[row, start, end - start]):
                    gold[row, 1 + start * width + end - start] = True
        return (
            torch.logsumexp(all_scores, dim=1)
            - torch.logsumexp(all_scores.masked_fill(~gold, float("-inf")), dim=1)
        ).mean()

    model.train()
    u.train()
    v.train()
    for batch, turns, gold, cls in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batch.pop("start_positions")
        batch.pop("end_positions")
        turns, cls = turns.to(device), cls.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            scores, valid, null = _lattice(model, batch, turns, cls, (u, v))
            loss = joint_loss(scores.float(), valid, null.float(), gold, cls)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    torch.save(
        {"model": model.state_dict(), "u": u.state_dict(), "v": v.state_dict()},
        output_path,
    )
    return output_path
