"""Подготовка обучающих батчей и шаги оптимизатора Qwen."""

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .model import BATCH, MAX_NEW, DialogRow, prompt_ids

ACCUMULATION = 4


def train_batch(
    tokenizer: PreTrainedTokenizerBase, rows: list[DialogRow], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Собрать пакет для обучения на ответах с дополнением слева.

    Параметры:
        tokenizer: Токенизатор Qwen.
        rows: Диалоги с эталонной строкой target.
        device: Устройство для входных тензоров.

    Возвращает:
        Токены, маска, метки и число нужных логитов. None, если все ответы превышают лимит.
    """
    sequences, targets = [], []
    for row in rows:
        prompt = prompt_ids(tokenizer, row)
        target = tokenizer(row.target, add_special_tokens=False)["input_ids"] + [
            tokenizer.eos_token_id
        ]
        if len(target) > MAX_NEW:
            continue
        sequences.append(prompt + target)
        targets.append(len(target))
    if not sequences:
        return None
    length = max(map(len, sequences))
    ids = torch.full(
        (len(sequences), length),
        tokenizer.pad_token_id,
        dtype=torch.long,
        device=device,
    )
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (sequence, target_length) in enumerate(zip(sequences, targets)):
        ids[i, -len(sequence) :] = torch.tensor(sequence, device=device)
        mask[i, -len(sequence) :] = 1
        labels[i, -target_length:] = ids[i, -target_length:]
    return ids, mask, labels, max(targets) + 1


def fit_epoch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[DialogRow],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    seed: int,
    progress: str | None = None,
    max_updates: int | None = None,
) -> int:
    """Обучить адаптеры на одной эпохе с накоплением градиента.

    Параметры:
        model: Qwen с подключёнными адаптерами LoRA.
        tokenizer: Токенизатор этой модели.
        rows: Обучающие диалоги с эталонными ответами.
        optimizer: Оптимизатор параметров LoRA.
        device: CUDA-устройство для обучения.
        seed: Сид для перестановки строк этой эпохи.
        progress: Префикс сообщения о ходе обучения; None отключает печать.
        max_updates: Максимальное число шагов оптимизатора; None проходит всю эпоху.

    Возвращает:
        Число шагов оптимизатора.
    """
    model.train()
    optimizer.zero_grad()
    order = np.random.default_rng(seed).permutation(len(rows))
    accumulated = updates = batches = 0

    for base in range(0, len(order), BATCH):
        batch = train_batch(
            tokenizer, [rows[index] for index in order[base : base + BATCH]], device
        )
        if batch is None:
            continue

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = target_loss(model, batch)
        (loss / ACCUMULATION).backward()
        accumulated += 1
        batches += 1

        seen = min(base + BATCH, len(rows))
        if accumulated == ACCUMULATION or seen == len(rows):
            optimizer.step()
            optimizer.zero_grad()
            accumulated = 0
            updates += 1
            if max_updates is not None and updates >= max_updates:
                break
        if progress is not None and batches % 100 == 0:
            print(f"{progress} batches={batches} loss={loss.item():.4f}", flush=True)

    if accumulated:
        optimizer.step()
        optimizer.zero_grad()
        updates += 1
    return updates


def target_loss(
    model: PreTrainedModel, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
) -> torch.Tensor:
    """Посчитать кросс-энтропию только по токенам эталонного ответа.

    Параметры:
        model: Модель Qwen, для которой считаем ошибку.
        batch: Выход train_batch с токенами, маской, метками и шириной блока логитов.
    """
    ids, mask, labels, keep = batch
    logits = model(
        input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=keep
    ).logits
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.size(-1)),
        labels[:, -keep + 1 :].reshape(-1),
        ignore_index=-100,
    )
