"""Промпт Qwen, генерация ответа и работа с весами LoRA."""

import json
import os
import time
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from common import PriceArray, ScoreArray
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

MAX_PROMPT = 1024
MAX_NEW = 32
BATCH = 2


class DialogRow(Protocol):
    """Описать поля записи с диалогом и эталонной ценой для обучения Qwen."""

    vertical: str
    payload: str
    target: str


class LoRA(torch.nn.Module):
    """Добавить к линейному слою обучаемую поправку низкого ранга."""

    def __init__(self: "LoRA", base: torch.nn.Linear, rank: int = 16) -> None:
        """Создать два слоя, из которых складывается поправка LoRA.

        Параметры:
            base: Исходный линейный слой Qwen.
            rank: Размер внутреннего пространства поправки.
        """
        super().__init__()
        self.base = base
        self.a = torch.nn.Linear(
            base.in_features,
            rank,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        self.b = torch.nn.Linear(
            rank,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        torch.nn.init.kaiming_uniform_(self.a.weight, a=5**0.5)
        torch.nn.init.zeros_(self.b.weight)
        self.scale = 32 / rank

    def forward(self: "LoRA", x: torch.Tensor) -> torch.Tensor:
        """Сложить выход исходного слоя с поправкой LoRA.

        Параметры:
            x: Входные скрытые состояния Qwen.
        """
        return self.base(x) + (self.b(self.a(x.float())) * self.scale).to(x.dtype)


def prompt_ids(tokenizer: PreTrainedTokenizerBase, row: DialogRow) -> list[int]:
    """Собрать вход для Qwen из категории, реплик с ролями и инструкции извлечь цену.

    Параметры:
        tokenizer: Токенизатор Qwen с его шаблоном диалога.
        row: Строка с категорией vertical и JSON-репликами в payload.

    Возвращает:
        Последние 1024 токена запроса вместе с приглашением к ответу.
    """
    dialog = json.loads(row.payload)
    conversation = "\n".join(
        ("Продавец: " if message["side"] else "Покупатель: ") + message["text"]
        for message in dialog
    )
    instruction = (
        "Найди максимальную цену, которую покупатель сам предложил или считает приемлемой "
        "за товар или услугу. Верни только точный фрагмент из реплики покупателя. "
        "Если своей цены нет, верни NONE."
    )
    content = f"Категория: {row.vertical}\n{conversation}\n{instruction}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer(prompt, add_special_tokens=False)["input_ids"][-MAX_PROMPT:]


def restore(value: str, payload: str) -> str:
    """Найти ответ Qwen как целый фрагмент внутри реплики покупателя.

    Параметры:
        value: Текст, сгенерированный моделью.
        payload: Диалог в JSON с ролями и текстами реплик.

    Возвращает:
        Дословная подстрока из реплики покупателя или NONE.
    """
    value = value.strip()
    if not value or value == "NONE":
        return "NONE"
    for message in json.loads(payload):
        if message["side"]:
            continue
        text = message["text"]
        start = text.find(value)
        while start >= 0:
            end = start + len(value)
            before, after = text[:start], text[end:]
            left = value[0].isdigit() and (
                before[-1:].isdigit()
                or (before[-1:] in (".", ",") and before[-2:-1].isdigit())
            )
            right = value[-1].isdigit() and (
                after[:1].isdigit()
                or (after[:1] in (".", ",") and after[1:2].isdigit())
            )
            if not left and not right:
                return text[start:end]
            start = text.find(value, start + 1)
    return "NONE"


def infer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    frame: pd.DataFrame,
    device: torch.device,
    label: str,
    started: float,
) -> tuple[PriceArray, ScoreArray]:
    """Сгенерировать ответы и оценить уверенность Qwen.

    Параметры:
        model: Модель с уже загруженным адаптером LoRA.
        tokenizer: Токенизатор этой модели.
        frame: Диалоги в нужном порядке с полями vertical и payload.
        device: Устройство, на котором находится модель.
        label: Метка этапа для журнала.
        started: Начальное значение time.monotonic для вывода прошедшего времени.

    Возвращает:
        Цены или NONE и средние логарифмы вероятностей токенов ответа.
    """
    model.eval()
    predictions, confidence = [], []
    rows = list(frame.itertuples(index=False))

    for base in range(0, len(rows), BATCH):
        chunk = rows[base : base + BATCH]
        ids = [prompt_ids(tokenizer, row) for row in chunk]
        batch = tokenizer.pad(
            [{"input_ids": item} for item in ids], padding=True, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            output = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=MAX_NEW,
                return_dict_in_generate=True,
                output_scores=True,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = output.sequences[:, batch["input_ids"].shape[1] :]
        for i, row in enumerate(chunk):
            tokens, logps = [], []
            for j, token in enumerate(generated[i].tolist()):
                if token == tokenizer.eos_token_id:
                    break
                tokens.append(token)
                logps.append(
                    float(F.log_softmax(output.scores[j][i].float(), dim=-1)[token])
                )

            raw = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            value = restore(raw, row.payload)
            predictions.append(value)
            confidence.append(
                float(np.mean(logps))
                if logps and (raw == "NONE" or value != "NONE")
                else float("-inf")
            )

        if base % 200 == 0:
            print(
                f"{label} rows={min(base + len(chunk), len(rows))}/{len(rows)} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )
    return np.array(predictions, dtype=object), np.array(confidence)


def load_qwen(
    model_dir: Path, device: torch.device, training: bool = True
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Загрузить локальный Qwen и добавить LoRA к последним 24 слоям.

    Параметры:
        model_dir: Каталог снимка Qwen3-8B с токенизатором.
        device: Устройство, на которое переносим модель.
        training: Включить gradient checkpointing и градиенты на входе для обучения.

    Возвращает:
        Токенизатор и Qwen с подключёнными слоями LoRA.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, padding_side="left"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for layer in model.model.layers[-24:]:
        for module, names in [
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ]:
            for name in names:
                setattr(module, name, LoRA(getattr(module, name)))

    if training:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    return tokenizer, model


def save_adapter(model: PreTrainedModel, path: Path) -> None:
    """Записать в один файл только обучаемые параметры LoRA.

    Параметры:
        model: Qwen с адаптерами.
        path: Путь к итоговому файлу .pt.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    state = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_adapter(model: PreTrainedModel, path: Path, device: torch.device) -> None:
    """Подставить сохранённые веса в уже созданные слои LoRA.

    Параметры:
        model: Qwen с адаптерами той же структуры.
        path: Путь к файлу .pt с параметрами LoRA.
        device: Устройство для загрузки тензоров.
    """
    state = torch.load(path, map_location=device, weights_only=True)
    expected = {name for name, param in model.named_parameters() if param.requires_grad}
    if not isinstance(state, dict) or state.keys() != expected:
        raise ValueError(f"Не совпадают имена параметров LoRA в {path}")
    model.load_state_dict(state, strict=False)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Заменить CSV после завершения записи во временный файл.

    Параметры:
        frame: Таблица, у которой индекс не входит в CSV.
        path: Путь к итоговому файлу.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
