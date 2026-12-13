"""Обучение адаптеров Qwen для категорий объявления."""

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import read_rows

from .model import load_adapter, load_qwen, save_adapter
from .optimization import fit_epoch

SEED = 42


def _device() -> torch.device:
    """Вернуть CUDA-устройство с поддержкой BF16."""
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8, (
        "Для обучения нужен CUDA GPU с поддержкой BF16"
    )
    return torch.device("cuda")


def _seed() -> None:
    """Зафиксировать сид Python, NumPy и PyTorch."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def _sample_training(train: pd.DataFrame) -> pd.DataFrame:
    """Взять все Services и прежнюю подвыборку остальных диалогов.

    Параметры:
        train: Таблица train.csv с категорией, целью и JSON диалога.
    """
    services = train[train["vertical"] == "Services"]
    other = train[train["vertical"] != "Services"]
    positive = other[other["target"] != "NONE"].sample(
        n=min(4000, (other["target"] != "NONE").sum()), random_state=SEED
    )
    candidates = other[
        (other["target"] == "NONE")
        & other["payload"].map(
            lambda payload: any(
                re.search(r"\d", message["text"])
                for message in json.loads(payload)
                if not message["side"]
            )
        )
    ]
    none = candidates.sample(n=min(2000, len(candidates)), random_state=SEED)
    return pd.concat([services, positive, none], ignore_index=True)


def train_initial_qwen(data_dir: Path, model_dir: Path, output_dir: Path) -> None:
    """Обучить Qwen две эпохи на выборке из четырёх категорий.

    Параметры:
        data_dir: Каталог с исходным train.csv.
        model_dir: Каталог локальной модели Qwen3-8B.
        output_dir: Каталог для файлов lora-1.pt и lora-2.pt.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    _seed()
    device = _device()
    train = read_rows(data_dir / "train.csv")
    rows = list(_sample_training(train).itertuples(index=False))
    tokenizer, model = load_qwen(model_dir, device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=1e-4,
    )
    for epoch in (1, 2):
        fit_epoch(
            model,
            tokenizer,
            rows,
            optimizer,
            device,
            SEED + epoch,
            progress=f"epoch={epoch}",
        )
        save_adapter(model, output_dir / f"lora-{epoch}.pt")


def train_realty_services(
    data_dir: Path, model_dir: Path, init_lora: Path, output_path: Path
) -> Path:
    """Обучить адаптер Realty и Services одну эпоху, сохранив LoRA.

    Параметры:
        data_dir: Каталог с исходным train.csv.
        model_dir: Каталог локальной модели Qwen3-8B.
        init_lora: Исходный адаптер lora-2.pt.
        output_path: Путь для обученного файла адаптера.

    Возвращает:
        Путь к сохранённому адаптеру.
    """
    _seed()
    device = _device()
    train = read_rows(data_dir / "train.csv")
    training = train[train["vertical"].isin(["Services", "Realty"])].copy()
    training = training[
        training.apply(
            lambda row: (
                row["target"] == "NONE"
                or any(
                    row["target"] in message["text"]
                    for message in json.loads(row["payload"])
                    if not message["side"]
                )
            ),
            axis=1,
        )
    ]
    tokenizer, model = load_qwen(model_dir, device)
    load_adapter(model, init_lora, device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=5e-5,
    )
    fit_epoch(
        model,
        tokenizer,
        list(training.itertuples(index=False)),
        optimizer,
        device,
        SEED + 1,
    )
    save_adapter(model, output_path)
    return output_path


def train_services(
    data_dir: Path, model_dir: Path, init_lora: Path, output_path: Path
) -> Path:
    """Дообучить адаптер Services до исходного шага 273.

    Параметры:
        data_dir: Каталог с исходным train.csv.
        model_dir: Каталог локальной модели Qwen3-8B.
        init_lora: Адаптер, с которого начинается дообучение.
        output_path: Путь для адаптера шага 273.

    Возвращает:
        Путь к сохранённому адаптеру.
    """
    _seed()
    device = _device()
    train = read_rows(data_dir / "train.csv")
    train = train[train["vertical"] == "Services"].reset_index(drop=True)
    tokenizer, model = load_qwen(model_dir, device)
    load_adapter(model, init_lora, device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=5e-5,
    )
    updates = fit_epoch(
        model,
        tokenizer,
        list(train.itertuples(index=False)),
        optimizer,
        device,
        SEED,
        max_updates=273,
    )
    if updates < 273:
        raise ValueError(f"Для адаптера Services нужно 273 шага, выполнено {updates}")
    save_adapter(model, output_path)
    return output_path
