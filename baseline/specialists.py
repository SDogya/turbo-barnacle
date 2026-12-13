"""Обучение модели извлечения цен для категории Realty."""

import random
from pathlib import Path

import numpy as np
import torch
from common import read_rows
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from .spans import training_features


def train_realty(
    data_dir: Path, conversational_checkpoint: Path, output_path: Path
) -> Path:
    """Дообучить Conversational RuBERT на Realty одну эпоху.

    Параметры:
        data_dir: Каталог с исходным файлом train.csv.
        conversational_checkpoint: Файл best_checkpoint.pt с базовыми весами RuBERT.
        output_path: Путь для сохранения словаря весов модели в формате .pt.

    Возвращает:
        Путь к сохранённому чекпойнту Realty.
    """
    data_dir = Path(data_dir)
    conversational_checkpoint = Path(conversational_checkpoint)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    seed = 42
    model_name = "DeepPavlov/rubert-base-cased-conversational"
    revision = "adcef1f96fcd01a251690eb44bfd11d8e2a093dc"
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    train_df = read_rows(data_dir / "train.csv")
    train_df = train_df[train_df["vertical"] == "Realty"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    collator = DataCollatorWithPadding(tokenizer)
    features = training_features(tokenizer, train_df.itertuples(index=False))
    loader = DataLoader(features, batch_size=8, shuffle=True, collate_fn=collator)

    checkpoint = torch.load(
        conversational_checkpoint, map_location="cpu", weights_only=True
    )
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

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=5e-6,
    )
    scaler = torch.cuda.amp.GradScaler()
    model.train()
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model(**batch).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    torch.save(
        {key: value.detach().cpu() for key, value in model.state_dict().items()},
        output_path,
    )
    return output_path
