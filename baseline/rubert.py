"""Обучение RuBERT и извлечение цен из его чекпойнтов."""

import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import PriceArray, f1, read_rows
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from .spans import ScoredSpan, encode_dialogue, predict_spans, training_features


def predict_rubert(
    test_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    *,
    buyer_only: bool = False,
) -> Path:
    """Вычислить цены на тесте с сохранёнными весами и порогом RuBERT.

    Параметры:
        test_path: Путь к test.csv организатора.
        checkpoint_path: Файл .pt с весами модели и порогом, выбранным по F1.
        output_path: Путь к выходному CSV.
        buyer_only: Выбрать RuBERT-tiny2 и оставить только реплики покупателя.

    Возвращает:
        Путь к записанному answer.csv.
    """
    model_name = (
        "cointegrated/rubert-tiny2"
        if buyer_only
        else "DeepPavlov/rubert-base-cased-conversational"
    )
    revision = "main" if buyer_only else "adcef1f96fcd01a251690eb44bfd11d8e2a093dc"
    test_df = read_rows(test_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    model = AutoModelForQuestionAnswering.from_config(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    collator = DataCollatorWithPadding(tokenizer)
    encoded = [
        encode_dialogue(tokenizer, row, buyer_only=buyer_only)
        for row in test_df.itertuples(index=False)
    ]
    outputs = predict_spans(model, collator, encoded, device)
    answer = pd.DataFrame(
        {
            "chat_id": test_df["chat_id"].astype(str),
            "target_price": [
                text if margin >= checkpoint["threshold"] else "NONE"
                for text, margin in outputs
            ],
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    answer.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)
    return output_path


def predict_baseline_spans(
    test: pd.DataFrame,
    conversational_checkpoint: Path,
    realty_checkpoint: Path,
) -> PriceArray:
    """Получить цены Conversational RuBERT, применить порог Goods и заменить ответы Realty специалистом.

    Параметры:
        test: Диалоги теста в порядке будущего CSV.
        conversational_checkpoint: Чекпойнт Conversational RuBERT с весами и базовым порогом.
        realty_checkpoint: Файл весов модели Realty, дообученной отдельно.

    Возвращает:
        Массив цен или NONE в порядке test.
    """
    model_name = "DeepPavlov/rubert-base-cased-conversational"
    revision = "adcef1f96fcd01a251690eb44bfd11d8e2a093dc"
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    checkpoint = torch.load(
        conversational_checkpoint, map_location="cpu", weights_only=True
    )
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    model = AutoModelForQuestionAnswering.from_config(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    collator = DataCollatorWithPadding(tokenizer)
    encoded = [encode_dialogue(tokenizer, row) for row in test.itertuples(index=False)]
    threshold = checkpoint["threshold"]
    predictions = np.asarray(
        [
            text if margin >= threshold else "NONE"
            for text, margin in predict_spans(model, collator, encoded, device)
        ],
        dtype=object,
    )
    verticals = test["vertical"].to_numpy()
    goods = np.flatnonzero(verticals == "Goods")
    goods_outputs = predict_spans(model, collator, [encoded[i] for i in goods], device)
    predictions[goods] = [
        text if margin >= threshold + 2 else "NONE" for text, margin in goods_outputs
    ]

    realty = np.flatnonzero(verticals == "Realty")
    if realty.size:
        model.load_state_dict(
            torch.load(realty_checkpoint, map_location="cpu", weights_only=True)
        )
        realty_outputs = predict_spans(
            model, collator, [encoded[i] for i in realty], device
        )
        predictions[realty] = [
            text if margin >= threshold - 1 else "NONE"
            for text, margin in realty_outputs
        ]
    return predictions


def train_rubert(
    data_dir: str | Path, output_dir: str | Path, *, buyer_only: bool = False
) -> Path:
    """Дообучить RuBERT, выбрать эпоху и порог на валидации и записать ответ.

    Параметры:
        data_dir: Папка с train.csv, val.csv и test.csv.
        output_dir: Папка для чекпойнта и answer.csv.
        buyer_only: Выбрать RuBERT-tiny2 и исключить реплики продавца.

    Возвращает:
        Папка с результатами.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = 42
    model_name = (
        "cointegrated/rubert-tiny2"
        if buyer_only
        else "DeepPavlov/rubert-base-cased-conversational"
    )
    revision = "main" if buyer_only else "adcef1f96fcd01a251690eb44bfd11d8e2a093dc"
    batch_size, learning_rate, epoch_limit = 8, 2e-5, 25

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"model={model_name}", flush=True)

    train_df, val_df, test_df = (
        read_rows(data_dir / name) for name in ("train.csv", "val.csv", "test.csv")
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_name, revision=revision, use_safetensors=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    collator = DataCollatorWithPadding(tokenizer)

    features = training_features(
        tokenizer, train_df.itertuples(index=False), buyer_only=buyer_only
    )
    train_loader = DataLoader(
        features, batch_size=batch_size, shuffle=True, collate_fn=collator
    )
    val_encoded = [
        encode_dialogue(tokenizer, row, buyer_only=buyer_only)
        for row in val_df.itertuples(index=False)
    ]
    verticals = val_df["vertical"].to_numpy()
    true_values = val_df["target"].to_numpy()
    vertical_masks = {
        name: verticals == name for name in ["Goods", "Transport", "Realty", "Services"]
    }

    def official_scores(predictions: np.ndarray) -> dict[str, float]:
        """Посчитать F1 для каждой категории валидации.

        Параметры:
            predictions: Предсказанные цены или NONE в порядке строк валидации.
        """
        return {
            vertical: f1(true_values[mask], predictions[mask])
            for vertical, mask in vertical_masks.items()
        }

    def tune_threshold(
        outputs: list[ScoredSpan],
    ) -> tuple[float, float, dict[str, float]]:
        """Выбрать порог оценки фрагмента по среднему F1 четырёх категорий.

        Параметры:
            outputs: Лучший фрагмент и его оценка для каждой строки валидации.

        Возвращает:
            Порог, средний F1 и оценки по категориям.
        """
        texts = np.asarray([text for text, _ in outputs])
        margins = np.asarray([margin for _, margin in outputs])
        thresholds = np.r_[np.unique(margins[np.isfinite(margins)]), np.inf]
        best_threshold, best_macro, best_scores = float("inf"), -1.0, {}
        for threshold in thresholds:
            guesses = np.where(margins >= threshold, texts, "NONE")
            scores = official_scores(guesses)
            macro = np.mean(list(scores.values()))
            if macro > best_macro:
                best_threshold, best_macro, best_scores = (
                    float(threshold),
                    float(macro),
                    scores,
                )
        return best_threshold, best_macro, best_scores

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_macro = -1.0
    for epoch in range(1, epoch_limit + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val_outputs = predict_spans(model, collator, val_encoded, device)
        threshold, macro, scores = tune_threshold(val_outputs)
        if macro > best_macro:
            best_macro = macro
            checkpoint = {
                "epoch": epoch,
                "threshold": threshold,
                "macro_f1": macro,
                "vertical_f1": scores,
                "model_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
            }
            torch.save(checkpoint, output_dir / "best_checkpoint.pt")
        print(
            f"epoch={epoch} loss={np.mean(losses):.4f} "
            f"val_macro_f1={macro:.6f} services_f1={scores['Services']:.6f}"
        )

    checkpoint = torch.load(output_dir / "best_checkpoint.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    best_epoch, best_threshold = checkpoint["epoch"], checkpoint["threshold"]
    best_macro, best_scores = checkpoint["macro_f1"], checkpoint["vertical_f1"]
    model.eval()
    print(f"selected_epoch={best_epoch} threshold={best_threshold:.8f}")
    print("val_f1:", best_scores)
    print(f"val_macro_f1={best_macro:.6f}")
    test_encoded = [
        encode_dialogue(tokenizer, row, buyer_only=buyer_only)
        for row in test_df.itertuples(index=False)
    ]
    test_outputs = predict_spans(model, collator, test_encoded, device)
    answer = pd.DataFrame(
        {
            "chat_id": test_df["chat_id"].astype(str),
            "target_price": [
                text if margin >= best_threshold else "NONE"
                for text, margin in test_outputs
            ],
        }
    )
    answer.to_csv(output_dir / "answer.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"answer_rows={len(answer)}")
    return output_dir
