"""Финальное применение адаптеров Qwen к ответам базовых моделей."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import PriceArray, ScoreArray

from .model import infer, load_adapter, load_qwen, write_csv


def _suppress(
    baseline: PriceArray, predictions: PriceArray, confidence: ScoreArray
) -> PriceArray:
    """Убрать цену, если Qwen уверенно ответил NONE.

    Параметры:
        baseline: Ответы базовых моделей.
        predictions: Ответы Qwen для тех же диалогов.
        confidence: Средние логарифмы вероятностей ответов Qwen. Порог равен −2.
    """
    return np.where(
        (baseline != "NONE") & (predictions == "NONE") & (confidence >= -2),
        "NONE",
        baseline,
    )


def _replace_prices(
    baseline: PriceArray,
    predictions: PriceArray,
    confidence: ScoreArray,
    threshold: float,
) -> PriceArray:
    """Заменить уже найденную цену уверенной ценой Qwen.

    Параметры:
        baseline: Ответы базовых моделей.
        predictions: Ответы Qwen в том же порядке.
        confidence: Средние логарифмы вероятностей токенов ответа Qwen.
        threshold: Минимальная уверенность для замены.
    """
    use = (baseline != "NONE") & (predictions != "NONE") & (confidence >= threshold)
    return np.where(use, predictions, baseline)


def predict_ensemble(
    test: pd.DataFrame,
    baseline: PriceArray,
    model_dir: Path,
    direct_lora: Path,
    realty_lora: Path,
    services_lora: Path,
    output_path: Path,
) -> Path:
    """Собрать финальную посылку из базовых ответов и трёх адаптеров Qwen.

    Параметры:
        test: Строки теста с полями chat_id, vertical и payload.
        baseline: Ответы базы в том же порядке, что и строки теста.
        model_dir: Каталог локального снимка Qwen3-8B.
        direct_lora: Адаптер первой эпохи для Goods и Transport.
        realty_lora: Адаптер первой эпохи дообучения для снятия ложных цен Realty.
        services_lora: Адаптер Services со шага 273 для замены суммы.
        output_path: Путь к CSV с колонками chat_id и target_price.

    Возвращает:
        Путь к записанному answer.csv.
    """
    if len(test) != len(baseline):
        raise ValueError("test and baseline must have the same number of rows")

    answer = baseline.copy()
    verticals = test["vertical"].to_numpy()
    goods_transport = np.isin(verticals, ("Goods", "Transport"))
    realty_positive = (verticals == "Realty") & (baseline != "NONE")
    services_positive = (verticals == "Services") & (baseline != "NONE")
    if (goods_transport | realty_positive | services_positive).any():
        device = torch.device("cuda")
        tokenizer, model = load_qwen(model_dir, device, training=False)
        started = time.monotonic()

        if goods_transport.any():
            load_adapter(model, direct_lora, device)
            pred, confidence = infer(
                model,
                tokenizer,
                test.loc[goods_transport],
                device,
                "Goods/Transport",
                started,
            )
            indices = np.flatnonzero(goods_transport)
            thresholds = np.where(verticals[indices] == "Goods", -0.5, -2.0)
            answer[indices] = np.where(confidence >= thresholds, pred, answer[indices])

        if realty_positive.any():
            load_adapter(model, realty_lora, device)
            pred, confidence = infer(
                model,
                tokenizer,
                test.loc[realty_positive],
                device,
                "Realty",
                started,
            )
            answer[realty_positive] = _suppress(
                answer[realty_positive], pred, confidence
            )

        if services_positive.any():
            load_adapter(model, services_lora, device)
            pred, confidence = infer(
                model,
                tokenizer,
                test.loc[services_positive],
                device,
                "Services",
                started,
            )
            answer[services_positive] = _replace_prices(
                answer[services_positive], pred, confidence, -2.0
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(
        pd.DataFrame({"chat_id": test["chat_id"], "target_price": answer}),
        output_path,
    )
    return output_path
