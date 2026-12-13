"""Чтение CSV и оценка F1."""

from pathlib import Path
from typing import TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import NDArray

PriceArray: TypeAlias = NDArray[np.object_]
ScoreArray: TypeAlias = NDArray[np.float64]


def read_rows(path: Path) -> pd.DataFrame:
    """Прочитать CSV, сохранив chat_id и пустые значения в виде строк.

    Параметры:
        path: Путь к файлу с диалогами или предсказаниями.
    """
    return pd.read_csv(path, dtype={"chat_id": str}, keep_default_na=False)


def f1(actual: PriceArray, pred: PriceArray) -> float:
    """Посчитать F1 по точному совпадению цены.

    Параметры:
        actual: Эталонные фрагменты цены или NONE.
        pred: Предсказания для тех же диалогов в том же порядке.
    """
    total = np.count_nonzero(actual != "NONE") + np.count_nonzero(pred != "NONE")
    correct = np.count_nonzero((actual == pred) & (actual != "NONE"))
    return float(2 * correct / total) if total else 0.0
