"""
ファイル出力モジュール
=====================
結果の保存（CSV, JSON, PNG）と日時プレフィックス生成。
"""

import os
import csv
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional


def get_output_dir() -> Path:
    """出力ディレクトリを取得（なければ作成）"""
    # 実行ファイルの場所をベースにする
    base = Path(__file__).resolve().parent.parent
    output_dir = base / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_timestamp_prefix() -> str:
    """日時プレフィックスを生成（YYYYMMDDhhmmss_）"""
    return datetime.now().strftime('%Y%m%d%H%M%S_')


def save_pareto_csv(solutions: list, filepath: str,
                    metric_name: str = "Error"):
    """Pareto front をCSV形式で保存"""
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Complexity', metric_name, 'Formula'])
        for sol in solutions:
            writer.writerow([sol.complexity, f'{sol.error:.8f}',
                            sol.formula_string])


def save_pareto_json(solutions: list, filepath: str,
                     metric_name: str = "Error"):
    """Pareto front をJSON形式で保存"""
    data = {
        'metric': metric_name,
        'pareto_front': [
            {
                'complexity': sol.complexity,
                'error': float(sol.error),
                'formula': sol.formula_string,
            }
            for sol in solutions
        ]
    }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_graph_data_csv(data_dict: Dict[str, np.ndarray], filepath: str):
    """グラフデータをCSV形式で保存"""
    max_len = max(len(v) for v in data_dict.values())

    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(list(data_dict.keys()))
        for i in range(max_len):
            row = []
            for key in data_dict:
                arr = data_dict[key]
                if i < len(arr):
                    row.append(f'{arr[i]:.8f}' if isinstance(arr[i], float)
                              else str(arr[i]))
                else:
                    row.append('')
            writer.writerow(row)


def save_prediction_csv(data: np.ndarray, columns: List[str],
                        prediction: np.ndarray, pred_col_name: str,
                        filepath: str):
    """予測結果をCSV形式で保存"""
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(columns + [pred_col_name])
        for i in range(len(data)):
            row = [f'{data[i, j]:.8f}' for j in range(data.shape[1])]
            row.append(f'{prediction[i]:.8f}')
            writer.writerow(row)
