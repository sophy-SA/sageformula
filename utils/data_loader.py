"""
データ読み込み・検証モジュール
==============================
CSV/Excelファイルの読み込み、データ検証、異常値処理を行う。
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Any
from enum import Enum


class AnomalyHandling(Enum):
    """空白・異常値の処理"""
    REMOVE = "除外"
    ZERO_FILL = "ゼロ化"
    CLIP = "指定値"


class OutlierHandling(Enum):
    """外れ値の処理"""
    INCLUDE = "含める"
    REMOVE = "除外"
    CLIP = "指定値"


class DataLoader:
    """データの読み込みと検証を行うクラス"""

    @staticmethod
    def load_file(filepath: str) -> Tuple[Optional[pd.DataFrame], str]:
        """
        ファイルを読み込む。

        Returns:
            (DataFrame, エラーメッセージ) - 成功時はエラーメッセージは空文字列
        """
        path = Path(filepath)
        if not path.exists():
            return None, f"ファイルが見つかりません: {filepath}"

        try:
            suffix = path.suffix.lower()
            if suffix == '.csv':
                df = pd.read_csv(filepath, encoding='utf-8')
            elif suffix in ('.xlsx', '.xls'):
                df = pd.read_excel(filepath, engine='openpyxl')
            else:
                return None, f"未対応のファイル形式: {suffix}"

            if df.empty:
                return None, "ファイルにデータがありません"

            if len(df.columns) < 2:
                return None, "2列以上のデータが必要です"

            return df, ""

        except UnicodeDecodeError:
            try:
                df = pd.read_csv(filepath, encoding='shift_jis')
                return df, ""
            except Exception as e2:
                return None, f"ファイルの読み込みに失敗しました: {e2}"
        except Exception as e:
            return None, f"ファイルの読み込みに失敗しました: {e}"

    @staticmethod
    def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
        """データの概要情報を取得"""
        summary = {
            'n_rows': len(df),
            'n_cols': len(df.columns),
            'columns': list(df.columns),
            'dtypes': {col: str(df[col].dtype) for col in df.columns},
            'stats': {},
        }

        for col in df.columns:
            try:
                numeric = pd.to_numeric(df[col], errors='coerce')
                valid = numeric.dropna()
                if len(valid) > 0:
                    summary['stats'][col] = {
                        'mean': float(valid.mean()),
                        'std': float(valid.std()) if len(valid) > 1 else 0.0,
                        'min': float(valid.min()),
                        'max': float(valid.max()),
                        'median': float(valid.median()),
                        'missing': int(numeric.isna().sum()),
                    }
            except Exception:
                pass

        return summary

    @staticmethod
    def validate_and_clean(df: pd.DataFrame,
                           target_col: str,
                           feature_cols: List[str],
                           anomaly_handling: AnomalyHandling = AnomalyHandling.REMOVE,
                           anomaly_clip_value: Optional[float] = None,
                           outlier_handling: OutlierHandling = OutlierHandling.INCLUDE,
                           outlier_clip_upper: Optional[float] = None,
                           outlier_clip_lower: Optional[float] = None,
                           ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray],
                                       List[str], str]:
        """
        データを検証・クリーニングし、数値配列に変換する。

        Args:
            df: 入力DataFrame
            target_col: ターゲット列名
            feature_cols: 特徴量列名リスト
            anomaly_handling: 空白・異常値（NaN, 非数値）の処理方法
            anomaly_clip_value: 異常値を指定値で埋める場合の値
            outlier_handling: 外れ値の処理方法
            outlier_clip_upper: 外れ値の上側クリップ値
            outlier_clip_lower: 外れ値の下側クリップ値

        Returns:
            (X, y, warnings_list, error_message)
        """
        warnings_list = []

        # 列の存在チェック
        all_cols = [target_col] + feature_cols
        missing_cols = [c for c in all_cols if c not in df.columns]
        if missing_cols:
            return None, None, [], f"列が見つかりません: {missing_cols}"

        # 使用する列を抽出（重複列名を回避するためユニーク化）
        unique_cols = list(dict.fromkeys(all_cols))  # 順序を保持してユニーク化
        data = df[unique_cols].copy()

        # 数値変換
        for col in unique_cols:
            data[col] = pd.to_numeric(data[col], errors='coerce')

        n_original = len(data)

        # --- 1. 空白・異常値（NaN）の処理 ---
        nan_mask = data.isna().any(axis=1)
        n_nan = int(nan_mask.sum())

        if n_nan > 0:
            warnings_list.append(
                f"{n_nan}行に欠損値・非数値データが検出されました"
            )

        if anomaly_handling == AnomalyHandling.REMOVE:
            data = data.dropna()
        elif anomaly_handling == AnomalyHandling.ZERO_FILL:
            data = data.fillna(0.0)
        elif anomaly_handling == AnomalyHandling.CLIP:
            fill_val = anomaly_clip_value if anomaly_clip_value is not None else 0.0
            data = data.fillna(fill_val)
            if n_nan > 0:
                warnings_list.append(
                    f"欠損値・非数値を {fill_val} に置換しました"
                )

        # --- 2. Inf値の処理（常に除外） ---
        inf_mask = np.isinf(data.values).any(axis=1)
        n_inf = int(inf_mask.sum())
        if n_inf > 0:
            warnings_list.append(f"{n_inf}行に無限大値が検出され除外されました")
            data = data[~inf_mask]

        # --- 3. 外れ値の処理 ---
        if outlier_handling != OutlierHandling.INCLUDE and len(data) > 0:
            for col in unique_cols:
                Q1 = data[col].quantile(0.25)
                Q3 = data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                outlier_mask = (data[col] < lower) | (data[col] > upper)
                n_outlier = int(outlier_mask.sum())

                if n_outlier > 0:
                    if outlier_handling == OutlierHandling.REMOVE:
                        warnings_list.append(
                            f"'{col}': {n_outlier}個の外れ値を除外"
                        )
                        data = data[~outlier_mask]
                    elif outlier_handling == OutlierHandling.CLIP:
                        clip_lo = outlier_clip_lower if outlier_clip_lower is not None else lower
                        clip_hi = outlier_clip_upper if outlier_clip_upper is not None else upper
                        data[col] = data[col].clip(lower=clip_lo, upper=clip_hi)
                        warnings_list.append(
                            f"'{col}': {n_outlier}個の外れ値を"
                            f"[{clip_lo:.4g}, {clip_hi:.4g}]にクリップ"
                        )

        n_cleaned = len(data)
        if n_cleaned < 3:
            return None, None, warnings_list, \
                f"有効なデータが{n_cleaned}行しかありません（最低3行必要）"

        if n_cleaned < n_original:
            warnings_list.append(
                f"有効データ: {n_cleaned}/{n_original}行"
            )

        y = data[target_col].values.astype(float)
        X = data[feature_cols].values.astype(float)

        return X, y, warnings_list, ""
