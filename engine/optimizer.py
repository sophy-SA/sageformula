"""
探索設定と係数最適化モジュール
================================
SearchConfig: 探索パラメータ設定
ErrorMetric: 精度指標の列挙型
CoefficientOptimizer: ハイブリッド係数最適化
"""

import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Set
from enum import Enum

from .expression import (
    OperatorType, EnhancedExpression,
    FUNC_GROUP_BASIC, FUNC_GROUP_TRIG, FUNC_GROUP_EXP, FUNC_GROUP_NORMAL,
)


# =============================================================================
# 精度指標
# =============================================================================

class ErrorMetric(Enum):
    """精度指標の種類"""
    ONE_MINUS_R2 = "1-R2"
    MAE = "MAE"
    RMSE = "RMSE"
    HUBER = "Huber"
    ERROR_RATE = "Error Rate"

    @property
    def display_name(self) -> str:
        """GUI表示用の名前"""
        names = {
            ErrorMetric.ONE_MINUS_R2: "1 - R\u00B2\uFF08\u6C7A\u5B9A\u4FC2\u6570\uFF09",
            ErrorMetric.MAE: "MAE\uFF08\u5E73\u5747\u7D76\u5BFE\u8AA4\u5DEE\uFF09",
            ErrorMetric.RMSE: "RMSE\uFF08\u5E73\u5747\u4E8C\u4E57\u8AA4\u5DEE\uFF09",
            ErrorMetric.HUBER: "Huber\u640D\u5931",
            ErrorMetric.ERROR_RATE: "\u8AA4\u5DEE\u7387",
        }
        return names.get(self, self.value)


def compute_error(y_true: np.ndarray, y_pred: np.ndarray,
                  metric: ErrorMetric) -> float:
    """指定された精度指標でエラーを計算する"""
    if len(y_true) == 0:
        return float('inf')

    try:
        if metric == ErrorMetric.ONE_MINUS_R2:
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            if ss_tot < 1e-10:
                return 0.0 if ss_res < 1e-10 else float('inf')
            return ss_res / ss_tot

        elif metric == ErrorMetric.MAE:
            return float(np.mean(np.abs(y_true - y_pred)))

        elif metric == ErrorMetric.RMSE:
            return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        elif metric == ErrorMetric.HUBER:
            delta = 1.0
            abs_err = np.abs(y_true - y_pred)
            quadratic = np.minimum(abs_err, delta)
            linear = abs_err - quadratic
            return float(np.mean(0.5 * quadratic ** 2 + delta * linear))

        elif metric == ErrorMetric.ERROR_RATE:
            denom = np.maximum(np.abs(y_true), 1e-10)
            return float(np.mean(np.abs((y_true - y_pred) / denom)))

        else:
            return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    except Exception:
        return float('inf')


# =============================================================================
# 探索設定
# =============================================================================

@dataclass
class SearchConfig:
    """探索パラメータの設定クラス"""

    # 温度スケジュール
    T_max: float = 1.0          # 高温で構造探索を十分に行う
    T_min: float = 0.0001
    n_iterations: int = 500000   # 十分な反復回数

    # マルチスタート設定
    n_restarts: int = 5          # ランダムリスタート回数
    restart_fraction: float = 0.2  # 全反復中でリスタートに使う割合

    # 式の制約
    max_complexity: int = 30       # 複雑さの上限（GUIで直接設定）
    min_terms: int = 1
    k_range: Tuple[int, int] = (-3, 3)

    @property
    def max_terms(self) -> int:
        """複雑さの上限から項数の上限を導出（1項あたり平均複雑さ≒3）"""
        return max(1, self.max_complexity // 3)

    # 内部定数の制約
    const_min: float = -10.0
    const_max: float = 10.0
    const_init_range: Tuple[float, float] = (0.1, 3.0)

    # 係数の制約
    coef_min: float = -1e6
    coef_max: float = 1e6

    # 許可する演算子
    allowed_operators: Set[OperatorType] = field(
        default_factory=lambda: (FUNC_GROUP_BASIC | FUNC_GROUP_TRIG |
                                  FUNC_GROUP_EXP).copy()
    )

    # 物理定数モード
    physics_mode: bool = False

    # 精度指標
    error_metric: ErrorMetric = ErrorMetric.ONE_MINUS_R2

    # 目標値
    target_value: Optional[float] = None

    # 時間制限（秒）
    time_limit: Optional[float] = None

    # 最適化設定
    optimization_method: str = 'hybrid'
    nonlinear_method: str = 'L-BFGS-B'
    max_nonlinear_iter: int = 50
    refine_threshold: float = 0.5

    # 簡約化
    enable_simplification: bool = True

    # 乱数シード
    random_state: Optional[int] = None

    def get_transformation_names(self) -> List[str]:
        """許可された変換関数名のリストを取得"""
        return [op.value for op in self.allowed_operators]


# =============================================================================
# 係数最適化器
# =============================================================================

class CoefficientOptimizer:
    """ハイブリッド係数最適化器"""

    def __init__(self, config: SearchConfig):
        self.config = config

    def fit(self, expression: EnhancedExpression,
            X: np.ndarray, y: np.ndarray,
            metric: ErrorMetric = ErrorMetric.RMSE) -> Optional[EnhancedExpression]:
        """式のパラメータをフィットする"""
        try:
            if self.config.optimization_method == 'linear':
                return self._fit_linear(expression, X, y, metric)
            elif self.config.optimization_method == 'nonlinear':
                return self._fit_nonlinear(expression, X, y, metric)
            else:
                return self._fit_hybrid(expression, X, y, metric)
        except Exception:
            return None

    def _fit_linear(self, expression: EnhancedExpression,
                    X: np.ndarray, y: np.ndarray,
                    metric: ErrorMetric) -> Optional[EnhancedExpression]:
        """線形最小二乗法による高速フィッティング"""
        G = np.zeros((len(X), len(expression.terms)))
        for i, term in enumerate(expression.terms):
            G[:, i] = term.evaluate(X)

        if np.any(~np.isfinite(G)):
            return None

        # バイアス列を追加
        G = np.column_stack([np.ones(len(X)), G])

        try:
            coeffs, _, _, _ = np.linalg.lstsq(G, y, rcond=None)
        except Exception:
            return None

        # 係数の範囲制限
        coeffs = np.clip(coeffs, self.config.coef_min, self.config.coef_max)
        expression.coefficients = coeffs

        y_pred = expression.predict(X)
        if np.any(~np.isfinite(y_pred)):
            return None

        expression.train_error = compute_error(y, y_pred, metric)
        return expression

    def _fit_nonlinear(self, expression: EnhancedExpression,
                       X: np.ndarray, y: np.ndarray,
                       metric: ErrorMetric,
                       initial_params: Optional[np.ndarray] = None) -> Optional[EnhancedExpression]:
        """L-BFGS-Bによる非線形最適化"""
        n_terms = len(expression.terms)
        n_params = (n_terms + 1) + n_terms

        if initial_params is None:
            initial_params = np.zeros(n_params)
            initial_params[0] = np.mean(y)
            for i in range(n_terms):
                initial_params[n_terms + 1 + i] = expression.terms[i].internal_const

        # 境界条件
        bounds = []
        for _ in range(n_terms + 1):
            bounds.append((self.config.coef_min, self.config.coef_max))
        for _ in range(n_terms):
            bounds.append((self.config.const_min, self.config.const_max))

        def loss(params):
            try:
                expression.set_all_parameters(params)
                y_pred = expression.predict(X)
                if np.any(~np.isfinite(y_pred)):
                    return 1e10
                return float(np.mean((y - y_pred) ** 2))
            except Exception:
                return 1e10

        result = minimize(
            loss,
            initial_params,
            method=self.config.nonlinear_method,
            bounds=bounds,
            options={'maxiter': self.config.max_nonlinear_iter}
        )

        expression.set_all_parameters(result.x)
        y_pred = expression.predict(X)
        if np.any(~np.isfinite(y_pred)):
            return None

        expression.train_error = compute_error(y, y_pred, metric)
        return expression

    def _fit_hybrid(self, expression: EnhancedExpression,
                    X: np.ndarray, y: np.ndarray,
                    metric: ErrorMetric) -> Optional[EnhancedExpression]:
        """ハイブリッド: 線形初期化 + 非線形精緻化"""
        expr = self._fit_linear(expression, X, y, metric)
        if expr is None:
            return None

        if expr.train_error > self.config.refine_threshold:
            initial_params = expr.get_all_parameters()
            expr = self._fit_nonlinear(expr, X, y, metric, initial_params)

        return expr
