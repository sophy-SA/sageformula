"""
IT (Interaction-Transformation) 式の表現クラス群
================================================
EnhancedTerm: IT式の1項を表現
EnhancedExpression: IT式全体を表現
OperatorType: 変換関数の列挙型
"""

import numpy as np
from scipy.special import erf as scipy_erf
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Callable, Set
from enum import Enum
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

# =============================================================================
# 演算子タイプ
# =============================================================================

class OperatorType(Enum):
    """変換関数の種類"""
    IDENTITY = "id"
    SIN = "sin"
    COS = "cos"
    TAN = "tan"
    ACOS = "acos"
    ATAN = "atan"
    EXP = "exp"
    LOG = "log"
    LOG2 = "log2"
    LOG10 = "log10"
    SQRT = "sqrt"
    SINH = "sinh"
    COSH = "cosh"
    TANH = "tanh"
    ASINH = "asinh"
    ACOSH = "acosh"
    ATANH = "atanh"
    GAUSSIAN = "gaussian"
    ERF = "erf"


# =============================================================================
# 関数グループ定義
# =============================================================================

FUNC_GROUP_BASIC = {
    OperatorType.IDENTITY,
}

FUNC_GROUP_TRIG = {
    OperatorType.SIN,
    OperatorType.COS,
    OperatorType.ACOS,
    OperatorType.ATAN,
    OperatorType.TAN,
}

FUNC_GROUP_EXP = {
    OperatorType.EXP,
    OperatorType.LOG,
    OperatorType.LOG2,
    OperatorType.LOG10,
    OperatorType.SQRT,
}

FUNC_GROUP_HYPERBOLIC = {
    OperatorType.SINH,
    OperatorType.COSH,
    OperatorType.TANH,
    OperatorType.ASINH,
    OperatorType.ACOSH,
    OperatorType.ATANH,
}

FUNC_GROUP_NORMAL = {
    OperatorType.GAUSSIAN,
    OperatorType.ERF,
}

# =============================================================================
# 物理定数
# =============================================================================

PHYSICAL_CONSTANTS: Dict[str, Tuple[float, str]] = {
    'pi':   (np.pi,              'π'),
    'sqrt2':(np.sqrt(2),         '√2'),
    'e':    (np.e,               'e'),
    'c':    (299792458.0,        'c (光速)'),
    'mu0':  (1.25663706212e-6,   'μ₀ (真空透磁率)'),
    'eps0': (8.8541878128e-12,   'ε₀ (真空誘電率)'),
    'g':    (9.80665,            'g (重力加速度)'),
    'kB':   (1.380649e-23,       'k (ボルツマン定数)'),
    'F':    (96485.33212,        'F (ファラデー定数)'),
    'R':    (8.314462618,        'R (気体定数)'),
    'Na':   (6.02214076e23,      'Nₐ (アボガドロ数)'),
}

# =============================================================================
# 変換関数の実装マップ
# =============================================================================

TRANSFORM_FUNCTIONS: Dict[str, Callable] = {
    'id':       lambda x: x,
    'sin':      np.sin,
    'cos':      np.cos,
    'tan':      np.tan,
    'acos':     lambda x: np.arccos(np.clip(x, -1.0, 1.0)),
    'atan':     np.arctan,
    'exp':      lambda x: np.exp(np.clip(x, -500, 500)),
    'log':      lambda x: np.log(np.maximum(np.abs(x), 1e-10)),
    'log2':     lambda x: np.log2(np.maximum(np.abs(x), 1e-10)),
    'log10':    lambda x: np.log10(np.maximum(np.abs(x), 1e-10)),
    'sqrt':     lambda x: np.sqrt(np.maximum(np.abs(x), 0)),
    'sinh':     lambda x: np.sinh(np.clip(x, -500, 500)),
    'cosh':     lambda x: np.cosh(np.clip(x, -500, 500)),
    'tanh':     np.tanh,
    'asinh':    np.arcsinh,
    'acosh':    lambda x: np.arccosh(np.maximum(x, 1.0)),
    'atanh':    lambda x: np.arctanh(np.clip(x, -0.9999, 0.9999)),
    'gaussian': lambda x: np.exp(-np.clip(x ** 2, 0, 500)),
    'erf':      lambda x: scipy_erf(np.clip(x, -10, 10)),
}

# 変換関数の複雑さコスト
TRANSFORM_COMPLEXITY: Dict[str, int] = {
    'id': 1, 'sin': 4, 'cos': 4, 'tan': 4,
    'acos': 4, 'atan': 4,
    'exp': 4, 'log': 4, 'log2': 4, 'log10': 4, 'sqrt': 4,
    'sinh': 4, 'cosh': 4, 'tanh': 4,
    'asinh': 4, 'acosh': 4, 'atanh': 4,
    'gaussian': 5, 'erf': 5,
}


# =============================================================================
# EnhancedTerm: IT式の1項
# =============================================================================

@dataclass
class EnhancedTerm:
    """
    IT式の1項を表現する。

    形式: transform(internal_const * x1^k1 * x2^k2 * ...)

    Attributes:
        transformation: 変換関数名
        exponents: 各変数の整数指数リスト
        internal_const: 内部定数（係数ではなく変換関数の引数に掛ける定数）
    """
    transformation: str
    exponents: List[int]
    internal_const: float = 1.0

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """入力データ X に対して項を評価する"""
        interaction = np.ones(len(X))
        for j, k in enumerate(self.exponents):
            if k != 0:
                col = X[:, j].astype(float)
                if k == 1:
                    interaction = interaction * col
                elif k == -1:
                    interaction = interaction / np.where(
                        np.abs(col) < 1e-10, 1e-10, col)
                else:
                    with np.errstate(all='ignore'):
                        if k > 0:
                            # 正の整数べき乗: 直接計算（符号を正確に保持）
                            # col ** k は奇数乗で負の符号を維持する
                            interaction = interaction * (col ** k)
                        else:
                            # 負の整数べき乗: ゼロ除算を保護しつつ符号を保持
                            safe_col = np.where(
                                np.abs(col) < 1e-10,
                                np.where(col >= 0, 1e-10, -1e-10),
                                col)
                            interaction = interaction * (safe_col ** k)

        scaled = self.internal_const * interaction
        func = TRANSFORM_FUNCTIONS.get(self.transformation, lambda x: x)

        with np.errstate(all='ignore'):
            result = func(scaled)

        # NaN/Inf を処理
        result = np.where(np.isfinite(result), result, 0.0)
        return result

    def to_string(self, var_names: Optional[List[str]] = None, precision: int = 4) -> str:
        """人間が読める文字列に変換"""
        n_vars = len(self.exponents)
        if var_names is None or len(var_names) < n_vars:
            # var_names が不足している場合はデフォルト名で補完
            base = var_names if var_names else []
            var_names = list(base) + [f'x{i}' for i in range(len(base), n_vars)]

        # 多項式部分の文字列を構築
        poly_parts = []
        for j, k in enumerate(self.exponents):
            if j >= len(var_names):
                vname = f'x{j}'
            else:
                vname = var_names[j]
            if k == 1:
                poly_parts.append(vname)
            elif k == -1:
                poly_parts.append(f'1/{vname}')
            elif k != 0:
                poly_parts.append(f'{vname}^{k}')

        poly_str = '*'.join(poly_parts) if poly_parts else '1'

        # 内部定数を追加
        if abs(self.internal_const - 1.0) > 1e-6:
            if poly_str == '1':
                inner = f'{self.internal_const:.{precision}f}'
            else:
                inner = f'{self.internal_const:.{precision}f}*{poly_str}'
        else:
            inner = poly_str

        if self.transformation == 'id':
            return inner if inner != '1' else '1'
        else:
            return f'{self.transformation}({inner})'

    @property
    def complexity(self) -> int:
        """項の複雑さを計算"""
        total = TRANSFORM_COMPLEXITY.get(self.transformation, 4)
        total += sum(1 for k in self.exponents if k != 0)
        if abs(self.internal_const - 1.0) > 1e-6:
            total += 1
        return total

    def copy(self) -> 'EnhancedTerm':
        """ディープコピーを作成"""
        return EnhancedTerm(
            transformation=self.transformation,
            exponents=self.exponents.copy(),
            internal_const=self.internal_const,
        )


# =============================================================================
# EnhancedExpression: IT式全体
# =============================================================================

@dataclass
class EnhancedExpression:
    """
    IT式全体を表現する。

    形式: bias + Σ_i (coef_i * term_i(x))

    Attributes:
        terms: 項のリスト
        coefficients: 線形係数配列 [bias, coef_1, coef_2, ...]
        train_error: 学習誤差
        test_error: テスト誤差
    """
    terms: List[EnhancedTerm]
    coefficients: Optional[np.ndarray] = None
    train_error: float = float('inf')
    test_error: float = float('inf')

    def predict(self, X: np.ndarray) -> np.ndarray:
        """予測値を計算"""
        if self.coefficients is None:
            raise ValueError("式がフィットされていません")

        result = np.full(len(X), self.coefficients[0])
        for i, term in enumerate(self.terms):
            result = result + self.coefficients[i + 1] * term.evaluate(X)
        return result

    def get_all_parameters(self) -> np.ndarray:
        """全パラメータをフラット配列で取得: [coeffs..., internal_consts...]"""
        params = list(self.coefficients)
        for term in self.terms:
            params.append(term.internal_const)
        return np.array(params)

    def set_all_parameters(self, params: np.ndarray):
        """フラット配列から全パラメータを設定"""
        n_coeffs = len(self.terms) + 1
        self.coefficients = params[:n_coeffs].copy()
        for i, term in enumerate(self.terms):
            term.internal_const = params[n_coeffs + i]

    def to_string(self, var_names: Optional[List[str]] = None, precision: int = 4) -> str:
        """人間が読める文字列に変換"""
        if self.coefficients is None:
            return "未フィット"

        # var_names の安全性チェック（項があれば exponents の長さに合わせる）
        if self.terms:
            n_vars = len(self.terms[0].exponents)
            if var_names is None or len(var_names) < n_vars:
                base = var_names if var_names else []
                var_names = list(base) + [f'x{i}' for i in range(len(base), n_vars)]

        # 表示閾値: precision桁で表示したときに非ゼロになる最小値
        display_threshold = 0.5 * (10 ** (-precision))

        parts = []

        # バイアス項
        if abs(self.coefficients[0]) > display_threshold:
            parts.append(f'{self.coefficients[0]:.{precision}f}')

        for i, term in enumerate(self.terms):
            coef = self.coefficients[i + 1]
            if abs(coef) > display_threshold:
                term_str = term.to_string(var_names, precision)
                if abs(coef - 1.0) < 1e-6:
                    coef_str = ''
                elif abs(coef + 1.0) < 1e-6:
                    # 符号は '- ' プレフィックスで表現するため、ここは空にする
                    coef_str = ''
                else:
                    coef_str = f'{abs(coef):.{precision}f}*'

                if coef > 0 and parts:
                    parts.append(f'+ {coef_str}{term_str}')
                elif coef < 0:
                    parts.append(f'- {coef_str}{term_str}')
                else:
                    parts.append(f'{coef_str}{term_str}')

        return ' '.join(parts) if parts else '0'

    @property
    def complexity(self) -> int:
        """式全体の複雑さ"""
        return sum(t.complexity for t in self.terms)

    @property
    def n_terms(self) -> int:
        """項の数"""
        return len(self.terms)

    @property
    def n_active_terms(self) -> int:
        """係数が非ゼロの項数"""
        if self.coefficients is None:
            return 0
        return sum(1 for i in range(len(self.terms))
                   if abs(self.coefficients[i + 1]) > 1e-10)

    def copy(self) -> 'EnhancedExpression':
        """ディープコピー"""
        return EnhancedExpression(
            terms=[t.copy() for t in self.terms],
            coefficients=self.coefficients.copy() if self.coefficients is not None else None,
            train_error=self.train_error,
            test_error=self.test_error,
        )
