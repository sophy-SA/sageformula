"""
式の簡約化モジュール
====================
数学的ルールに基づいて式を簡約化する。
- x * 1 → x
- x * 0 → 0
- x + 0 → x
- x^0 → 1
- id(c*x) → c を係数に吸収
- 同類項の結合（id の場合は指数構造のみで判定）
- ゼロ係数の項の除去
- 複雑さ順に整列
"""

import numpy as np
from typing import List, Dict, Tuple, Optional

from .expression import EnhancedTerm, EnhancedExpression


class ExpressionSimplifier:
    """式の簡約化クラス"""

    @staticmethod
    def simplify_term(term: EnhancedTerm, coef: float,
                      threshold: float = 1e-10) -> Tuple[Optional[EnhancedTerm], float]:
        """
        1つの項を簡約化する。除去すべき場合は (None, 0) を返す。

        id 変換の場合、内部定数を係数に吸収して internal_const を 1.0 にする。
        例: 0.9 * id(2.2 * x) → 1.98 * id(x)

        Returns:
            (簡約化された項, 更新された係数)
        """
        # 内部定数がほぼゼロの場合は除去
        if abs(term.internal_const) < threshold:
            return None, 0.0

        # 全指数がゼロ（定数項：バイアスに吸収可能）
        if all(k == 0 for k in term.exponents):
            return None, 0.0

        # --- id 変換の場合: 内部定数を係数に吸収 ---
        if term.transformation == 'id':
            # coef * id(c * x^k1 * y^k2) = coef * c * x^k1 * y^k2
            # → (coef * c) * id(1.0 * x^k1 * y^k2)
            #
            # ただし指数が偶数でない負の場合は符号が変わる可能性があるため
            # 積の形の internal_const だけ吸収する
            absorbed_coef = coef * term.internal_const
            term.internal_const = 1.0
            return term, absorbed_coef

        # identity 以外の変換では internal_const = 1 のときだけ正規化
        if abs(term.internal_const - 1.0) < threshold:
            term.internal_const = 1.0

        return term, coef

    @staticmethod
    def simplify_expression(expr: EnhancedExpression,
                            threshold: float = 1e-10) -> EnhancedExpression:
        """式全体を簡約化する"""
        if expr.coefficients is None:
            return expr

        simplified_terms = []
        simplified_coeffs = []

        for i, term in enumerate(expr.terms):
            coef = expr.coefficients[i + 1]

            # ゼロ係数の項をスキップ
            if abs(coef) < threshold:
                continue

            # 項を簡約化（id の内部定数吸収を含む）
            s_term, s_coef = ExpressionSimplifier.simplify_term(
                term, coef, threshold
            )
            if s_term is not None and abs(s_coef) >= threshold:
                simplified_terms.append(s_term)
                simplified_coeffs.append(s_coef)

        # 同類項を結合
        combined_terms, combined_coeffs = ExpressionSimplifier._combine_like_terms(
            simplified_terms, simplified_coeffs, threshold
        )

        # 整列: 複雑さの低い順 → 指数の合計順
        if combined_terms:
            sorted_pairs = sorted(
                zip(combined_terms, combined_coeffs),
                key=lambda pair: (
                    pair[0].complexity,
                    sum(abs(k) for k in pair[0].exponents),
                    pair[0].transformation,
                    tuple(pair[0].exponents),
                )
            )
            combined_terms = [p[0] for p in sorted_pairs]
            combined_coeffs = [p[1] for p in sorted_pairs]

        result = EnhancedExpression(
            terms=combined_terms,
            coefficients=np.array([expr.coefficients[0]] + combined_coeffs),
            train_error=expr.train_error,
            test_error=expr.test_error,
        )

        return result

    @staticmethod
    def _combine_like_terms(terms: List[EnhancedTerm],
                            coeffs: List[float],
                            threshold: float) -> Tuple[List[EnhancedTerm], List[float]]:
        """
        同一構造の項を結合する。

        id 変換で internal_const が吸収済み（= 1.0）の場合、
        指数構造だけで同類項を判定する。
        これにより id(2*x) と id(3*x) が同類項として結合される。

        非 id 変換の場合は internal_const も含めてキーとする。
        （sin(2x) と sin(3x) は異なる関数なので結合しない）
        """
        if not terms:
            return [], []

        groups: Dict[Tuple, float] = {}
        term_map: Dict[Tuple, EnhancedTerm] = {}

        for term, coef in zip(terms, coeffs):
            if term.transformation == 'id':
                # id 変換: 指数構造のみで同類項判定
                key = ('id', tuple(term.exponents))
            else:
                # 非 id 変換: 変換 + 指数 + 内部定数で判定
                key = (term.transformation, tuple(term.exponents),
                       round(term.internal_const, 6))

            if key in groups:
                groups[key] += coef
            else:
                groups[key] = coef
                term_map[key] = term

        result_terms = []
        result_coeffs = []

        for key, coef in groups.items():
            if abs(coef) >= threshold:
                result_terms.append(term_map[key])
                result_coeffs.append(coef)

        return result_terms, result_coeffs
