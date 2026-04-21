"""
Pareto Front 管理モジュール
===========================
式の複雑さと精度のトレードオフを管理する。
"""

import numpy as np
import csv
import json
from dataclasses import dataclass
from typing import List, Dict, Optional

from .expression import EnhancedExpression


@dataclass
class ParetoSolution:
    """Pareto front上の1つの解"""
    complexity: int
    error: float
    expression: EnhancedExpression
    formula_string: str


class ParetoFront:
    """
    Pareto front を管理するクラス。
    複雑さ vs 精度のトレードオフを考慮し、
    各複雑さレベルで最良の式を保持する。
    """

    def __init__(self):
        self._solutions: Dict[int, EnhancedExpression] = {}
        self._formula_cache: Dict[int, str] = {}  # complexity → formula_string
        self._var_names: Optional[List[str]] = None

    def set_var_names(self, var_names: List[str]):
        """変数名を設定"""
        self._var_names = var_names

    def update(self, expression: EnhancedExpression) -> bool:
        """
        Pareto front に新しい式を追加（改善した場合のみ）。
        追加された場合 True を返す。
        文字列表現はこのタイミングで1回だけ生成しキャッシュする。
        """
        if expression.train_error == float('inf'):
            return False
        if np.isnan(expression.train_error):
            return False

        complexity = expression.complexity

        if complexity not in self._solutions:
            self._solutions[complexity] = expression.copy()
            self._formula_cache[complexity] = expression.to_string(self._var_names)
            return True
        elif expression.train_error < self._solutions[complexity].train_error:
            self._solutions[complexity] = expression.copy()
            self._formula_cache[complexity] = expression.to_string(self._var_names)
            return True
        return False

    def get_pareto_optimal(self) -> List[ParetoSolution]:
        """
        Pareto最適な解のみを取得。
        より単純な式でより低いエラーを持つ解がない解のみを返す。
        """
        solutions = []
        best_error = float('inf')

        for complexity in sorted(self._solutions.keys()):
            expr = self._solutions[complexity]
            if expr.train_error < best_error:
                sol = ParetoSolution(
                    complexity=complexity,
                    error=expr.train_error,
                    expression=expr,
                    formula_string=self._formula_cache.get(
                        complexity, expr.to_string(self._var_names)),
                )
                solutions.append(sol)
                best_error = expr.train_error

        return solutions

    def get_all_solutions(self) -> List[ParetoSolution]:
        """全ての解を複雑さ順で取得（キャッシュ済み文字列を使用）"""
        solutions = []
        for complexity in sorted(self._solutions.keys()):
            expr = self._solutions[complexity]
            sol = ParetoSolution(
                complexity=complexity,
                error=expr.train_error,
                expression=expr,
                formula_string=self._formula_cache.get(
                    complexity, expr.to_string(self._var_names)),
            )
            solutions.append(sol)
        return solutions

    def get_best_solution(self) -> Optional[ParetoSolution]:
        """最良の解（最小エラー）を取得"""
        solutions = self.get_pareto_optimal()
        if not solutions:
            return None
        return min(solutions, key=lambda s: s.error)

    def clear(self):
        """全てのソリューションをクリア"""
        self._solutions.clear()
        self._formula_cache.clear()

    @property
    def size(self) -> int:
        """Pareto front のサイズ"""
        return len(self._solutions)

    def export_csv(self, filepath: str, pareto_only: bool = True):
        """CSV形式でエクスポート"""
        solutions = self.get_pareto_optimal() if pareto_only else self.get_all_solutions()

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Complexity', 'Error', 'Formula'])
            for sol in solutions:
                writer.writerow([sol.complexity, f'{sol.error:.8f}',
                                sol.formula_string])

    def export_json(self, filepath: str, pareto_only: bool = True):
        """JSON形式でエクスポート"""
        solutions = self.get_pareto_optimal() if pareto_only else self.get_all_solutions()

        data = {
            'pareto_front': [
                {
                    'complexity': sol.complexity,
                    'error': sol.error,
                    'formula': sol.formula_string,
                }
                for sol in solutions
            ]
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
