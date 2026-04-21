"""
記号回帰メインエンジン
====================
多項式フィッティング + マルチスタートSimulated Annealing + IT表現による
記号回帰の探索エンジン。

改良点:
- 多項式フィッティングフェーズ: 候補モノミアルを系統的に列挙し、
  前進選択法＋最小二乗法で最適な多項式を各複雑さレベルで発見。
  多項式の場合は一発で正解に到達可能。
- 残差相関ガイド付き摂動: SA中の項追加時に残差との相関を用いて
  最も有用なモノミアルを選択。
- パレートシーディング: SAリスタート時に既知の良い解をシードとして活用。
- マルチスタート: 定期的にランダムリスタートしてローカルミニマム脱出
- 適応的摂動: 温度に応じて構造変更と微調整の比率を変更
- 改良型Metropolis基準: エラー差分を直接使用（歪み排除）
- 多様な摂動操作: reset_term, cross_term 追加
- エリート保存: パレートフロントの最良解を常時保持
"""

import numpy as np
import random
import time
import threading
from itertools import combinations
from typing import List, Optional, Callable, Dict, Any, Tuple

from .expression import (
    EnhancedTerm, EnhancedExpression,
    PHYSICAL_CONSTANTS, TRANSFORM_FUNCTIONS,
)
from .optimizer import SearchConfig, CoefficientOptimizer, ErrorMetric, compute_error
from .simplifier import ExpressionSimplifier
from .pareto import ParetoFront


class SymbolicRegressionEngine:
    """
    GUI連携対応の記号回帰探索エンジン。

    機能:
    - 多項式フィッティングフェーズ（OLS）による高精度初期解
    - マルチスタート Simulated Annealing による非線形探索
    - 残差相関ガイド付き摂動
    - パレートフロントからのシーディング
    - 適応的摂動（温度に応じて探索戦略を変更）
    - 一時停止/再開/停止をサポート
    - コールバックによる進捗報告
    - 学習曲線データの蓄積
    """

    def __init__(self, config: SearchConfig = None):
        self.config = config or SearchConfig()

        # 乱数シード設定
        if self.config.random_state is not None:
            random.seed(self.config.random_state)
            np.random.seed(self.config.random_state)

        # コンポーネント初期化
        self.optimizer = CoefficientOptimizer(self.config)
        self.simplifier = ExpressionSimplifier()
        self.pareto_front = ParetoFront()

        # 状態管理
        self.best_expression: Optional[EnhancedExpression] = None
        self.var_names: List[str] = []
        self._fitted = False

        # スレッド制御
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # 初期状態はpause解除

        # 学習曲線データ
        self.learning_curve: List[Dict[str, Any]] = []

        # 状態
        self.current_iteration = 0
        self.current_temperature = 0.0
        self.best_error = float('inf')
        self.start_time = 0.0
        self.is_running = False

        # データ参照（多項式フィッティング・ガイド付き摂動用）
        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._monomial_cache: Optional[Tuple[np.ndarray, list]] = None

    def reset(self):
        """エンジンをリセット"""
        self.pareto_front.clear()
        self.best_expression = None
        self._fitted = False
        self.learning_curve = []
        self.current_iteration = 0
        self.current_temperature = 0.0
        self.best_error = float('inf')
        self.is_running = False
        self._stop_event.clear()
        self._pause_event.set()
        self._X = None
        self._y = None
        self._monomial_cache = None

    def stop(self):
        """探索を停止"""
        self._stop_event.set()
        self._pause_event.set()  # pause中の場合もunblock

    def pause(self):
        """探索を一時停止"""
        self._pause_event.clear()

    def resume(self):
        """探索を再開"""
        self._pause_event.set()

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    def run(self, X: np.ndarray, y: np.ndarray,
            var_names: Optional[List[str]] = None,
            progress_callback: Optional[Callable] = None):
        """
        マルチスタートSA探索を実行する。

        Args:
            X: 入力特徴量 (n_samples, n_features)
            y: ターゲット値 (n_samples,)
            var_names: 変数名リスト
            progress_callback: 進捗コールバック関数
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape

        self.var_names = var_names or [f'x{i}' for i in range(n_features)]
        self.pareto_front.set_var_names(self.var_names)

        metric = self.config.error_metric

        # 使用可能な変換関数
        transformations = self.config.get_transformation_names()
        if not transformations:
            transformations = ['id']

        # --- y のスケール情報を計算（Metropolis基準の正規化に使用） ---
        self._y_scale = max(float(np.std(y)), 1e-10)

        # データ参照を保存（ガイド付き摂動で使用）
        self._X = X
        self._y = y
        self._monomial_cache = None

        self.start_time = time.time()
        self.is_running = True
        self._stop_event.clear()

        # === Phase 1: 多項式フィッティング ===
        # 候補モノミアルを系統的に列挙し、前進選択法＋OLSで
        # 最適な多項式を各複雑さレベルで発見する。
        # 多項式ターゲットならこのフェーズだけで正解に到達する。
        self._polynomial_fitting_phase(X, y, n_features, metric)

        # 多項式フェーズの結果を報告
        if progress_callback and self.pareto_front.size > 0:
            elapsed = time.time() - self.start_time
            pareto_solutions = self.pareto_front.get_pareto_optimal()
            all_solutions = self.pareto_front.get_all_solutions()
            progress_callback(
                0, self.config.T_max, self.best_error,
                pareto_solutions, elapsed,
                all_solutions,
            )

        # 目標値に既に到達していれば SA をスキップ
        if self.config.target_value is not None and self.best_error <= self.config.target_value:
            self._fitted = True
            self.is_running = False
            if progress_callback:
                elapsed = time.time() - self.start_time
                progress_callback(
                    0, 0.0, self.best_error,
                    self.pareto_front.get_pareto_optimal(), elapsed,
                    self.pareto_front.get_all_solutions(),
                )
            return

        # === Phase 2: マルチスタート SA ===
        n_restarts = max(1, self.config.n_restarts)
        total_iters = self.config.n_iterations
        # 各リスタートの反復回数を計算
        iters_per_restart = total_iters // n_restarts
        global_iter = 0
        last_callback_time = time.time()

        for restart_idx in range(n_restarts):
            if self._stop_event.is_set():
                break

            # 時間制限チェック
            if self.config.time_limit:
                elapsed = time.time() - self.start_time
                if elapsed >= self.config.time_limit:
                    break

            # 目標値チェック
            if self.config.target_value is not None:
                if self.best_error <= self.config.target_value:
                    break

            # --- 初期解を生成 ---
            current = self._generate_diverse_initial(
                X, y, n_features, transformations, metric,
                restart_idx, n_restarts
            )
            if current is None:
                continue

            self.pareto_front.update(current)
            if current.train_error < self.best_error:
                self.best_error = current.train_error
                self.best_expression = current.copy()

            # --- SA ループ ---
            T = self.config.T_max
            # リスタートごとの減衰率
            r = (self.config.T_min / self.config.T_max) ** (
                1.0 / max(iters_per_restart - 1, 1)
            )
            # 停滞カウンター（改善されない反復をカウント）
            stagnation_count = 0
            best_local_error = current.train_error

            for local_iter in range(iters_per_restart):
                # GIL 解放（20回ごと）
                if local_iter % 20 == 0:
                    time.sleep(0)

                # 一時停止チェック
                if not self._pause_event.is_set():
                    self._pause_event.wait()

                # 停止チェック
                if self._stop_event.is_set():
                    break

                # 時間制限チェック（1000回ごと）
                if local_iter % 1000 == 0 and self.config.time_limit:
                    elapsed = time.time() - self.start_time
                    if elapsed >= self.config.time_limit:
                        break

                # 目標値チェック
                if self.config.target_value is not None:
                    if self.best_error <= self.config.target_value:
                        break

                global_iter += 1
                self.current_iteration = global_iter
                self.current_temperature = T

                # --- 適応的摂動 ---
                candidate = self._adaptive_perturb(
                    current, T, n_features, transformations, stagnation_count
                )
                candidate = self._fit_and_simplify(candidate, X, y, metric)

                if candidate is None:
                    T = T * r
                    stagnation_count += 1
                    if T < self.config.T_min:
                        break
                    continue

                # --- 改良型 Metropolis 受理判定 ---
                accept = self._metropolis_accept(
                    current.train_error, candidate.train_error, T
                )

                if accept:
                    current = candidate
                    self.pareto_front.update(current)
                    stagnation_count = 0

                    if current.train_error < best_local_error:
                        best_local_error = current.train_error

                    if current.train_error < self.best_error:
                        self.best_error = current.train_error
                        self.best_expression = current.copy()
                else:
                    stagnation_count += 1

                # --- 長期停滞時のローカルリスタート ---
                if stagnation_count > 2000:
                    new_expr = self._generate_valid_initial(
                        X, y, n_features, transformations, metric
                    )
                    if new_expr is not None:
                        # 50%の確率で新しい式に切り替え
                        if new_expr.train_error < current.train_error or random.random() < 0.5:
                            current = new_expr
                            self.pareto_front.update(current)
                            if current.train_error < self.best_error:
                                self.best_error = current.train_error
                                self.best_expression = current.copy()
                    stagnation_count = 0

                # 温度を下げる
                T = T * r

                # 学習曲線データを記録（従来500回ごと -> 50回ごと）
                if global_iter % 50 == 0:
                    self.learning_curve.append({
                        'iteration': global_iter,
                        'temperature': T,
                        'best_error': self.best_error,
                        'current_error': current.train_error,
                        'pareto_size': self.pareto_front.size,
                    })

                # コールバック呼び出し（1秒ごと）
                now = time.time()
                if progress_callback and (now - last_callback_time) >= 1.0:
                    last_callback_time = now
                    elapsed = now - self.start_time
                    pareto_solutions = self.pareto_front.get_pareto_optimal()
                    all_solutions = self.pareto_front.get_all_solutions()
                    progress_callback(
                        global_iter, T, self.best_error,
                        pareto_solutions, elapsed,
                        all_solutions,
                    )

                if T < self.config.T_min:
                    break

        self._fitted = True
        self.is_running = False

        # 最終コールバック
        if progress_callback:
            elapsed = time.time() - self.start_time
            pareto_solutions = self.pareto_front.get_pareto_optimal()
            all_solutions = self.pareto_front.get_all_solutions()
            progress_callback(
                global_iter, self.current_temperature, self.best_error,
                pareto_solutions, elapsed,
                all_solutions,
            )

    def predict(self, X: np.ndarray,
                expression: Optional[EnhancedExpression] = None) -> np.ndarray:
        """予測値を計算"""
        expr = expression or self.best_expression
        if expr is None:
            raise ValueError("式がフィットされていません")
        return expr.predict(np.asarray(X, dtype=float))

    # ========== 内部メソッド ==========

    def _metropolis_accept(self, current_error: float,
                           candidate_error: float, T: float) -> bool:
        """
        改良型 Metropolis 受理判定。
        エラー差分を y のスケールで正規化して使用。
        """
        if candidate_error <= current_error:
            return True

        # エラー差分を正規化（yのスケールに対する相対的な差分）
        delta = (candidate_error - current_error) / max(self._y_scale, 1e-10)

        if T > 1e-15:
            prob = np.exp(-delta / max(T, 1e-15))
            return random.random() < prob
        return False

    def _generate_diverse_initial(self, X, y, n_features, transformations,
                                   metric, restart_idx, n_restarts):
        """
        リスタートごとに多様な初期解を生成。
        - パレートフロントの解をシードとして活用（40%の確率）
        - 初期リスタートでは単純な式、後半では複雑な式を試す。
        """
        # --- パレートシーディング: 既知の良い解から開始 ---
        if restart_idx > 0 and self.pareto_front.size > 0 and random.random() < 0.4:
            solutions = self.pareto_front.get_pareto_optimal()
            if solutions:
                sol = random.choice(solutions)
                seed = sol.expression.copy()
                # 少しだけ摂動を加えて多様性を確保
                if seed.terms:
                    tidx = random.randint(0, len(seed.terms) - 1)
                    vidx = random.randint(0, n_features - 1)
                    delta = random.choice([-1, 0, 1])
                    new_k = seed.terms[tidx].exponents[vidx] + delta
                    seed.terms[tidx].exponents[vidx] = max(
                        self.config.k_range[0],
                        min(new_k, self.config.k_range[1])
                    )
                seed = self._fit_and_simplify(seed, X, y, metric)
                if seed is not None:
                    return seed

        # --- 通常のランダム初期化 ---
        # リスタート段階に応じて項数の範囲を変える
        progress = restart_idx / max(n_restarts - 1, 1)
        min_t = 1
        max_t = max(1, int(1 + progress * (self.config.max_terms - 1)))
        max_t = min(max_t, self.config.max_terms)

        for attempt in range(300):
            n_terms = random.randint(min_t, max_t)
            expr = self._random_expression_with_terms(
                n_features, transformations, n_terms, attempt
            )
            expr = self._fit_and_simplify(expr, X, y, metric)
            if expr is not None:
                return expr
        return None

    def _generate_valid_initial(self, X, y, n_features, transformations,
                                 metric, max_attempts=300):
        """有効な初期解を生成"""
        for attempt in range(max_attempts):
            n_terms = random.randint(
                self.config.min_terms,
                min(4, self.config.max_terms)
            )
            expr = self._random_expression_with_terms(
                n_features, transformations, n_terms, attempt
            )
            expr = self._fit_and_simplify(expr, X, y, metric)
            if expr is not None:
                return expr
        return None

    def _random_expression_with_terms(self, n_features: int,
                                       transformations: List[str],
                                       n_terms: int,
                                       attempt: int = 0) -> EnhancedExpression:
        """
        ランダムな式を生成（多様性を確保する戦略付き）。
        attempt が小さいうちは単純な多項式構造を優先する。
        """
        terms = []
        use_simple = (attempt < 100)  # 最初の100回は単純構造優先

        for t_idx in range(n_terms):
            if use_simple and 'id' in transformations:
                transformation = 'id'
            else:
                transformation = random.choice(transformations)

            exponents = [0] * n_features

            if use_simple:
                # 単純構造: 各項は1つの変数のみ使用
                var_idx = t_idx % n_features if n_features > 0 else 0
                k = random.randint(1, self.config.k_range[1])
                exponents[var_idx] = k
            else:
                # 複雑構造: 複数変数を使用
                n_active = random.randint(1, min(3, n_features))
                active_vars = random.sample(range(n_features), n_active)
                for v in active_vars:
                    exponents[v] = random.randint(*self.config.k_range)

            internal_const = random.uniform(*self.config.const_init_range)

            # 物理定数モードの場合、一定確率で物理定数を使用
            if self.config.physics_mode and random.random() < 0.2:
                phys_keys = list(PHYSICAL_CONSTANTS.keys())
                key = random.choice(phys_keys)
                internal_const = PHYSICAL_CONSTANTS[key][0]

            terms.append(EnhancedTerm(transformation, exponents, internal_const))

        return EnhancedExpression(terms)

    def _fit_and_simplify(self, expression: EnhancedExpression,
                          X: np.ndarray, y: np.ndarray,
                          metric: ErrorMetric) -> Optional[EnhancedExpression]:
        """係数をフィットし、オプションで簡約化"""
        expr = self.optimizer.fit(expression, X, y, metric)
        if expr is None:
            return None

        # 簡約化
        if self.config.enable_simplification:
            expr = self.simplifier.simplify_expression(expr)
            if not expr.terms:
                return None

        # 複雑さが上限を超える場合は棄却
        if expr.complexity > self.config.max_complexity:
            return None

        return expr

    def _adaptive_perturb(self, expression: EnhancedExpression, T: float,
                          n_features: int, transformations: List[str],
                          stagnation_count: int) -> EnhancedExpression:
        """
        適応的摂動: 温度と停滞度に応じて操作の重みを変更。

        高温時/停滞時: 構造変更を優先（add_term, remove_term, reset_term）
        低温時: 微調整を優先（mutate_const, inc_exp, dec_exp）
        """
        expr = expression.copy()
        T_norm = min(T / self.config.T_max, 1.0)  # 0～1に正規化

        # 停滞時は探索的操作の重みを上げる
        explore_boost = min(stagnation_count / 1000.0, 1.0)

        # 操作の重み（温度と停滞度に応じて調整）
        structural_w = 0.3 + 0.4 * T_norm + 0.3 * explore_boost  # 構造変更
        fine_tune_w = 1.0 - structural_w  # 微調整

        if random.random() < structural_w:
            # === 構造変更操作 ===
            ops = ['add_term', 'remove_term', 'reset_term', 'replace_func']
            op = random.choice(ops)
        else:
            # === 微調整操作 ===
            ops = ['inc_exp', 'dec_exp', 'mutate_const', 'swap_exponents']
            op = random.choice(ops)

        # --- 各操作の実装 ---
        if op == 'replace_func' and expr.terms:
            idx = random.randint(0, len(expr.terms) - 1)
            expr.terms[idx].transformation = random.choice(transformations)

        elif op == 'inc_exp' and expr.terms:
            tidx = random.randint(0, len(expr.terms) - 1)
            vidx = random.randint(0, n_features - 1)
            k = expr.terms[tidx].exponents[vidx]
            expr.terms[tidx].exponents[vidx] = min(
                k + 1, self.config.k_range[1]
            )

        elif op == 'dec_exp' and expr.terms:
            tidx = random.randint(0, len(expr.terms) - 1)
            vidx = random.randint(0, n_features - 1)
            k = expr.terms[tidx].exponents[vidx]
            expr.terms[tidx].exponents[vidx] = max(
                k - 1, self.config.k_range[0]
            )

        elif op == 'swap_exponents' and expr.terms and n_features >= 2:
            # 2つの変数の指数を交換
            tidx = random.randint(0, len(expr.terms) - 1)
            v1, v2 = random.sample(range(n_features), 2)
            e = expr.terms[tidx].exponents
            e[v1], e[v2] = e[v2], e[v1]

        elif op == 'add_term' and len(expr.terms) < self.config.max_terms:
            guided = False

            # --- 残差相関ベースのガイド付き項追加 ---
            if (self._monomial_cache is not None
                    and self._X is not None
                    and expression.coefficients is not None
                    and random.random() < 0.6):
                try:
                    y_pred = expression.predict(self._X)
                    residuals = self._y - y_pred
                    G_cache, exps_cache = self._monomial_cache

                    # 残差との相関を計算（ベクトル化）
                    r = residuals - np.mean(residuals)
                    G_c = G_cache - G_cache.mean(axis=0)
                    norm_r = np.sqrt(np.sum(r ** 2)) + 1e-15
                    norms_g = np.sqrt(np.sum(G_c ** 2, axis=0)) + 1e-15
                    corrs = np.abs(G_c.T @ r) / (norms_g * norm_r)

                    # 既に式に含まれている項を除外
                    existing = set()
                    for t in expr.terms:
                        if t.transformation == 'id':
                            existing.add(tuple(t.exponents))
                    for k in range(len(corrs)):
                        if tuple(exps_cache[k]) in existing:
                            corrs[k] = -1.0

                    if np.max(corrs) > 0.01:
                        # 上位5つからランダム選択（多様性のため）
                        top_k = min(5, int(np.sum(corrs > 0)))
                        top_indices = np.argsort(corrs)[-top_k:]
                        chosen = random.choice(top_indices)
                        if corrs[chosen] > 0:
                            expr.terms.append(
                                EnhancedTerm('id', list(exps_cache[chosen]), 1.0)
                            )
                            guided = True
                except Exception:
                    pass

            # --- フォールバック: ランダム追加 ---
            if not guided:
                exponents = [0] * n_features
                n_active = random.randint(1, min(2, n_features))
                for v in random.sample(range(n_features), n_active):
                    exponents[v] = random.randint(*self.config.k_range)
                new_const = random.uniform(*self.config.const_init_range)

                if self.config.physics_mode and random.random() < 0.15:
                    key = random.choice(list(PHYSICAL_CONSTANTS.keys()))
                    new_const = PHYSICAL_CONSTANTS[key][0]

                expr.terms.append(
                    EnhancedTerm(random.choice(transformations), exponents, new_const)
                )

        elif op == 'remove_term' and len(expr.terms) > self.config.min_terms:
            # 係数が最も小さい項を優先的に除去（50%の確率）
            if expr.coefficients is not None and random.random() < 0.5:
                # 最小の|係数|を持つ項を除去
                coefs = [abs(expr.coefficients[i + 1])
                         for i in range(len(expr.terms))]
                min_idx = int(np.argmin(coefs))
                expr.terms.pop(min_idx)
            else:
                expr.terms.pop(random.randint(0, len(expr.terms) - 1))

        elif op == 'reset_term' and expr.terms:
            # 1つの項を完全にランダム化
            tidx = random.randint(0, len(expr.terms) - 1)
            exponents = [0] * n_features
            n_active = random.randint(1, min(2, n_features))
            for v in random.sample(range(n_features), n_active):
                exponents[v] = random.randint(*self.config.k_range)
            expr.terms[tidx] = EnhancedTerm(
                random.choice(transformations),
                exponents,
                random.uniform(*self.config.const_init_range),
            )

        elif op == 'mutate_const' and expr.terms:
            tidx = random.randint(0, len(expr.terms) - 1)

            if self.config.physics_mode and random.random() < 0.1:
                key = random.choice(list(PHYSICAL_CONSTANTS.keys()))
                expr.terms[tidx].internal_const = PHYSICAL_CONSTANTS[key][0]
            else:
                # 温度に応じたスケールの変異
                scale = max(T * 2.0, 0.01)
                delta = random.gauss(0, scale)
                new_const = expr.terms[tidx].internal_const + delta
                new_const = np.clip(new_const,
                                    self.config.const_min,
                                    self.config.const_max)
                expr.terms[tidx].internal_const = float(new_const)

        return expr

    # ========== 多項式フィッティングフェーズ ==========

    def _generate_candidate_monomials(self, n_features: int) -> List[list]:
        """
        候補モノミアル（指数ベクトル）を系統的に生成する。

        1変数項:    x_i^k  (k ∈ k_range, k ≠ 0)
        2変数交互作用項: x_i^k1 * x_j^k2
        3変数交互作用項: x_i * x_j * x_k (変数4個以下のみ)

        Returns:
            指数ベクトルのリスト
        """
        k_min, k_max = self.config.k_range
        candidates: List[list] = []
        seen: set = set()

        # === 1変数の項: x_i^k ===
        for i in range(n_features):
            for k in range(k_min, k_max + 1):
                if k == 0:
                    continue
                exps = [0] * n_features
                exps[i] = k
                key = tuple(exps)
                if key not in seen:
                    candidates.append(exps)
                    seen.add(key)

        # === 2変数の交互作用項: x_i^k1 * x_j^k2 ===
        if n_features >= 2:
            # 交互作用の指数範囲を制限（組み合わせ爆発を抑制）
            ik_min = max(k_min, -2)
            ik_max = min(k_max, 2)
            for i, j in combinations(range(n_features), 2):
                for k1 in range(ik_min, ik_max + 1):
                    if k1 == 0:
                        continue
                    for k2 in range(ik_min, ik_max + 1):
                        if k2 == 0:
                            continue
                        exps = [0] * n_features
                        exps[i] = k1
                        exps[j] = k2
                        key = tuple(exps)
                        if key not in seen:
                            candidates.append(exps)
                            seen.add(key)

        # === 3変数の交互作用項（変数4個以下のみ、指数は ±1）===
        if 3 <= n_features <= 4:
            for combo in combinations(range(n_features), 3):
                for signs in [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]:
                    exps = [0] * n_features
                    for idx, s in zip(combo, signs):
                        exps[idx] = s
                    key = tuple(exps)
                    if key not in seen:
                        candidates.append(exps)
                        seen.add(key)

        return candidates

    def _polynomial_fitting_phase(self, X: np.ndarray, y: np.ndarray,
                                   n_features: int, metric: ErrorMetric):
        """
        多項式フィッティングフェーズ。

        候補モノミアルを系統的に列挙し、前進選択法（Forward Stepwise Selection）
        ＋最小二乗法（OLS）で最適な多項式を各複雑さレベルで発見する。

        多項式ターゲットの場合、このフェーズだけで正解に到達できる。
        非多項式ターゲットの場合でも、良い多項式ベースラインを提供し、
        後続のSAフェーズでの探索効率を大幅に改善する。
        """
        candidates = self._generate_candidate_monomials(n_features)
        if not candidates:
            return

        n_samples = X.shape[0]

        # === 全候補モノミアルを評価 ===
        G_all = np.zeros((n_samples, len(candidates)))
        for j, exps in enumerate(candidates):
            term = EnhancedTerm('id', list(exps), 1.0)
            G_all[:, j] = term.evaluate(X)

        # 有効な列のみ残す（NaN/Inf/定数列を除外）
        valid_mask = np.all(np.isfinite(G_all), axis=0)
        col_stds = np.std(G_all, axis=0)
        valid_mask &= (col_stds > 1e-15)

        valid_idx = np.where(valid_mask)[0]
        if len(valid_idx) == 0:
            return

        G_valid = G_all[:, valid_idx]
        valid_exps = [candidates[i] for i in valid_idx]

        # キャッシュ保存（SAのガイド付き摂動で再利用）
        self._monomial_cache = (G_valid.copy(), [list(e) for e in valid_exps])

        n_valid = len(valid_exps)
        max_steps = min(self.config.max_terms, n_valid)
        bias = np.ones((n_samples, 1))

        # === Forward Stepwise Selection ===
        selected: List[int] = []  # valid_exps へのインデックス
        remaining = set(range(n_valid))

        for step in range(max_steps):
            if self._stop_event.is_set():
                break

            # --- 候補の絞り込み（候補が多い場合は相関で上位を選抜）---
            if len(remaining) > 100:
                # 現在モデルの残差を計算
                if selected:
                    A_curr = np.column_stack(
                        [bias] + [G_valid[:, s:s + 1] for s in selected]
                    )
                    try:
                        c_curr, _, _, _ = np.linalg.lstsq(A_curr, y, rcond=None)
                        residual = y - (A_curr @ c_curr).ravel()
                    except Exception:
                        residual = y - np.mean(y)
                else:
                    residual = y - np.mean(y)

                # 残差との相関で上位候補を選抜
                rem_list = list(remaining)
                G_rem = G_valid[:, rem_list]
                r_c = residual - np.mean(residual)
                G_c = G_rem - G_rem.mean(axis=0)
                norm_r = np.sqrt(np.sum(r_c ** 2)) + 1e-15
                norms_g = np.sqrt(np.sum(G_c ** 2, axis=0)) + 1e-15
                corrs = np.abs(G_c.T @ r_c) / (norms_g * norm_r)

                top_k = min(50, len(corrs))
                top_local = np.argsort(corrs)[-top_k:]
                eval_set = {rem_list[i] for i in top_local}
            else:
                eval_set = remaining

            # --- 各候補でOLSを試し、最良を選択 ---
            best_err = float('inf')
            best_j = -1

            if selected:
                A_base = np.column_stack(
                    [bias] + [G_valid[:, s:s + 1] for s in selected]
                )
            else:
                A_base = bias

            for j in eval_set:
                A_trial = np.column_stack([A_base, G_valid[:, j:j + 1]])
                try:
                    c, _, _, _ = np.linalg.lstsq(A_trial, y, rcond=None)
                    yp = (A_trial @ c).ravel()
                    if not np.all(np.isfinite(yp)):
                        continue
                    err = compute_error(y, yp, metric)
                    if np.isfinite(err) and err < best_err:
                        best_err = err
                        best_j = j
                except Exception:
                    continue

            if best_j < 0:
                break

            selected.append(best_j)
            remaining.discard(best_j)

            # --- 式を構築してパレートフロントに登録 ---
            terms = [EnhancedTerm('id', list(valid_exps[s]), 1.0)
                     for s in selected]
            expr = EnhancedExpression(terms)
            expr = self._fit_and_simplify(expr, X, y, metric)

            if expr is not None and expr.complexity <= self.config.max_complexity:
                self.pareto_front.update(expr)
                if expr.train_error < self.best_error:
                    self.best_error = expr.train_error
                    self.best_expression = expr.copy()

            # 目標達成チェック
            if (self.config.target_value is not None
                    and self.best_error <= self.config.target_value):
                break

            # ほぼ完全なフィット（1-R² < 1e-10 等）なら終了
            if best_err < 1e-10:
                break
