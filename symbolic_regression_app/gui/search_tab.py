"""
探索の実行タブ
==============
探索の実行・中断・終了、リアルタイム結果表示、グラフ表示、結果の保存。
"""

import numpy as np
import time
from pathlib import Path
from typing import Optional, List

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QTableWidget, QTableWidgetItem,
    QSplitter, QMessageBox, QHeaderView, QSizePolicy,
    QFileDialog,
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer, Slot
from PySide6.QtGui import QColor, QBrush

from engine.sr_engine import SymbolicRegressionEngine
from engine.optimizer import SearchConfig, ErrorMetric, compute_error
from engine.expression import EnhancedExpression
from engine.pareto import ParetoSolution
from gui.chart_widgets import ChartWidget
from utils.file_export import (
    get_output_dir, get_timestamp_prefix,
    save_pareto_csv, save_pareto_json, save_graph_data_csv,
)


class SearchWorker(QThread):
    """探索を実行するワーカースレッド

    注意: QThread には組み込みの finished シグナルがあるため、
    カスタムシグナルで同名を定義してはならない（シャドウイングの問題）。
    完了通知には QThread 組み込みの finished を使用する。
    """

    # iter, T, best_err, pareto, elapsed, all_solutions
    progress = Signal(int, float, float, list, float, list)
    error_occurred = Signal(str)

    def __init__(self, engine: SymbolicRegressionEngine,
                 X: np.ndarray, y: np.ndarray,
                 var_names: List[str]):
        super().__init__()
        self.engine = engine
        self.X = X
        self.y = y
        self.var_names = var_names

    def run(self):
        try:
            self.engine.run(
                self.X, self.y,
                var_names=self.var_names,
                progress_callback=self._progress_callback,
            )
        except Exception as e:
            self.error_occurred.emit(str(e))
        # QThread の組み込み finished シグナルが run() 終了時に自動発行される

    def _progress_callback(self, iteration, temperature, best_error,
                           pareto_solutions, elapsed, all_solutions):
        self.progress.emit(
            iteration, temperature, best_error,
            pareto_solutions, elapsed,
            all_solutions,
        )


class SearchTab(QWidget):
    """探索の実行タブ"""

    # 選択された式が変わった時のシグナル
    expression_selected = Signal(object)  # EnhancedExpression

    def __init__(self, parent=None):
        super().__init__(parent)
        self.engine: Optional[SymbolicRegressionEngine] = None
        self.worker: Optional[SearchWorker] = None
        self.X: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.var_names: List[str] = []
        self.target_name: str = ""
        self.pareto_solutions: List[ParetoSolution] = []
        self.all_solutions: List[ParetoSolution] = []  # 全複雑さの解
        self.selected_expression: Optional[EnhancedExpression] = None
        self.metric: ErrorMetric = ErrorMetric.ONE_MINUS_R2
        self._graph_dirty: bool = False  # グラフ要更新フラグ

        # グラフ遅延描画用タイマー（UIイベントを優先処理するため）
        self._graph_timer = QTimer(self)
        self._graph_timer.setSingleShot(True)
        self._graph_timer.setInterval(50)  # 50ms遅延
        self._graph_timer.timeout.connect(self._do_update_graph)

        # 結果テーブル更新の遅延/間引き（進捗に毎回テーブル更新するとUIが重くなるため）
        self._result_table_timer = QTimer(self)
        self._result_table_timer.setSingleShot(True)
        self._result_table_timer.setInterval(50)
        self._result_table_timer.timeout.connect(
            self._do_update_result_table
        )
        self._pending_table_solutions: List[ParetoSolution] = []
        self._pending_pareto_complexities: set = set()
        self._last_table_update_time: float = 0.0
        self._table_update_min_interval: float = 2.0  # 2秒に1回程度

        self._init_ui()

    def _init_ui(self):
        """UIを初期化"""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)

        # === 制御ボタン行 ===
        ctrl_layout = QHBoxLayout()
        self.btn_start = QPushButton("▶ 実行")
        self.btn_start.setFixedWidth(100)
        self.btn_start.setStyleSheet(
            "QPushButton { background-color: #4CAF50; color: white; "
            "font-weight: bold; padding: 8px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #388E3C; }"
            "QPushButton:disabled { background-color: #ccc; }"
        )
        self.btn_start.clicked.connect(self._start_search)
        ctrl_layout.addWidget(self.btn_start)

        self.btn_pause = QPushButton("⏸ 中断")
        self.btn_pause.setFixedWidth(100)
        self.btn_pause.setEnabled(False)
        self.btn_pause.setStyleSheet(
            "QPushButton { background-color: #FF9800; color: white; "
            "font-weight: bold; padding: 8px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #F57C00; }"
            "QPushButton:disabled { background-color: #ccc; }"
        )
        self.btn_pause.clicked.connect(self._pause_search)
        ctrl_layout.addWidget(self.btn_pause)

        self.btn_stop = QPushButton("⏹ 終了")
        self.btn_stop.setFixedWidth(100)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet(
            "QPushButton { background-color: #F44336; color: white; "
            "font-weight: bold; padding: 8px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #D32F2F; }"
            "QPushButton:disabled { background-color: #ccc; }"
        )
        self.btn_stop.clicked.connect(self._stop_search)
        ctrl_layout.addWidget(self.btn_stop)

        ctrl_layout.addSpacing(20)

        # ステータス表示
        self.status_label = QLabel("待機中")
        self.status_label.setStyleSheet("font-size: 14px; color: #666;")
        ctrl_layout.addWidget(self.status_label)
        ctrl_layout.addStretch()

        # 経過時間
        self.time_label = QLabel("")
        self.time_label.setStyleSheet("font-size: 21px; color: #333;")
        ctrl_layout.addWidget(self.time_label)

        main_layout.addLayout(ctrl_layout)

        # === メインコンテンツ（スプリッター） ===
        splitter = QSplitter(Qt.Horizontal)

        # 左パネル: 候補式リスト
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 4, 0, 0)

        left_header = QHBoxLayout()
        left_header.addWidget(QLabel("候補式リスト（Pareto front）"))
        left_header.addStretch()

        # 保存ボタン
        self.btn_save_results = QPushButton("結果の保存")
        self.btn_save_results.setFixedWidth(120)
        self.btn_save_results.setStyleSheet("background-color: #FFFFFF;")
        self.btn_save_results.clicked.connect(self._save_results)
        left_header.addWidget(self.btn_save_results)
        left_layout.addLayout(left_header)

        self.result_table = QTableWidget()
        self.result_table.setColumnCount(3)
        self.result_table.setHorizontalHeaderLabels(['複雑さ', '誤差', '候補式'])
        header = self.result_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Interactive)
        header.setSectionResizeMode(1, QHeaderView.Interactive)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        default_w = header.defaultSectionSize()
        header.resizeSection(0, int(default_w * 0.6))
        header.resizeSection(1, int(default_w * 0.6))
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.result_table.setSelectionMode(QTableWidget.SingleSelection)
        self.result_table.setAlternatingRowColors(False)  # 行ごとに独自色を設定するため
        self.result_table.currentCellChanged.connect(self._on_row_selected)
        left_layout.addWidget(self.result_table)

        # 選択された式の表示
        self.formula_label = QLabel("")
        self.formula_label.setWordWrap(True)
        self.formula_label.setStyleSheet(
            "font-family: 'Consolas', monospace; font-size: 13px; "
            "padding: 6px; background-color: #f5f5f5; border-radius: 4px;"
        )
        self.formula_label.setMinimumHeight(40)
        left_layout.addWidget(self.formula_label)

        splitter.addWidget(left_panel)

        # 右パネル: グラフ
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 4, 0, 0)

        graph_header = QHBoxLayout()
        graph_header.addWidget(QLabel("グラフ表示:"))
        self.graph_type_combo = QComboBox()
        self.graph_type_combo.addItems([
            '精度確認（1変数）',
            '精度確認（全体）',
            '学習曲線',
            '学習曲線（log）',
            '関数規模の影響',
        ])
        self.graph_type_combo.currentIndexChanged.connect(self._request_graph_update)
        graph_header.addWidget(self.graph_type_combo)

        # 1変数表示時の変数選択
        graph_header.addWidget(QLabel("変数:"))
        self.graph_var_combo = QComboBox()
        self.graph_var_combo.currentIndexChanged.connect(self._request_graph_update)
        graph_header.addWidget(self.graph_var_combo)

        graph_header.addStretch()

        self.btn_save_graph = QPushButton("グラフデータ保存")
        self.btn_save_graph.setFixedWidth(160)
        self.btn_save_graph.setStyleSheet("background-color: #FFFFFF;")
        self.btn_save_graph.clicked.connect(self._save_graph_data)
        graph_header.addWidget(self.btn_save_graph)

        right_layout.addLayout(graph_header)

        self.chart = ChartWidget()
        right_layout.addWidget(self.chart)

        splitter.addWidget(right_panel)
        splitter.setSizes([400, 600])

        main_layout.addWidget(splitter)

    # ================================================================
    # 探索制御
    # ================================================================
    def set_data(self, X: np.ndarray, y: np.ndarray,
                 var_names: List[str], target_name: str):
        """探索データを設定"""
        self.X = X
        self.y = y
        self.var_names = var_names
        self.target_name = target_name

        # グラフ用の変数選択を更新
        self.graph_var_combo.clear()
        for name in var_names:
            self.graph_var_combo.addItem(name)

    def _start_search(self):
        """探索を開始（探索タブ内のボタンから呼ばれる）"""
        try:
            # 親ウィンドウからデータと設定を取得
            main_window = self.window()
            if not hasattr(main_window, 'data_setup_tab'):
                QMessageBox.warning(self, "エラー",
                                   "メインウィンドウが見つかりません。")
                return

            data_tab = main_window.data_setup_tab

            # データ取得
            result = data_tab.get_data()
            X, y, var_names, target_name, feature_cols, error = result
            if error:
                QMessageBox.warning(self, "データエラー",
                                   f"データの準備が完了していません:\n{error}")
                return
            if X is None or y is None:
                QMessageBox.warning(self, "エラー",
                                   "データが設定されていません。\n"
                                   "「1. データと設定」タブでデータを読み込んでください。")
                return

            self.set_data(X, y, var_names, target_name)

            # 設定取得
            config = data_tab.get_search_config()
            if config is None:
                return

            # エンジン起動
            self._launch_engine(config)

        except Exception as e:
            QMessageBox.critical(self, "起動エラー",
                                f"探索の開始に失敗しました:\n{e}")

    def start_with_config(self, X, y, var_names, target_name, config):
        """データと設定を直接受け取って探索を開始（メインウィンドウから呼ばれる）"""
        try:
            self.set_data(X, y, var_names, target_name)
            self._launch_engine(config)
        except Exception as e:
            QMessageBox.critical(self, "起動エラー",
                                f"探索の開始に失敗しました:\n{e}")

    def _launch_engine(self, config: SearchConfig):
        """エンジンを起動する共通処理"""
        # 前回のワーカーが残っていたら停止・切断
        if self.worker is not None:
            try:
                self.worker.progress.disconnect(self._on_progress)
                self.worker.finished.disconnect(self._on_finished)
                self.worker.error_occurred.disconnect(self._on_error)
            except RuntimeError:
                pass  # 接続がなければ無視
            if self.worker.isRunning():
                self.engine.stop()
                self.worker.wait(3000)

        self.metric = config.error_metric

        # エンジン初期化
        self.engine = SymbolicRegressionEngine(config)

        # ワーカースレッド開始
        self.worker = SearchWorker(self.engine, self.X, self.y, self.var_names)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.start()

        self._set_running_ui(True)
        self.status_label.setText("探索中...")
        self.status_label.setStyleSheet("font-size: 14px; color: #4CAF50;")

    def _pause_search(self):
        """探索を一時停止/再開"""
        if self.engine is None:
            return

        if self.engine.is_paused:
            self.engine.resume()
            self.btn_pause.setText("⏸ 中断")
            self.status_label.setText("探索中...")
            self.status_label.setStyleSheet("font-size: 14px; color: #4CAF50;")
        else:
            self.engine.pause()
            self.btn_pause.setText("▶ 再開")
            self.status_label.setText("中断中")
            self.status_label.setStyleSheet("font-size: 14px; color: #FF9800;")

    def _stop_search(self):
        """探索を終了"""
        if self.engine:
            self.engine.stop()

    def _set_running_ui(self, running: bool):
        """UI状態を切り替え"""
        self.btn_start.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_stop.setEnabled(running)
        if running:
            self.btn_pause.setText("⏸ 中断")

    # ================================================================
    # コールバック
    # ================================================================
    @Slot(int, float, float, list, float, list)
    def _on_progress(self, iteration, temperature, best_error,
                     pareto_solutions, elapsed, all_solutions):
        """進捗更新（軽量: テキスト更新中心、結果テーブルは遅延/間引き）"""
        self.pareto_solutions = pareto_solutions
        self.all_solutions = all_solutions

        # ステータス更新（テキストのみ - 軽量）
        mins = int(elapsed) // 60
        secs = int(elapsed) % 60
        self.time_label.setText(
            f"反復: {iteration:,}  |  温度: {temperature:.3f}  |  "
            f"最良誤差: {best_error:.6f}  |  経過: {mins:02d}:{secs:02d}"
        )

        # ※ 探索中はグラフを自動更新しない（重いため）
        # グラフはユーザーがグラフ種類を切り替えた時、
        # 行を選択した時、または探索完了時に描画する
        self._graph_dirty = True

        # 結果テーブル更新は、イベントループを詰まらせないように遅延/間引きする
        pareto_complexities = {sol.complexity for sol in pareto_solutions}
        now = time.time()
        # すでにタイマーが走っていれば、次の更新用データだけ差し替える
        self._pending_table_solutions = all_solutions
        self._pending_pareto_complexities = pareto_complexities
        if (now - self._last_table_update_time) >= self._table_update_min_interval:
            if not self._result_table_timer.isActive():
                self._result_table_timer.start()

    @Slot()
    def _on_finished(self):
        """探索完了"""
        # 完了時に最終結果を描画するため、遅延更新を止める
        self._result_table_timer.stop()
        self._set_running_ui(False)
        self.status_label.setText("完了")
        self.status_label.setStyleSheet("font-size: 14px; color: #2196F3;")

        # 最終結果を更新（完了時はグラフも含めて更新）
        if self.engine:
            pareto = self.engine.pareto_front.get_pareto_optimal()
            all_sol = self.engine.pareto_front.get_all_solutions()
            self.pareto_solutions = pareto
            self.all_solutions = all_sol
            pareto_complexities = {sol.complexity for sol in pareto}
            self._update_result_table(all_sol, pareto_complexities)
            self._update_graph()
            self._graph_dirty = False

    @Slot(str)
    def _on_error(self, error_msg):
        """エラー発生"""
        self._result_table_timer.stop()
        self._set_running_ui(False)
        self.status_label.setText("エラー")
        self.status_label.setStyleSheet("font-size: 14px; color: #F44336;")
        QMessageBox.critical(self, "探索エラー", f"探索中にエラーが発生しました:\n{error_msg}")

    def _do_update_result_table(self):
        """遅延/間引きした結果テーブルの更新"""
        if not self._pending_table_solutions:
            return
        self._update_result_table(
            self._pending_table_solutions,
            self._pending_pareto_complexities,
        )
        self._last_table_update_time = time.time()

    # ================================================================
    # テーブル更新
    # ================================================================
    # パレート最適解の色（明るい白背景、通常文字色）
    _COLOR_PARETO_BG = QColor(255, 255, 255)       # 白
    _COLOR_PARETO_FG = QColor(0, 0, 0)             # 黒
    # 非最適解の色（薄い灰色背景、薄い文字色）
    _COLOR_DOMINATED_BG = QColor(235, 235, 235)    # 明るい灰色
    _COLOR_DOMINATED_FG = QColor(160, 160, 160)    # 薄いグレー文字

    # ブラシはインスタンスを使い回す（毎回生成しない）
    _BRUSH_PARETO_BG = QBrush(QColor(255, 255, 255))
    _BRUSH_PARETO_FG = QBrush(QColor(0, 0, 0))
    _BRUSH_DOMINATED_BG = QBrush(QColor(235, 235, 235))
    _BRUSH_DOMINATED_FG = QBrush(QColor(160, 160, 160))

    def _update_result_table(self, solutions: List[ParetoSolution],
                             pareto_complexities: set = None):
        """候補式テーブルを更新（差分検知: 変化した行のみ更新）"""
        if pareto_complexities is None:
            pareto_complexities = set()

        # シグナルを一時ブロックしてちらつきを防止
        self.result_table.blockSignals(True)
        try:
            n = len(solutions)
            old_n = self.result_table.rowCount()

            if n != old_n:
                self.result_table.setRowCount(n)

            for i, sol in enumerate(solutions):
                is_pareto = sol.complexity in pareto_complexities
                error_str = f'{sol.error:.6f}'
                complexity_str = str(sol.complexity)

                # 既存アイテムがあれば差分チェック
                item_c = self.result_table.item(i, 0)
                if item_c is not None:
                    # 内容が同じならスキップ（差分更新）
                    if (i < old_n
                            and item_c.text() == complexity_str
                            and self.result_table.item(i, 1) is not None
                            and self.result_table.item(i, 1).text() == error_str):
                        # 色だけ更新が必要な場合を除きスキップ
                        # (パレート状態が変わった可能性がある)
                        bg = self._BRUSH_PARETO_BG if is_pareto else self._BRUSH_DOMINATED_BG
                        fg = self._BRUSH_PARETO_FG if is_pareto else self._BRUSH_DOMINATED_FG
                        if item_c.background() != bg:
                            for col_idx in range(3):
                                it = self.result_table.item(i, col_idx)
                                if it:
                                    it.setBackground(bg)
                                    it.setForeground(fg)
                        continue

                # ブラシ選択
                bg = self._BRUSH_PARETO_BG if is_pareto else self._BRUSH_DOMINATED_BG
                fg = self._BRUSH_PARETO_FG if is_pareto else self._BRUSH_DOMINATED_FG

                # 複雑さ列
                if item_c is None:
                    item_c = QTableWidgetItem()
                    item_c.setTextAlignment(Qt.AlignCenter)
                    self.result_table.setItem(i, 0, item_c)
                item_c.setText(complexity_str)
                item_c.setBackground(bg)
                item_c.setForeground(fg)

                # 誤差列
                item_e = self.result_table.item(i, 1)
                if item_e is None:
                    item_e = QTableWidgetItem()
                    item_e.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    self.result_table.setItem(i, 1, item_e)
                item_e.setText(error_str)
                item_e.setBackground(bg)
                item_e.setForeground(fg)

                # 式列
                item_f = self.result_table.item(i, 2)
                if item_f is None:
                    item_f = QTableWidgetItem()
                    self.result_table.setItem(i, 2, item_f)
                item_f.setText(sol.formula_string)
                item_f.setBackground(bg)
                item_f.setForeground(fg)
        finally:
            self.result_table.blockSignals(False)

    def _on_row_selected(self, row, col, prev_row, prev_col):
        """テーブルの行選択時（テーブルは all_solutions ベース）"""
        if 0 <= row < len(self.all_solutions):
            sol = self.all_solutions[row]
            self.selected_expression = sol.expression
            self.formula_label.setText(
                f"f({', '.join(self.var_names)}) = {sol.formula_string}"
            )
            self.expression_selected.emit(sol.expression)
            # グラフは遅延描画（UIの応答性を優先）
            self._request_graph_update()

    # ================================================================
    # グラフ更新
    # ================================================================
    def _request_graph_update(self):
        """グラフ更新をリクエスト（遅延実行でUI応答性を確保）

        連続して呼ばれた場合はタイマーがリセットされ、
        最後のリクエストから50ms後に1回だけ描画する。
        """
        self._graph_timer.start()  # タイマーリスタート

    def _do_update_graph(self):
        """タイマー経由で実際にグラフを描画"""
        self._update_graph()

    def _update_graph(self):
        """選択されたグラフタイプで描画"""
        graph_idx = self.graph_type_combo.currentIndex()

        if graph_idx == 0:
            self._draw_accuracy_1d()
        elif graph_idx == 1:
            self._draw_accuracy_overall()
        elif graph_idx == 2:
            self._draw_learning_curve(log_scale=False)
        elif graph_idx == 3:
            self._draw_learning_curve(log_scale=True)
        elif graph_idx == 4:
            self._draw_complexity_vs_error()

    def _draw_accuracy_1d(self):
        """精度確認（1変数）"""
        if self.selected_expression is None or self.X is None:
            return

        var_idx = self.graph_var_combo.currentIndex()
        if var_idx < 0 or var_idx >= self.X.shape[1]:
            return

        try:
            y_pred = self.selected_expression.predict(self.X)
            x_data = self.X[:, var_idx]
            var_name = self.var_names[var_idx] if var_idx < len(self.var_names) else f'x{var_idx}'

            self.chart.plot_accuracy_1d(
                x_data, self.y, y_pred,
                x_label=var_name,
                y_label=self.target_name or 'target',
            )
        except Exception:
            pass

    def _draw_accuracy_overall(self):
        """精度確認（全体）"""
        if self.selected_expression is None or self.X is None:
            return

        try:
            y_pred = self.selected_expression.predict(self.X)
            self.chart.plot_accuracy_overall(self.y, y_pred)
        except Exception:
            pass

    def _draw_learning_curve(self, log_scale=False):
        """学習曲線"""
        if self.engine is None or not self.engine.learning_curve:
            return

        iterations = [d['iteration'] for d in self.engine.learning_curve]
        errors = [d['best_error'] for d in self.engine.learning_curve]

        self.chart.plot_learning_curve(iterations, errors, log_scale=log_scale)

    def _draw_complexity_vs_error(self):
        """関数規模の影響（全解 + パレートフロント）"""
        if not self.all_solutions:
            return

        # 全解を灰色でプロット、パレート最適を強調
        all_c = [sol.complexity for sol in self.all_solutions]
        all_e = [sol.error for sol in self.all_solutions]
        pareto_c = [sol.complexity for sol in self.pareto_solutions]
        pareto_e = [sol.error for sol in self.pareto_solutions]

        self.chart.plot_complexity_vs_error(
            all_c, all_e,
            pareto_complexities=pareto_c,
            pareto_errors=pareto_e,
        )

    # ================================================================
    # 保存機能
    # ================================================================
    def _save_results(self):
        """結果を保存"""
        if not self.pareto_solutions:
            QMessageBox.information(self, "情報", "保存する結果がありません")
            return

        output_dir = get_output_dir()
        prefix = get_timestamp_prefix()
        metric_name = self.metric.value if self.metric else "Error"

        csv_path = output_dir / f"{prefix}pareto_results.csv"
        json_path = output_dir / f"{prefix}pareto_results.json"

        try:
            save_pareto_csv(self.pareto_solutions, str(csv_path), metric_name)
            save_pareto_json(self.pareto_solutions, str(json_path), metric_name)
            QMessageBox.information(
                self, "保存完了",
                f"結果を保存しました:\n{csv_path}\n{json_path}"
            )
        except Exception as e:
            QMessageBox.critical(self, "保存エラー", f"保存に失敗しました:\n{e}")

    def _save_graph_data(self):
        """グラフデータを保存"""
        output_dir = get_output_dir()
        prefix = get_timestamp_prefix()

        graph_idx = self.graph_type_combo.currentIndex()

        try:
            if graph_idx in (0, 1) and self.selected_expression is not None and self.X is not None:
                y_pred = self.selected_expression.predict(self.X)
                data_dict = {
                    'actual': self.y,
                    'predicted': y_pred,
                }
                if graph_idx == 0:
                    var_idx = self.graph_var_combo.currentIndex()
                    if 0 <= var_idx < self.X.shape[1]:
                        name = self.var_names[var_idx] if var_idx < len(self.var_names) else f'x{var_idx}'
                        data_dict[name] = self.X[:, var_idx]

                filepath = output_dir / f"{prefix}graph_data.csv"
                save_graph_data_csv(data_dict, str(filepath))
                QMessageBox.information(self, "保存完了", f"グラフデータを保存しました:\n{filepath}")

            elif graph_idx in (2, 3) and self.engine and self.engine.learning_curve:
                iterations = np.array([d['iteration'] for d in self.engine.learning_curve])
                errors = np.array([d['best_error'] for d in self.engine.learning_curve])
                data_dict = {'iteration': iterations, 'best_error': errors}
                filepath = output_dir / f"{prefix}learning_curve.csv"
                save_graph_data_csv(data_dict, str(filepath))
                QMessageBox.information(self, "保存完了", f"学習曲線データを保存しました:\n{filepath}")

            elif graph_idx == 4 and self.all_solutions:
                complexities = np.array([sol.complexity for sol in self.all_solutions])
                errors = np.array([sol.error for sol in self.all_solutions])
                is_pareto = np.array([
                    sol.complexity in {s.complexity for s in self.pareto_solutions}
                    for sol in self.all_solutions
                ], dtype=int)
                data_dict = {
                    'complexity': complexities,
                    'error': errors,
                    'is_pareto_optimal': is_pareto,
                }
                filepath = output_dir / f"{prefix}complexity_vs_error.csv"
                save_graph_data_csv(data_dict, str(filepath))
                QMessageBox.information(self, "保存完了", f"データを保存しました:\n{filepath}")

            else:
                QMessageBox.information(self, "情報", "保存するデータがありません")

        except Exception as e:
            QMessageBox.critical(self, "保存エラー", f"保存に失敗しました:\n{e}")
