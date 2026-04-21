"""
メインウィンドウ
================
4つのタブを統合するメインウィンドウ。
"""

import sys
from PySide6.QtWidgets import (
    QMainWindow, QTabWidget, QStatusBar, QMessageBox,
)
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QFont

from gui.data_setup_tab import DataSetupTab
from gui.search_tab import SearchTab
from gui.prediction_tab import PredictionTab
from gui.help_dialogs import HelpTab


class MainWindow(QMainWindow):
    """メインウィンドウ"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SageFormula - 関数探索ツール")
        self.setMinimumSize(1200, 800)
        self.resize(1200, 800)

        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        """UIを初期化"""
        # タブウィジェット
        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.North)
        self.tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #ddd;
                border-radius: 4px;
            }
            QTabBar::tab {
                padding: 8px 20px;
                font-size: 16px;
                min-width: 150px;
            }
            QTabBar::tab:selected {
                font-weight: bold;
                border-bottom: 3px solid #2196F3;
            }
        """)

        # 各タブの作成
        self.data_setup_tab = DataSetupTab()
        self.search_tab = SearchTab()
        self.prediction_tab = PredictionTab()
        self.help_tab = HelpTab()

        self.tabs.addTab(self.data_setup_tab, "1. データと設定")
        self.tabs.addTab(self.search_tab, "2. 探索の実行")
        self.tabs.addTab(self.prediction_tab, "3. 予測モード")
        self.tabs.addTab(self.help_tab, "使い方")

        self.setCentralWidget(self.tabs)

        # ステータスバー
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("ファイルを読み込んで探索を開始してください")

    def _connect_signals(self):
        """シグナルを接続"""
        # タブ切り替え時のデータ受け渡し
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # 探索タブの式選択シグナル → 予測タブへ
        self.search_tab.expression_selected.connect(
            self.prediction_tab.update_expression
        )

        # データ設定タブの探索実行ボタン → 探索開始
        self.data_setup_tab.search_requested.connect(
            self._on_search_requested
        )

    @Slot(int)
    def _on_tab_changed(self, index):
        """タブ切り替え時の処理"""
        if index == 1:  # 探索タブに切り替え
            self._prepare_search_data()
        elif index == 2:  # 予測タブに切り替え
            self._prepare_prediction_data()

    def _prepare_search_data(self):
        """探索タブ用にデータを準備（静かなモード：警告ダイアログなし）"""
        try:
            result = self.data_setup_tab.get_data_silent()

            if result is None:
                self.status_bar.showMessage("データを読み込んでください")
                return

            X, y, var_names, target_name, feature_cols = result

            if X is not None and y is not None:
                self.search_tab.set_data(X, y, var_names, target_name)
                self.status_bar.showMessage(
                    f"データ準備完了: {X.shape[0]}行 × {X.shape[1]}変数"
                )
        except Exception:
            # データ未読み込みや不正な状態でのタブ切り替えは無視
            pass

    def _prepare_prediction_data(self):
        """予測タブ用にデータを準備"""
        try:
            result = self.data_setup_tab.get_data_silent()

            if result is None:
                return

            X, y, var_names, target_name, feature_cols = result

            if X is not None and y is not None:
                self.prediction_tab.set_data_info(
                    var_names, target_name, X, y, feature_cols
                )

                # 探索タブで選択された式を渡す
                if self.search_tab.selected_expression is not None:
                    self.prediction_tab.update_expression(
                        self.search_tab.selected_expression
                    )
        except Exception:
            pass

        # 探索が中断中 or 完了していない場合のメッセージ
        if (self.search_tab.engine is not None and
                self.search_tab.engine.is_running and
                not self.search_tab.engine.is_paused):
            self.status_bar.showMessage(
                "探索が実行中です。中断してから予測モードをご利用ください。"
            )

    @Slot()
    def _on_search_requested(self):
        """データ設定タブの探索実行ボタンが押された時の処理"""
        try:
            # 1. データ取得（設定タブから直接、警告ダイアログ付き）
            result = self.data_setup_tab.get_data()
            X, y, var_names, target_name, feature_cols, error = result
            if error:
                QMessageBox.warning(self, "データエラー",
                                   f"データの準備が完了していません:\n{error}")
                return
            if X is None or y is None:
                QMessageBox.warning(self, "エラー",
                                   "データが設定されていません。")
                return

            # 2. 設定取得
            config = self.data_setup_tab.get_search_config()
            if config is None:
                return

            # 3. 探索タブに切り替え
            self.tabs.setCurrentIndex(1)

            self.status_bar.showMessage(
                f"データ準備完了: {X.shape[0]}行 × {X.shape[1]}変数 — 探索開始"
            )

            # 4. データと設定を直接渡して探索を開始
            self.search_tab.start_with_config(
                X, y, var_names, target_name, config
            )

        except Exception as e:
            QMessageBox.critical(self, "エラー",
                                f"探索の開始に失敗しました:\n{e}")

    def closeEvent(self, event):
        """ウィンドウ閉じる時の処理"""
        # 探索中なら停止
        if (self.search_tab.engine is not None and
                self.search_tab.engine.is_running):
            reply = QMessageBox.question(
                self, "確認",
                "探索が実行中です。終了しますか？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return

            self.search_tab.engine.stop()
            if self.search_tab.worker is not None:
                self.search_tab.worker.wait(3000)

        event.accept()
