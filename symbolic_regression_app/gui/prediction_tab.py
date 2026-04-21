"""
予測モードタブ
==============
単一値予測、スイープ予測（1D/2D/3D）、リストデータ予測を行う。
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QDoubleSpinBox, QSpinBox, QCheckBox,
    QRadioButton, QButtonGroup,
    QTableWidget, QTableWidgetItem, QScrollArea,
    QMessageBox, QFileDialog, QSplitter, QHeaderView,
    QGridLayout, QSizePolicy, QTextEdit, QAbstractSpinBox,
    QLayout,
)
from PySide6.QtCore import Qt, Signal, QPoint, QRect, QSize
from PySide6.QtGui import QPainter, QPen, QBrush, QColor

from engine.expression import EnhancedExpression
from gui.chart_widgets import ChartWidget
from utils.file_export import (
    get_output_dir, get_timestamp_prefix, save_prediction_csv,
)


class SweepCheckBox(QCheckBox):
    """Windows ネイティブがレ点を上書きするため、白枠＋黒チェックを自前描画する。"""

    def sizeHint(self):
        return QSize(22, 22)

    def minimumSizeHint(self):
        return QSize(22, 22)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        margin = 2
        side = min(self.width(), self.height()) - 2 * margin
        side = max(14, min(int(side), 20))
        x = (self.width() - side) // 2
        y = (self.height() - side) // 2
        box = QRect(x, y, side, side)

        base = QColor(255, 255, 255)
        border = QColor(90, 90, 90)
        if not self.isEnabled():
            base = QColor(245, 245, 245)
            border = QColor(160, 160, 160)

        p.setBrush(QBrush(base))
        p.setPen(QPen(border, 1))
        p.drawRoundedRect(box, 3, 3)

        if self.isChecked():
            ink = QColor(0, 0, 0) if self.isEnabled() else QColor(80, 80, 80)
            p.setPen(
                QPen(ink, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            )
            inset = side * 0.22
            x0, y0 = x + inset, y + side * 0.52
            x1, y1 = x + side * 0.40, y + side * 0.72
            x2, y2 = x + side * 0.78, y + side * 0.30
            p.drawLine(QPoint(int(x0), int(y0)), QPoint(int(x1), int(y1)))
            p.drawLine(QPoint(int(x1), int(y1)), QPoint(int(x2), int(y2)))


class PredictionTab(QWidget):
    """予測モードタブ"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.expression: Optional[EnhancedExpression] = None
        self.var_names: List[str] = []
        self.target_name: str = ""
        self.X_original: Optional[np.ndarray] = None
        self.y_original: Optional[np.ndarray] = None
        self.feature_cols: List[str] = []

        # 変数入力ウィジェットのリスト
        self.var_inputs: List[dict] = []

        self._init_ui()

    def _init_ui(self):
        """UIを初期化"""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)

        # 縦スプリッター（上: 関数表示、下: 操作エリア）
        v_splitter = QSplitter(Qt.Vertical)

        # --- 上段: ステータス＋関数表示 ---
        top_widget = QWidget()
        top_layout = QHBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)

        self.status_label = QLabel("探索が完了するまでお待ちください")
        self.status_label.setStyleSheet("font-size: 14px; color: #666;")
        self.status_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        top_layout.addWidget(self.status_label)

        self.formula_label = QTextEdit()
        self.formula_label.setReadOnly(True)
        self.formula_label.setStyleSheet(
            "QTextEdit { font-family: 'Consolas', monospace; "
            "font-size: 19.5px; font-weight: bold; "
            "padding: 4px; background-color: #FFFFFF; "
            "border: 1px solid #BDBDBD; border-radius: 4px; }"
        )
        self.formula_label.setMinimumHeight(72)
        top_layout.addWidget(self.formula_label, 1)

        v_splitter.addWidget(top_widget)

        # --- 下段: 操作エリア（左右スプリッター） ---
        splitter = QSplitter(Qt.Horizontal)

        # === 左パネル: 入力エリア ===
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 4, 4, 0)

        # 単一値予測
        single_group = QGroupBox("単一値予測")
        single_group.setStyleSheet(
            "QGroupBox { background-color: #FCE4EC; border: 1px solid #F48FB1; "
            "border-radius: 4px; margin-top: 12px; padding-top: 16px; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; "
            "padding: 0 4px; }"
        )
        single_layout = QVBoxLayout(single_group)

        # 変数入力コンテナ（2カラム: 左=変数1～4、右=変数5～8）
        single_cols = QHBoxLayout()
        self.single_col1 = QWidget()
        self.single_col1_layout = QGridLayout(self.single_col1)
        self.single_col1_layout.setSpacing(6)
        self.single_col1_layout.setContentsMargins(0, 0, 0, 0)
        single_cols.addWidget(self.single_col1, 1)

        self.single_col2 = QWidget()
        self.single_col2_layout = QGridLayout(self.single_col2)
        self.single_col2_layout.setSpacing(6)
        self.single_col2_layout.setContentsMargins(0, 0, 0, 0)
        single_cols.addWidget(self.single_col2, 1)
        single_layout.addLayout(single_cols)

        # 予測ボタンと結果
        pred_row = QHBoxLayout()
        self.btn_predict = QPushButton("予測")
        self.btn_predict.setFixedWidth(80)
        self.btn_predict.setStyleSheet(
            "QPushButton { background-color: #2196F3; color: white; "
            "font-weight: bold; padding: 6px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #1976D2; }"
        )
        self.btn_predict.clicked.connect(self._do_single_predict)
        pred_row.addWidget(self.btn_predict)
        self.pred_result_label = QLabel("")
        self.pred_result_label.setStyleSheet(
            "font-size: 17px; font-weight: bold; color: #333; padding: 4px;"
        )
        pred_row.addWidget(self.pred_result_label)
        pred_row.addStretch()
        single_layout.addLayout(pred_row)

        left_layout.addWidget(single_group)

        # スイープ予測
        sweep_group = QGroupBox("スイープ予測")
        sweep_group.setStyleSheet(
            "QGroupBox { background-color: #FCE4EC; border: 1px solid #F48FB1; "
            "border-radius: 4px; margin-top: 8px; padding-top: 8px; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; "
            "padding: 0 4px; }"
        )
        sweep_layout = QVBoxLayout(sweep_group)
        sweep_layout.setSpacing(4)
        sweep_layout.setContentsMargins(10, 2, 10, 6)

        # スイープ変数入力コンテナ（スクロール付き）
        self.sweep_var_container = QWidget()
        self.sweep_var_layout = QGridLayout(self.sweep_var_container)
        self.sweep_var_layout.setHorizontalSpacing(4)
        # 単一値予測の QGridLayout.setSpacing(6) に合わせる（縦方向の行間）
        self.sweep_var_layout.setVerticalSpacing(6)
        self.sweep_var_layout.setContentsMargins(0, 0, 0, 0)
        self.sweep_var_layout.setAlignment(Qt.AlignTop)
        # 変数行を組み立てるまで SetDefault（組み立て完了後に SetFixedSize）
        self.sweep_var_layout.setSizeConstraint(
            QLayout.SizeConstraint.SetDefaultConstraint
        )

        self.sweep_var_container.setStyleSheet("background-color: #FCE4EC;")
        self.sweep_var_container.setMinimumWidth(280)
        # 横はスクロールビューポートいっぱいに広げ、数値列ストレッチで余白を埋める
        self.sweep_var_container.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        self.sweep_scroll = QScrollArea()
        self.sweep_scroll.setWidgetResizable(True)
        self.sweep_scroll.setWidget(self.sweep_var_container)
        # 縦スクロールは出さず、行数に応じた高さで収める（高さは _balance_sweep_list_heights で調整）
        self.sweep_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sweep_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.sweep_scroll.setMinimumHeight(120)
        self.sweep_scroll.setStyleSheet(
            "QScrollArea { border: none; background-color: #FCE4EC; }"
        )
        sweep_layout.addWidget(self.sweep_scroll)

        sweep_btn_row = QHBoxLayout()
        self.btn_sweep = QPushButton("スイープ実行")
        self.btn_sweep.setFixedWidth(120)
        self.btn_sweep.setStyleSheet(
            "QPushButton { background-color: #FF9800; color: white; "
            "font-weight: bold; padding: 6px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #F57C00; }"
        )
        self.btn_sweep.clicked.connect(self._do_sweep_predict)
        sweep_btn_row.addWidget(self.btn_sweep)

        sweep_btn_row.addSpacing(16)
        sweep_btn_row.addWidget(QLabel("配色:"))
        self.cmap_group = QButtonGroup(self)
        self.radio_cmap_blue = QRadioButton("青")
        self.radio_cmap_2color = QRadioButton("赤→青")
        self.radio_cmap_rainbow = QRadioButton("レインボー")
        self.radio_cmap_2color.setChecked(True)
        self.cmap_group.addButton(self.radio_cmap_blue, 0)
        self.cmap_group.addButton(self.radio_cmap_2color, 1)
        self.cmap_group.addButton(self.radio_cmap_rainbow, 2)
        sweep_btn_row.addWidget(self.radio_cmap_blue)
        sweep_btn_row.addWidget(self.radio_cmap_2color)
        sweep_btn_row.addWidget(self.radio_cmap_rainbow)

        sweep_btn_row.addStretch()
        sweep_layout.addLayout(sweep_btn_row)

        left_layout.addWidget(sweep_group)

        # リストデータ予測
        list_group = QGroupBox("リストデータ予測")
        list_group.setStyleSheet(
            "QGroupBox { background-color: #FFFFFF; border: 1px solid #BDBDBD; "
            "border-radius: 4px; margin-top: 8px; padding-top: 8px; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; "
            "padding: 0 4px; }"
        )
        list_layout = QVBoxLayout(list_group)
        list_layout.setSpacing(2)
        list_layout.setContentsMargins(8, 6, 8, 6)

        self.btn_load_list = QPushButton("予測条件ファイルを読み込む...")
        self.btn_load_list.clicked.connect(self._do_list_predict)
        # 左詰めのまま、パネル内で縦方向に中央（上下 stretch 均等）
        self._list_btn_v_wrap = QWidget()
        self._list_btn_v_wrap.setSizePolicy(
            QSizePolicy.Preferred, QSizePolicy.Expanding
        )
        _lv = QVBoxLayout(self._list_btn_v_wrap)
        _lv.setContentsMargins(0, 0, 0, 0)
        _lv.addStretch(1)
        # 以前の真ん中表示は「上下 stretch の間に1行」だった。AlignVCenter を付けると
        # 中央行が縦に伸びてストレッチ比が崩れるため付けない。
        _list_btn_mid = QWidget()
        _list_btn_mid.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        _hl = QHBoxLayout(_list_btn_mid)
        _hl.setContentsMargins(0, 0, 0, 0)
        _hl.addWidget(self.btn_load_list)
        _hl.addStretch(1)
        _lv.addWidget(_list_btn_mid)
        _lv.addStretch(1)
        list_layout.addWidget(self._list_btn_v_wrap, 1)

        self.list_result_label = QLabel("")
        self.list_result_label.setStyleSheet("color: #333; font-size: 13px;")
        self.list_result_label.setWordWrap(True)
        # スイープ欄を広げた分はここから相殺（_balance_sweep_list_heights で更新）
        self._list_result_label_max_h = 100
        # リスト側の上下余白を詰めて得た分をスイープに回す（ピクセル目安）
        self._list_compact_bonus_px = 36
        self.list_result_label.setMaximumHeight(self._list_result_label_max_h)
        self.list_result_label.setMinimumHeight(0)
        self.list_result_label.setSizePolicy(
            QSizePolicy.Preferred, QSizePolicy.Minimum
        )
        list_layout.addWidget(self.list_result_label)

        left_layout.addWidget(list_group)

        # 保存ボタン
        save_row = QHBoxLayout()
        self.btn_save_pred = QPushButton("CSV保存")
        self.btn_save_pred.setStyleSheet(
            "QPushButton { background-color: #FFFFFF; border: 1px solid #BDBDBD; "
            "border-radius: 4px; padding: 6px 12px; }"
            "QPushButton:hover { background-color: #F5F5F5; }"
            "QPushButton:pressed { background-color: #E0E0E0; }"
        )
        self.btn_save_pred.clicked.connect(self._save_prediction)
        save_row.addWidget(self.btn_save_pred)

        self.btn_save_graph_img = QPushButton("画像保存")
        self.btn_save_graph_img.setStyleSheet(
            "QPushButton { background-color: #FFFFFF; border: 1px solid #BDBDBD; "
            "border-radius: 4px; padding: 6px 12px; }"
            "QPushButton:hover { background-color: #F5F5F5; }"
            "QPushButton:pressed { background-color: #E0E0E0; }"
        )
        self.btn_save_graph_img.clicked.connect(self._save_graph_image)
        save_row.addWidget(self.btn_save_graph_img)
        save_row.addStretch()
        left_layout.addLayout(save_row)

        left_layout.addStretch()
        splitter.addWidget(left_panel)

        # === 右パネル: グラフ ===
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 0, 0)
        self.chart = ChartWidget()
        right_layout.addWidget(self.chart)
        splitter.addWidget(right_panel)

        splitter.setSizes([400, 600])
        v_splitter.addWidget(splitter)

        # 上段(関数表示)と下段(操作エリア)の初期比率 = 1:4
        v_splitter.setSizes([100, 400])
        main_layout.addWidget(v_splitter)

        # 最後のリスト予測結果を保持
        self._last_list_data = None
        self._last_list_pred = None
        self._last_list_cols = None

    def _balance_sweep_list_heights(self, n_vars: int) -> None:
        """スイープ欄の高さを行数に合わせ、リスト予測欄の高さとトレードオフする。"""
        # 以前のスイープ用スクロール領域の既定高さ（レイアウト調整の基準）
        old_sweep_scroll_h = 160
        bonus = self._list_compact_bonus_px
        if n_vars <= 0:
            self.sweep_var_layout.setSizeConstraint(
                QLayout.SizeConstraint.SetDefaultConstraint
            )
            self.sweep_var_container.setMinimumHeight(0)
            self.sweep_var_container.setMaximumHeight(16777215)
            self.sweep_scroll.setFixedHeight(120)
            self.list_result_label.setMaximumHeight(self._list_result_label_max_h)
            return

        self.sweep_var_layout.activate()
        self.sweep_var_container.adjustSize()
        hinted = max(
            self.sweep_var_layout.sizeHint().height(),
            self.sweep_var_layout.minimumSize().height(),
        )
        # 行数ベースの下限（sizeHint が小さく出る場合の重なり防止）
        per_row = 40
        by_rows = (n_vars + 1) * per_row + 6
        inner_h = max(by_rows, int(hinted) + 4)
        inner_h = min(inner_h, 560)
        # 縦だけ内容高に固定（横はビューポートに追従）→ 余白でグリッドが縦伸びしない
        self.sweep_var_container.setMinimumHeight(inner_h)
        self.sweep_var_container.setMaximumHeight(inner_h)

        # 内側グリッド高 + 枠分 + リスト側で詰めた分をスイープに回す
        sweep_h = min(inner_h + 6 + bonus, 640)
        self.sweep_scroll.setFixedHeight(sweep_h)

        delta = sweep_h - old_sweep_scroll_h
        new_max = max(32, self._list_result_label_max_h - delta)
        self.list_result_label.setMaximumHeight(int(new_max))

    # ================================================================
    # 式と変数の設定
    # ================================================================
    def set_expression(self, expression: EnhancedExpression):
        """予測に使用する式を設定"""
        self.expression = expression

    def set_data_info(self, var_names: List[str], target_name: str,
                      X: np.ndarray, y: np.ndarray,
                      feature_cols: List[str]):
        """データ情報を設定し、入力フィールドを構築"""
        self.var_names = var_names
        self.target_name = target_name
        self.X_original = X
        self.y_original = y
        self.feature_cols = feature_cols
        self._build_variable_inputs()

    def update_expression(self, expression: EnhancedExpression):
        """式を更新"""
        self.expression = expression
        if expression is not None:
            self.status_label.setText("予測可能")
            self.status_label.setStyleSheet("font-size: 14px; color: #4CAF50;")
            try:
                # var_names が空の場合は None を渡してデフォルト名を使用させる
                names = self.var_names if self.var_names else None
                formula_str = expression.to_string(names)
                display_names = self.var_names if self.var_names else ['x']
                self.formula_label.setPlainText(
                    f"f({', '.join(display_names)}) = {formula_str}"
                )
            except Exception:
                self.formula_label.setPlainText("（式の表示に失敗）")
        else:
            self.status_label.setText("式が未選択")
            self.status_label.setStyleSheet("font-size: 14px; color: #666;")

    def _build_variable_inputs(self):
        """変数入力フィールドを構築"""
        # 既存のウィジェットをクリア
        self.var_inputs = []
        for layout in [self.single_col1_layout, self.single_col2_layout]:
            while layout.count():
                child = layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()
        while self.sweep_var_layout.count():
            child = self.sweep_var_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        for c in range(6):
            self.sweep_var_layout.setColumnStretch(c, 0)

        self.sweep_var_layout.setSizeConstraint(
            QLayout.SizeConstraint.SetDefaultConstraint
        )

        if self.X_original is None or len(self.var_names) == 0:
            self._balance_sweep_list_heights(0)
            return

        # ヘッダー行（「変数」「スイープ」は非表示＝空ラベルで列だけ確保）
        headers = ['', '', '値', '最小値', '最大値', 'ステップ数']
        for j, h in enumerate(headers):
            lbl = QLabel(h)
            if h:
                lbl.setStyleSheet("font-weight: bold;")
            lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            lbl.setContentsMargins(0, 0, 0, 0)
            lbl.setFixedHeight(22)
            self.sweep_var_layout.addWidget(lbl, 0, j)

        sweep_spin_style = (
            "QDoubleSpinBox { padding-left: 3px; padding-right: 3px; "
            "background-color: #FFFFFF; border: 1px solid #BDBDBD; "
            "border-radius: 3px; color: #212121; }"
            "QDoubleSpinBox:disabled { background-color: #FFFFFF; "
            "color: #9E9E9E; border: 1px solid #E0E0E0; }"
        )
        sweep_step_style = (
            "QSpinBox { padding-left: 3px; padding-right: 3px; "
            "background-color: #FFFFFF; border: 1px solid #BDBDBD; "
            "border-radius: 3px; color: #212121; }"
            "QSpinBox:disabled { background-color: #FFFFFF; "
            "color: #9E9E9E; border: 1px solid #E0E0E0; }"
        )
        # 値・最小・最大はこれより狭くならない程度の下限（あとは列 stretch でパネル幅に追従）
        sweep_num_spin_min_w = 92

        for i, name in enumerate(self.var_names):
            col_data = self.X_original[:, i]
            median_val = round(float(np.median(col_data)), 3)
            min_val = round(float(np.min(col_data)), 3)
            max_val = round(float(np.max(col_data)), 3)

            # --- 単一値予測用（2カラム: 変数1-4=左、変数5-8=右） ---
            if i < 4:
                target_layout = self.single_col1_layout
                row = i
            else:
                target_layout = self.single_col2_layout
                row = i - 4
            target_layout.addWidget(QLabel(f"{name}:"), row, 0)
            spin = QDoubleSpinBox()
            spin.setRange(-1e15, 1e15)
            spin.setDecimals(6)
            spin.setValue(median_val)
            spin.setMinimumWidth(120)
            spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            target_layout.addWidget(spin, row, 1)

            # --- スイープ予測用 ---
            self.sweep_var_layout.addWidget(QLabel(name), i + 1, 0)

            chk = SweepCheckBox()
            self.sweep_var_layout.addWidget(chk, i + 1, 1)

            val_spin = QDoubleSpinBox()
            val_spin.setRange(-1e15, 1e15)
            val_spin.setDecimals(3)
            val_spin.setValue(median_val)
            val_spin.setMinimumWidth(sweep_num_spin_min_w)
            val_spin.setStyleSheet(sweep_spin_style)
            val_spin.setSizePolicy(
                QSizePolicy.MinimumExpanding, QSizePolicy.Preferred
            )
            val_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            self.sweep_var_layout.addWidget(val_spin, i + 1, 2)

            min_spin = QDoubleSpinBox()
            min_spin.setRange(-1e15, 1e15)
            min_spin.setDecimals(3)
            min_spin.setValue(min_val)
            min_spin.setMinimumWidth(sweep_num_spin_min_w)
            min_spin.setStyleSheet(sweep_spin_style)
            min_spin.setSizePolicy(
                QSizePolicy.MinimumExpanding, QSizePolicy.Preferred
            )
            min_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            self.sweep_var_layout.addWidget(min_spin, i + 1, 3)

            max_spin = QDoubleSpinBox()
            max_spin.setRange(-1e15, 1e15)
            max_spin.setDecimals(3)
            max_spin.setValue(max_val)
            max_spin.setMinimumWidth(sweep_num_spin_min_w)
            max_spin.setStyleSheet(sweep_spin_style)
            max_spin.setSizePolicy(
                QSizePolicy.MinimumExpanding, QSizePolicy.Preferred
            )
            max_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            self.sweep_var_layout.addWidget(max_spin, i + 1, 4)

            step_spin = QSpinBox()
            step_spin.setRange(2, 100)
            step_spin.setValue(20)
            step_spin.setFixedWidth(56)
            step_spin.setStyleSheet(sweep_step_style)
            step_spin.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
            step_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            self.sweep_var_layout.addWidget(step_spin, i + 1, 5)

            # チェック時のUI連動
            chk.toggled.connect(
                lambda checked, ms=min_spin, xs=max_spin, ss=step_spin:
                (ms.setEnabled(checked), xs.setEnabled(checked),
                 ss.setEnabled(checked))
            )
            min_spin.setEnabled(False)
            max_spin.setEnabled(False)
            step_spin.setEnabled(False)

            self.var_inputs.append({
                'name': name,
                'single_spin': spin,
                'sweep_check': chk,
                'sweep_val': val_spin,
                'sweep_min': min_spin,
                'sweep_max': max_spin,
                'sweep_steps': step_spin,
            })

        # SetFixedSize だとグリッド全体の幅が内容幅に固定され右に余白が残る
        self.sweep_var_layout.setSizeConstraint(
            QLayout.SizeConstraint.SetMinimumSize
        )
        self.sweep_var_layout.setColumnStretch(2, 1)
        self.sweep_var_layout.setColumnStretch(3, 1)
        self.sweep_var_layout.setColumnStretch(4, 1)

        self._balance_sweep_list_heights(len(self.var_names))

    # ================================================================
    # 単一値予測
    # ================================================================
    def _do_single_predict(self):
        """単一値予測を実行"""
        if self.expression is None:
            QMessageBox.warning(self, "エラー",
                               "予測に使用する式が選択されていません")
            return

        try:
            values = []
            for vi in self.var_inputs:
                values.append(vi['single_spin'].value())

            X_input = np.array([values])
            result = self.expression.predict(X_input)

            self.pred_result_label.setText(
                f"{self.target_name} = {result[0]:.6f}"
            )
        except Exception as e:
            QMessageBox.critical(self, "予測エラー", f"予測に失敗しました:\n{e}")

    # ================================================================
    # スイープ予測
    # ================================================================
    def _do_sweep_predict(self):
        """スイープ予測を実行"""
        if self.expression is None:
            QMessageBox.warning(self, "エラー",
                               "予測に使用する式が選択されていません")
            return

        # スイープ変数を特定
        sweep_vars = []
        for i, vi in enumerate(self.var_inputs):
            if vi['sweep_check'].isChecked():
                sweep_vars.append(i)

        if len(sweep_vars) == 0:
            QMessageBox.information(self, "情報",
                                   "スイープする変数にチェックを入れてください")
            return

        if len(sweep_vars) > 3:
            QMessageBox.warning(self, "エラー",
                               "スイープ変数は最大3つまでです")
            return

        try:
            if len(sweep_vars) == 1:
                self._sweep_1d(sweep_vars[0])
            elif len(sweep_vars) == 2:
                self._sweep_2d(sweep_vars[0], sweep_vars[1])
            elif len(sweep_vars) == 3:
                self._sweep_3d(sweep_vars[0], sweep_vars[1], sweep_vars[2])
        except Exception as e:
            QMessageBox.critical(self, "スイープエラー",
                               f"スイープ予測に失敗しました:\n{e}")

    def _get_base_values(self) -> List[float]:
        """スイープ時の固定値を取得"""
        return [vi['sweep_val'].value() for vi in self.var_inputs]

    def _get_selected_cmap_name(self) -> str:
        """選択中のカラーマップ名を返す"""
        cid = self.cmap_group.checkedId()
        if cid == 0:
            return 'blue'
        elif cid == 2:
            return 'rainbow'
        else:
            return 'red_blue'

    def _sweep_1d(self, var_idx: int):
        """1変数スイープ"""
        vi = self.var_inputs[var_idx]
        x_min = vi['sweep_min'].value()
        x_max = vi['sweep_max'].value()
        steps = vi['sweep_steps'].value()
        x_vals = np.linspace(x_min, x_max, steps)

        base_vals = self._get_base_values()
        n_vars = len(self.var_inputs)
        X_sweep = np.tile(base_vals, (steps, 1))
        X_sweep[:, var_idx] = x_vals

        y_pred = self.expression.predict(X_sweep)

        self.chart.plot_sweep_1d(
            x_vals, y_pred,
            x_label=vi['name'],
            y_label=f'{self.target_name}（予測値）',
        )

    def _sweep_2d(self, var_idx1: int, var_idx2: int):
        """2変数スイープ（ヒートマップ）"""
        vi1 = self.var_inputs[var_idx1]
        vi2 = self.var_inputs[var_idx2]

        x_vals = np.linspace(vi1['sweep_min'].value(),
                             vi1['sweep_max'].value(),
                             vi1['sweep_steps'].value())
        y_vals = np.linspace(vi2['sweep_min'].value(),
                             vi2['sweep_max'].value(),
                             vi2['sweep_steps'].value())

        base_vals = self._get_base_values()
        n_vars = len(self.var_inputs)

        z_grid = np.zeros((len(y_vals), len(x_vals)))
        for i, yv in enumerate(y_vals):
            for j, xv in enumerate(x_vals):
                vals = base_vals.copy()
                vals[var_idx1] = xv
                vals[var_idx2] = yv
                X_point = np.array([vals])
                z_grid[i, j] = self.expression.predict(X_point)[0]

        self.chart.plot_sweep_2d(
            x_vals, y_vals, z_grid,
            x_label=vi1['name'],
            y_label=vi2['name'],
            cmap_name=self._get_selected_cmap_name(),
        )

    def _sweep_3d(self, var_idx1: int, var_idx2: int, var_idx3: int):
        """3変数スイープ（3D）"""
        vi1 = self.var_inputs[var_idx1]
        vi2 = self.var_inputs[var_idx2]
        vi3 = self.var_inputs[var_idx3]

        # 3Dではステップ数を最大10に制限
        steps1 = min(vi1['sweep_steps'].value(), 10)
        steps2 = min(vi2['sweep_steps'].value(), 10)
        steps3 = min(vi3['sweep_steps'].value(), 10)

        x1 = np.linspace(vi1['sweep_min'].value(),
                         vi1['sweep_max'].value(), steps1)
        x2 = np.linspace(vi2['sweep_min'].value(),
                         vi2['sweep_max'].value(), steps2)
        x3 = np.linspace(vi3['sweep_min'].value(),
                         vi3['sweep_max'].value(), steps3)

        base_vals = self._get_base_values()

        all_x, all_y, all_z, all_results = [], [], [], []
        for v1 in x1:
            for v2 in x2:
                for v3 in x3:
                    vals = base_vals.copy()
                    vals[var_idx1] = v1
                    vals[var_idx2] = v2
                    vals[var_idx3] = v3
                    X_point = np.array([vals])
                    pred = self.expression.predict(X_point)[0]
                    all_x.append(v1)
                    all_y.append(v2)
                    all_z.append(v3)
                    all_results.append(pred)

        self.chart.plot_sweep_3d(
            np.array(all_x), np.array(all_y), np.array(all_z),
            np.array(all_results),
            x_label=vi1['name'],
            y_label=vi2['name'],
            z_label=vi3['name'],
            cmap_name=self._get_selected_cmap_name(),
        )

    # ================================================================
    # リストデータ予測
    # ================================================================
    def _do_list_predict(self):
        """リストデータ予測を実行"""
        if self.expression is None:
            QMessageBox.warning(self, "エラー",
                               "予測に使用する式が選択されていません")
            return

        filepath, _ = QFileDialog.getOpenFileName(
            self, "予測条件ファイルを選択",
            "",
            "データファイル (*.csv *.xlsx *.xls);;CSV (*.csv);;Excel (*.xlsx *.xls)"
        )
        if not filepath:
            return

        try:
            from utils.data_loader import DataLoader

            df, error = DataLoader.load_file(filepath)
            if error:
                QMessageBox.warning(self, "読み込みエラー", error)
                return

            # 特徴量列を確認
            cols_to_use = []
            for fc in self.feature_cols:
                if fc in df.columns:
                    cols_to_use.append(fc)
                else:
                    QMessageBox.warning(
                        self, "列不一致",
                        f"予測条件ファイルに列 '{fc}' が見つかりません"
                    )
                    return

            X_pred = df[cols_to_use].values.astype(float)

            # NaN チェック
            if np.any(np.isnan(X_pred)):
                QMessageBox.warning(self, "データエラー",
                                   "予測データに欠損値が含まれています")
                return

            predictions = self.expression.predict(X_pred)

            # 結果を保持
            self._last_list_data = X_pred
            self._last_list_pred = predictions
            self._last_list_cols = cols_to_use

            self.list_result_label.setText(
                f"{len(predictions)}件の予測完了 "
                f"(平均: {np.mean(predictions):.4f}, "
                f"範囲: {np.min(predictions):.4f} ~ {np.max(predictions):.4f})"
            )

            # 自動保存
            output_dir = get_output_dir()
            prefix = get_timestamp_prefix()
            save_path = output_dir / f"{prefix}list_prediction.csv"
            save_prediction_csv(
                X_pred, cols_to_use, predictions,
                f"{self.target_name}_predicted", str(save_path)
            )

            QMessageBox.information(
                self, "予測完了",
                f"{len(predictions)}件の予測結果を保存しました:\n{save_path}"
            )

        except Exception as e:
            QMessageBox.critical(self, "予測エラー",
                               f"リストデータ予測に失敗しました:\n{e}")

    # ================================================================
    # 保存機能
    # ================================================================
    def _save_prediction(self):
        """予測結果をCSV保存"""
        if self._last_list_data is None:
            QMessageBox.information(self, "情報",
                                   "保存するリスト予測結果がありません")
            return

        output_dir = get_output_dir()
        prefix = get_timestamp_prefix()
        save_path = output_dir / f"{prefix}prediction.csv"

        try:
            save_prediction_csv(
                self._last_list_data, self._last_list_cols,
                self._last_list_pred,
                f"{self.target_name}_predicted", str(save_path)
            )
            QMessageBox.information(self, "保存完了",
                                   f"予測結果を保存しました:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "保存エラー", f"保存に失敗しました:\n{e}")

    def _save_graph_image(self):
        """グラフ画像をPNG保存"""
        output_dir = get_output_dir()
        prefix = get_timestamp_prefix()
        save_path = output_dir / f"{prefix}prediction_graph.png"

        try:
            self.chart.canvas.fig.savefig(str(save_path), dpi=150,
                                           bbox_inches='tight')
            QMessageBox.information(self, "保存完了",
                                   f"グラフ画像を保存しました:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "保存エラー", f"保存に失敗しました:\n{e}")
