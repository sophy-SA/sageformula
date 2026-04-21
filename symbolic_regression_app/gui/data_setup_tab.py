"""
データの準備と設定タブ
=====================
入力データの読み込み、学習項目の設定、探索アルゴリズムの設定を行うタブ。
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox,
    QCheckBox, QRadioButton, QButtonGroup, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox, QScrollArea,
    QSizePolicy, QHeaderView, QGridLayout, QAbstractSpinBox,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent

from utils.data_loader import DataLoader, AnomalyHandling, OutlierHandling
from engine.expression import (
    FUNC_GROUP_BASIC, FUNC_GROUP_TRIG,
    FUNC_GROUP_EXP, FUNC_GROUP_HYPERBOLIC, FUNC_GROUP_NORMAL,
)
from engine.optimizer import SearchConfig, ErrorMetric


class DataSetupTab(QWidget):
    """データの準備と設定タブ"""

    # GUI上の「変数名」欄に反映する最大長（ラベルが長い場合は先頭から打ち切り）
    MAX_VAR_NAME_LEN = 8

    def _apply_plus_minus_spin_style(
        self,
        spin: QAbstractSpinBox,
        *,
        button_width: int = 26,
        button_font_size: int = 16,
        fixed_height: int = 34,
    ) -> None:
        """
        スピンボックスの増減ボタンを「+ / -」で見やすくし、クリックしやすくする。
        """
        spin.setButtonSymbols(QAbstractSpinBox.PlusMinus)
        spin.setFixedHeight(fixed_height)
        # ボタン領域の幅を広げて、見た目とクリック可能領域を確保する
        spin.setStyleSheet(
            f"""
            QAbstractSpinBox::up-button,
            QAbstractSpinBox::down-button {{
                width: {button_width}px;
                height: {fixed_height}px;
            }}

            /* 横並び（左=+、右=-）にする */
            QAbstractSpinBox::up-button {{
                subcontrol-origin: border;
                subcontrol-position: left center;
            }}
            QAbstractSpinBox::down-button {{
                subcontrol-origin: border;
                subcontrol-position: right center;
            }}

            QAbstractSpinBox::up-button:enabled,
            QAbstractSpinBox::down-button:enabled {{
                font-size: {button_font_size}px;
                color: #000;
                padding: 0;
            }}
            """
        )

    def _style_plus_minus_button(
        self,
        btn: QPushButton,
        *,
        button_font_size: int = 18,
        fixed_size: int = 34,
    ) -> None:
        """探索変数の追加/削除ボタンを見やすくする。"""
        btn.setFixedSize(fixed_size, fixed_size)
        btn.setStyleSheet(
            f"""
            QPushButton {{
                font-size: {button_font_size}px;
                font-weight: bold;
                padding: 0;
                border-radius: 6px;
                margin: 0;
            }}
            QPushButton:hover {{
                background-color: #e8e8e8;
            }}
            QPushButton:pressed {{
                background-color: #ddd;
            }}
            """
        )

    def _wrap_spinbox_with_external_plus_minus(
        self,
        spin: QAbstractSpinBox,
        *,
        button_font_size: int = 18,
        fixed_button_size: int = 34,
        spacing: int = 0,
    ) -> tuple[QWidget, QPushButton, QPushButton]:
        """QSpinBox 内蔵の +/- を使わず、右側に外付けで表示順を制御する。"""
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        # グリッドセル内で横に伸びないようにする（数値欄と +/- の間に空きが出るのを防ぐ）
        spin.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Fixed,
        )

        container = QWidget()
        container.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(spacing)

        layout.addWidget(spin)

        btn_plus = QPushButton("+")
        btn_minus = QPushButton("-")
        self._style_plus_minus_button(
            btn_plus,
            button_font_size=button_font_size,
            fixed_size=fixed_button_size,
        )
        self._style_plus_minus_button(
            btn_minus,
            button_font_size=button_font_size,
            fixed_size=fixed_button_size,
        )

        btn_plus.clicked.connect(spin.stepUp)
        btn_minus.clicked.connect(spin.stepDown)

        layout.addWidget(btn_plus)
        layout.addWidget(btn_minus)
        layout.addStretch(1)

        return container, btn_plus, btn_minus

    # データ読み込み完了シグナル
    data_loaded = Signal(
        object, object, list, str
    )  # X, y, var_names, target_name
    # 探索実行要求シグナル（メインウィンドウが受け取る）
    search_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df: Optional[pd.DataFrame] = None
        self.X: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.var_name_widgets: List[Dict] = []

        self.setAcceptDrops(True)
        self._init_ui()

    def _init_ui(self):
        """UIを初期化"""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)

        # スクロールエリア内にコンテンツを配置
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setSpacing(10)

        # === 入力データセクション（2カラム） ===
        data_group = QGroupBox("入力データ")
        data_group.setStyleSheet(
            "QGroupBox { background-color: #FFFFFF; "
            "border: 1px solid #BDBDBD; "
            "border-radius: 4px; margin-top: 12px; "
            "padding-top: 16px; } "
            "QGroupBox::title { subcontrol-origin: margin; "
            "left: 8px; padding: 0 4px; }"
        )
        data_top_layout = QHBoxLayout(data_group)
        data_top_layout.setSpacing(12)

        # --- 左カラム: ファイル選択・異常値処理 ---
        left_col = QVBoxLayout()

        # ファイル選択行
        file_row = QHBoxLayout()
        self.file_path_label = QLabel("ファイル未選択")
        self.file_path_label.setStyleSheet("color: #666; padding: 4px;")
        self._file_display_name = ""  # 省略前のファイル名を保持
        btn_browse = QPushButton("ファイル参照...")
        btn_browse.setFixedWidth(120)
        btn_browse.clicked.connect(self._browse_file)
        file_row.addWidget(self.file_path_label, 1)
        file_row.addWidget(btn_browse)
        left_col.addLayout(file_row)

        # ドラッグ＆ドロップ案内
        self.drop_label = QLabel(
            "CSV/Excelファイルをドラッグ＆ドロップ"
        )
        self.drop_label.setAlignment(Qt.AlignCenter)
        self.drop_label.setStyleSheet(
            "border: 2px dashed #aaa; border-radius: 8px; "
            "padding: 12px; color: #888; font-size: 12px;"
        )
        self.drop_label.setMinimumHeight(40)
        left_col.addWidget(self.drop_label)

        # データ概要
        self.data_info_label = QLabel("")
        self.data_info_label.setStyleSheet("color: #333; font-size: 13px;")
        left_col.addWidget(self.data_info_label)

        # 異常値処理（2行に分けて配置）
        anomaly_row = QHBoxLayout()
        anomaly_row.addWidget(QLabel("空白・異常値:"))
        self.anomaly_combo = QComboBox()
        for ah in AnomalyHandling:
            self.anomaly_combo.addItem(ah.value, ah)
        self.anomaly_combo.setFixedWidth(80)
        self.anomaly_combo.currentIndexChanged.connect(
            self._on_anomaly_combo_changed
        )
        anomaly_row.addWidget(self.anomaly_combo)

        self.anomaly_clip_spin = QDoubleSpinBox()
        self.anomaly_clip_spin.setRange(-1e15, 1e15)
        self.anomaly_clip_spin.setDecimals(4)
        self.anomaly_clip_spin.setValue(0.0)
        self.anomaly_clip_spin.setFixedWidth(110)
        # 入力データパネル側は増減ボタンを表示しない（入力は手入力で行う）
        self.anomaly_clip_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.anomaly_clip_spin.setEnabled(False)
        self.anomaly_clip_spin.setToolTip("欠損値・非数値をこの値に置換します")
        anomaly_row.addWidget(self.anomaly_clip_spin)
        anomaly_row.addStretch()
        left_col.addLayout(anomaly_row)

        outlier_row = QHBoxLayout()
        outlier_row.addWidget(QLabel("外れ値:"))
        self.outlier_combo = QComboBox()
        for oh in OutlierHandling:
            self.outlier_combo.addItem(oh.value, oh)
        self.outlier_combo.setFixedWidth(80)
        self.outlier_combo.currentIndexChanged.connect(
            self._on_outlier_combo_changed
        )
        outlier_row.addWidget(self.outlier_combo)

        lbl_lower = QLabel("下限:")
        self.outlier_lower_spin = QDoubleSpinBox()
        self.outlier_lower_spin.setRange(-1e15, 1e15)
        self.outlier_lower_spin.setDecimals(4)
        self.outlier_lower_spin.setValue(-100.0)
        self.outlier_lower_spin.setFixedWidth(110)
        # 入力データパネル側は増減ボタンを表示しない
        self.outlier_lower_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.outlier_lower_spin.setEnabled(False)
        self.outlier_lower_spin.setToolTip("外れ値の下側クリップ値")

        lbl_upper = QLabel("上限:")
        self.outlier_upper_spin = QDoubleSpinBox()
        self.outlier_upper_spin.setRange(-1e15, 1e15)
        self.outlier_upper_spin.setDecimals(4)
        self.outlier_upper_spin.setValue(100.0)
        self.outlier_upper_spin.setFixedWidth(110)
        # 入力データパネル側は増減ボタンを表示しない
        self.outlier_upper_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.outlier_upper_spin.setEnabled(False)
        self.outlier_upper_spin.setToolTip("外れ値の上側クリップ値")

        self._outlier_lower_label = lbl_lower
        self._outlier_upper_label = lbl_upper

        outlier_row.addWidget(lbl_lower)
        outlier_row.addWidget(self.outlier_lower_spin)
        outlier_row.addWidget(lbl_upper)
        outlier_row.addWidget(self.outlier_upper_spin)
        outlier_row.addStretch()
        left_col.addLayout(outlier_row)

        left_col.addStretch()

        # 左カラムをウィジェットで包んでストレッチ係数を設定
        left_container = QWidget()
        left_container.setLayout(left_col)
        data_top_layout.addWidget(left_container, 1)

        # --- 右カラム: データプレビューテーブル ---
        self.preview_table = QTableWidget()
        self.preview_table.setMinimumHeight(120)
        self.preview_table.setAlternatingRowColors(True)
        data_top_layout.addWidget(self.preview_table, 1)

        content_layout.addWidget(data_group)

        # === 学習項目の設定（4カラム・3行固定） ===
        target_group = QGroupBox("学習項目の設定")
        target_group.setStyleSheet(
            "QGroupBox { background-color: #E3F2FD; "
            "border: 1px solid #90CAF9; "
            "border-radius: 4px; margin-top: 12px; "
            "padding-top: 16px; } "
            "QGroupBox::title { subcontrol-origin: margin; "
            "left: 8px; padding: 0 4px; }"
        )
        target_top_layout = QHBoxLayout(target_group)
        target_top_layout.setSpacing(12)

        # --- カラム1: ターゲット値・探索変数 ---
        col1 = QVBoxLayout()
        col1.setSpacing(6)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("ターゲット値:"))
        self.target_combo = QComboBox()
        self.target_combo.setMinimumWidth(120)
        target_row.addWidget(self.target_combo)
        col1.addLayout(target_row)

        var_header = QHBoxLayout()
        var_header.addWidget(QLabel("探索変数:"))
        self.btn_add_var = QPushButton("+")
        self.btn_add_var.setFixedWidth(28)
        self.btn_add_var.setToolTip("変数を追加")
        self.btn_add_var.clicked.connect(self._add_variable_row)
        self.btn_remove_var = QPushButton("-")
        self.btn_remove_var.setFixedWidth(28)
        self.btn_remove_var.setToolTip("変数を削除")
        self.btn_remove_var.clicked.connect(self._remove_variable_row)
        # 追加/削除ボタンも、+/- が分かるように見やすくする
        self._style_plus_minus_button(self.btn_add_var)
        self._style_plus_minus_button(self.btn_remove_var)
        self.var_count_label = QLabel("(0/8)")
        var_header.addWidget(self.btn_add_var)
        var_header.addWidget(self.btn_remove_var)
        var_header.addWidget(self.var_count_label)
        col1.addLayout(var_header)
        col1.addStretch()
        target_top_layout.addLayout(col1)

        # 区切り線
        sep1 = QWidget()
        sep1.setFixedWidth(1)
        sep1.setStyleSheet("background-color: #ccc;")
        target_top_layout.addWidget(sep1)

        # --- カラム2: 変数1～3 ---
        self.var_col1_container = QWidget()
        self.var_col1_layout = QVBoxLayout(self.var_col1_container)
        self.var_col1_layout.setContentsMargins(0, 0, 0, 0)
        self.var_col1_layout.setSpacing(3)
        self.var_col1_layout.addStretch()
        target_top_layout.addWidget(self.var_col1_container, 1)

        # 区切り線
        sep2 = QWidget()
        sep2.setFixedWidth(1)
        sep2.setStyleSheet("background-color: #ccc;")
        target_top_layout.addWidget(sep2)

        # --- カラム3: 変数4～6 ---
        self.var_col2_container = QWidget()
        self.var_col2_layout = QVBoxLayout(self.var_col2_container)
        self.var_col2_layout.setContentsMargins(0, 0, 0, 0)
        self.var_col2_layout.setSpacing(3)
        self.var_col2_layout.addStretch()
        target_top_layout.addWidget(self.var_col2_container, 1)

        # 区切り線
        sep3 = QWidget()
        sep3.setFixedWidth(1)
        sep3.setStyleSheet("background-color: #ccc;")
        target_top_layout.addWidget(sep3)

        # --- カラム4: 変数7～8 ---
        self.var_col3_container = QWidget()
        self.var_col3_layout = QVBoxLayout(self.var_col3_container)
        self.var_col3_layout.setContentsMargins(0, 0, 0, 0)
        self.var_col3_layout.setSpacing(3)
        self.var_col3_layout.addStretch()
        target_top_layout.addWidget(self.var_col3_container, 1)

        content_layout.addWidget(target_group)

        # === 探索アルゴリズムの設定（2カラム：左=設定、右=実行ボタン） ===
        algo_group = QGroupBox("探索アルゴリズムの設定")
        algo_group.setStyleSheet(
            "QGroupBox { background-color: #E3F2FD; "
            "border: 1px solid #90CAF9; "
            "border-radius: 4px; margin-top: 12px; "
            "padding-top: 16px; } "
            "QGroupBox::title { subcontrol-origin: margin; "
            "left: 8px; padding: 0 4px; }"
        )
        algo_outer_layout = QVBoxLayout(algo_group)
        algo_outer_layout.setSpacing(6)

        # --- 上段: 関数グループ（全幅使用、折り返し不要） ---
        self.chk_basic = QCheckBox()  # 内部用（常時ON、非表示）
        self.chk_basic.setChecked(True)

        func_row = QHBoxLayout()
        func_row.addWidget(QLabel("関数の追加:"))
        self.chk_exp = QCheckBox("指数関数")
        self.chk_exp.setChecked(True)
        self.chk_exp.setToolTip("exp, log, log2, log10, sqrt")
        func_row.addWidget(self.chk_exp)
        self.chk_trig = QCheckBox("三角関数(周期性、波形)")
        self.chk_trig.setChecked(True)
        self.chk_trig.setToolTip("sin, cos, acos, atan, tan")
        func_row.addWidget(self.chk_trig)
        self.chk_hyperbolic = QCheckBox("双曲線(飽和・対称性)")
        self.chk_hyperbolic.setChecked(False)
        self.chk_hyperbolic.setToolTip("sinh, cosh, tanh, asinh, acosh, atanh")
        func_row.addWidget(self.chk_hyperbolic)
        self.chk_normal = QCheckBox("工業データ(正規分布、ばらつき)")
        self.chk_normal.setChecked(False)
        self.chk_normal.setToolTip("ガウシアン(exp(-x²)), 誤差関数(erf)")
        func_row.addWidget(self.chk_normal)
        self.chk_physics = QCheckBox("物理法則モード(科学定数)")
        self.chk_physics.setChecked(False)
        self.chk_physics.setToolTip("π, √2, e, 光速c, μ₀, ε₀, g, k, F, R, Nₐ")
        func_row.addWidget(self.chk_physics)
        func_row.addStretch()
        algo_outer_layout.addLayout(func_row)

        # --- 下段: 設定グリッド＋ボタン（横並び） ---
        algo_top_layout = QHBoxLayout()
        algo_top_layout.setSpacing(16)

        algo_grid = QGridLayout()
        algo_grid.setColumnStretch(0, 0)
        algo_grid.setColumnStretch(1, 0)
        algo_grid.setSpacing(6)
        row = 0

        # 複雑さの上限
        algo_grid.addWidget(QLabel("複雑さの上限:"), row, 0)
        self.max_complexity_spin = QSpinBox()
        self.max_complexity_spin.setRange(3, 100)
        self.max_complexity_spin.setValue(30)
        # 増減ボタン（+/-）を見やすくするため少し幅を確保
        self.max_complexity_spin.setFixedWidth(100)
        self.max_complexity_spin.setToolTip(
            "関数の複雑さの上限値。大きいほど複雑な式を探索します\n"
            "（項数上限は自動計算: 複雑さ÷3）"
        )
        (
            self.max_complexity_widget,
            self.max_btn_plus,
            self.max_btn_minus,
        ) = self._wrap_spinbox_with_external_plus_minus(
            self.max_complexity_spin,
            button_font_size=18,
            fixed_button_size=34,
        )
        algo_grid.addWidget(
            self.max_complexity_widget,
            row,
            1,
            Qt.AlignLeft | Qt.AlignVCenter,
        )
        row += 1

        # 精度指標
        algo_grid.addWidget(QLabel("精度指標:"), row, 0)
        self.metric_combo = QComboBox()
        for m in ErrorMetric:
            self.metric_combo.addItem(m.display_name, m)
        self.metric_combo.setFixedWidth(250)
        algo_grid.addWidget(self.metric_combo, row, 1)
        row += 1

        # 目標値設定
        algo_grid.addWidget(QLabel("目標値:"), row, 0)
        self.target_group_btn = QButtonGroup(self)
        self.radio_no_target = QRadioButton("なるべく小さく")
        self.radio_no_target.setChecked(True)
        self.radio_set_target = QRadioButton("目標値:")
        self.target_group_btn.addButton(self.radio_no_target)
        self.target_group_btn.addButton(self.radio_set_target)
        target_val_row = QHBoxLayout()
        target_val_row.addWidget(self.radio_no_target)
        target_val_row.addWidget(self.radio_set_target)
        self.target_value_spin = QDoubleSpinBox()
        self.target_value_spin.setRange(0.0, 1e10)
        self.target_value_spin.setDecimals(6)
        self.target_value_spin.setValue(0.02)
        self.target_value_spin.setFixedWidth(130)
        (
            self.target_value_widget,
            self.target_btn_plus,
            self.target_btn_minus,
        ) = self._wrap_spinbox_with_external_plus_minus(
            self.target_value_spin,
            button_font_size=18,
            fixed_button_size=34,
        )
        self.target_value_spin.setEnabled(False)
        self.target_btn_plus.setEnabled(False)
        self.target_btn_minus.setEnabled(False)
        target_val_row.addWidget(self.target_value_widget)
        target_val_row.addStretch()
        algo_grid.addLayout(target_val_row, row, 1)
        self.radio_set_target.toggled.connect(
            lambda checked: (
                self.target_value_spin.setEnabled(checked),
                self.target_btn_plus.setEnabled(checked),
                self.target_btn_minus.setEnabled(checked),
            )
        )
        row += 1

        # 時間制限設定
        algo_grid.addWidget(QLabel("時間制限:"), row, 0)
        self.time_group_btn = QButtonGroup(self)
        self.radio_no_time = QRadioButton("制限なし")
        self.radio_no_time.setChecked(True)
        self.radio_set_time = QRadioButton("制限時間:")
        self.time_group_btn.addButton(self.radio_no_time)
        self.time_group_btn.addButton(self.radio_set_time)
        time_row = QHBoxLayout()
        time_row.addWidget(self.radio_no_time)
        time_row.addWidget(self.radio_set_time)
        self.time_limit_spin = QDoubleSpinBox()
        self.time_limit_spin.setRange(0.1, 1440)
        self.time_limit_spin.setValue(10)
        self.time_limit_spin.setDecimals(1)
        self.time_limit_spin.setSuffix(" 分")
        self.time_limit_spin.setFixedWidth(150)
        (
            self.time_limit_widget,
            self.time_btn_plus,
            self.time_btn_minus,
        ) = self._wrap_spinbox_with_external_plus_minus(
            self.time_limit_spin,
            button_font_size=18,
            fixed_button_size=34,
        )
        self.time_limit_spin.setEnabled(False)
        self.time_btn_plus.setEnabled(False)
        self.time_btn_minus.setEnabled(False)
        time_row.addWidget(self.time_limit_widget)
        time_row.addStretch()
        algo_grid.addLayout(time_row, row, 1)
        self.radio_set_time.toggled.connect(
            lambda checked: (
                self.time_limit_spin.setEnabled(checked),
                self.time_btn_plus.setEnabled(checked),
                self.time_btn_minus.setEnabled(checked),
            )
        )

        algo_top_layout.addLayout(algo_grid, 1)

        # --- 右カラム: 探索実行ボタン（パネル下端に揃える） ---
        btn_col = QVBoxLayout()
        btn_col.addStretch()
        self.btn_start_search = QPushButton("▶  探索を実行")
        self.btn_start_search.setFixedSize(180, 60)
        self.btn_start_search.setStyleSheet(
            "QPushButton { background-color: #4CAF50; color: white; "
            "font-size: 24px; font-weight: bold; padding: 10px; "
            "border: none; border-radius: 8px; }"
            "QPushButton:hover { background-color: #388E3C; }"
            "QPushButton:pressed { background-color: #2E7D32; }"
        )
        self.btn_start_search.clicked.connect(self._on_start_search_clicked)
        btn_col.addWidget(self.btn_start_search, alignment=Qt.AlignBottom)
        algo_top_layout.addLayout(btn_col)

        algo_outer_layout.addLayout(algo_top_layout)

        content_layout.addWidget(algo_group)

        scroll.setWidget(content)
        main_layout.addWidget(scroll)

    # ================================================================
    # ファイル名の省略表示
    # ================================================================
    def _update_file_label(self):
        """ファイル名をラベル幅に合わせて省略表示する"""
        name = self._file_display_name
        if not name:
            return
        metrics = self.file_path_label.fontMetrics()
        available = self.file_path_label.width() - 8  # パディング分
        if available < 40:
            available = 200  # 初期化前のフォールバック
        elided = metrics.elidedText(name, Qt.ElideLeft, available)
        self.file_path_label.setText(elided)

    def resizeEvent(self, event):
        """ウィンドウリサイズ時にファイル名の省略を再計算"""
        super().resizeEvent(event)
        if self._file_display_name:
            self._update_file_label()

    # ================================================================
    # 外れ値オプション切り替え
    # ================================================================
    def _on_anomaly_combo_changed(self, index):
        """空白・異常値コンボの選択変更時"""
        ah = self.anomaly_combo.currentData()
        self.anomaly_clip_spin.setEnabled(ah == AnomalyHandling.CLIP)

    def _on_outlier_combo_changed(self, index):
        """外れ値コンボの選択変更時"""
        oh = self.outlier_combo.currentData()
        is_clip = (oh == OutlierHandling.CLIP)
        self.outlier_lower_spin.setEnabled(is_clip)
        self.outlier_upper_spin.setEnabled(is_clip)
        self._outlier_lower_label.setEnabled(is_clip)
        self._outlier_upper_label.setEnabled(is_clip)

    # ================================================================
    # ドラッグ＆ドロップ
    # ================================================================
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                path = urls[0].toLocalFile()
                suffix = Path(path).suffix.lower()
                if suffix in ('.csv', '.xlsx', '.xls'):
                    event.acceptProposedAction()
                    self.drop_label.setStyleSheet(
                        "border: 2px dashed #2196F3; border-radius: 8px; "
                        "padding: 20px; color: #2196F3; font-size: 13px; "
                        "background-color: #E3F2FD;"
                    )
                    return
        event.ignore()

    def dragLeaveEvent(self, event):
        self.drop_label.setStyleSheet(
            "border: 2px dashed #aaa; border-radius: 8px; "
            "padding: 20px; color: #888; font-size: 13px;"
        )

    def dropEvent(self, event: QDropEvent):
        self.drop_label.setStyleSheet(
            "border: 2px dashed #aaa; border-radius: 8px; "
            "padding: 20px; color: #888; font-size: 13px;"
        )
        urls = event.mimeData().urls()
        if urls:
            filepath = urls[0].toLocalFile()
            self._load_file(filepath)
            event.acceptProposedAction()

    # ================================================================
    # ファイル読み込み
    # ================================================================
    def _browse_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "データファイルを選択",
            "",
            "データファイル (*.csv *.xlsx *.xls);;CSV (*.csv);;Excel (*.xlsx *.xls)"
        )
        if filepath:
            self._load_file(filepath)

    def _load_file(self, filepath: str):
        """ファイルを読み込む"""
        df, error = DataLoader.load_file(filepath)
        if error:
            QMessageBox.warning(self, "読み込みエラー", error)
            return

        self.df = df
        self._file_display_name = Path(filepath).name
        self._update_file_label()
        self.file_path_label.setToolTip(filepath)
        self.file_path_label.setStyleSheet("color: #333; padding: 4px;")

        # 概要情報を表示
        summary = DataLoader.get_data_summary(df)
        info_text = (
            f"行数: {summary['n_rows']}  |  列数: {summary['n_cols']}  |  "
            f"項目: {', '.join(summary['columns'])}"
        )
        self.data_info_label.setText(info_text)

        # プレビューテーブルを更新
        self._update_preview_table(df)

        # ドロップダウンリストを更新
        self._update_column_combos(df)

        # デフォルトの変数設定
        self._setup_default_variables(df)

    def _update_preview_table(self, df: pd.DataFrame):
        """プレビューテーブルを更新"""
        n_preview = min(10, len(df))
        self.preview_table.setRowCount(n_preview)
        self.preview_table.setColumnCount(len(df.columns))
        self.preview_table.setHorizontalHeaderLabels(list(df.columns))

        for i in range(n_preview):
            for j in range(len(df.columns)):
                val = df.iloc[i, j]
                item = QTableWidgetItem(str(val))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.preview_table.setItem(i, j, item)

        self.preview_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )

    def _update_column_combos(self, df: pd.DataFrame):
        """ターゲット・変数のドロップダウンを更新"""
        cols = list(df.columns)

        # ターゲット
        self.target_combo.clear()
        for col in cols:
            self.target_combo.addItem(col)
        # 最後の列をデフォルトのターゲットに設定
        self.target_combo.setCurrentIndex(len(cols) - 1)

    def _setup_default_variables(self, df: pd.DataFrame):
        """デフォルトの変数設定を作成"""
        # 既存の変数行をクリア
        while self.var_name_widgets:
            self._remove_variable_row()

        cols = list(df.columns)
        n_cols = len(cols)

        # デフォルト表示数（探索変数行数。名前は後で列ラベルから同期する）
        if n_cols >= 4:
            n_vars = 3
        elif n_cols == 3:
            n_vars = 2
        else:
            n_vars = 1

        # 複雑さの上限のデフォルト値を更新（変数数に応じて調整）
        default_complexity = n_vars * 16
        self.max_complexity_spin.setValue(default_complexity)

        # ターゲット列以外を変数として追加
        target_idx = self.target_combo.currentIndex()
        feature_cols = [c for i, c in enumerate(cols) if i != target_idx]

        for i in range(min(n_vars, len(feature_cols))):
            self._add_variable_row(
                default_col=feature_cols[i],
                default_name=None,
            )

    def _label_to_var_base(self, label: str) -> str:
        """列ラベルから「変数名のベース」を作る（8文字で打ち切り）。"""
        base = str(label).strip()
        if not base:
            base = "x"
        if len(base) >= self.MAX_VAR_NAME_LEN:
            base = base[: self.MAX_VAR_NAME_LEN]
        return base

    def _make_unique_var_names(self, bases: List[str]) -> List[str]:
        """重複しない変数名を作る（必要なら末尾に 1,2,... を付ける）。"""
        used = set()
        result: List[str] = []
        for base in bases:
            candidate = base
            if candidate in used:
                suffix = 1
                while True:
                    candidate2 = f"{base}{suffix}"
                    if candidate2 not in used:
                        candidate = candidate2
                        break
                    suffix += 1
            used.add(candidate)
            result.append(candidate)
        return result

    def _sync_variable_name_edits(self, *_args):
        """各行の列(`col_combo`)選択に応じて、変数名(`name_edit`)を同期する。"""
        if not self.var_name_widgets:
            return

        selected_cols = [
            item["col_combo"].currentText() for item in self.var_name_widgets
        ]
        bases = [self._label_to_var_base(c) for c in selected_cols]
        var_names = self._make_unique_var_names(bases)

        for item, name in zip(self.var_name_widgets, var_names):
            item["name_edit"].setText(name)

    # ================================================================
    # 変数の追加・削除（3カラム対応：1-4はカラム2、5-8はカラム3）
    # ================================================================
    def _get_var_target_layout(self, idx: int) -> QVBoxLayout:
        """変数番号(1始まり)に応じて配置先レイアウトを返す
        カラム2: 変数1～3、カラム3: 変数4～6、カラム4: 変数7～8
        """
        if idx <= 3:
            return self.var_col1_layout
        elif idx <= 6:
            return self.var_col2_layout
        else:
            return self.var_col3_layout

    def _add_variable_row(self, default_col=None, default_name=None):
        """変数行を追加"""
        if len(self.var_name_widgets) >= 8:
            QMessageBox.information(self, "上限", "探索変数は最大8つまでです")
            return

        idx = len(self.var_name_widgets) + 1  # 1始まり

        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 2, 0, 2)
        row_layout.setSpacing(4)

        row_layout.addWidget(QLabel(f"{idx}:"))

        col_combo = QComboBox()
        # `項目ラベル(=列)` 側を「4文字分」狭くし、`変数名` 側を広くする
        char_w = max(1, self.fontMetrics().horizontalAdvance("0"))
        delta = 4 * char_w
        col_combo_min = 100
        name_edit_w = 50
        col_combo.setMinimumWidth(max(60, col_combo_min - delta))
        col_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        if self.df is not None:
            for col in self.df.columns:
                col_combo.addItem(col)
            if default_col and default_col in list(self.df.columns):
                col_combo.setCurrentText(default_col)
        row_layout.addWidget(col_combo)

        row_layout.addWidget(QLabel("名:"))
        name_edit = QLineEdit()
        name_edit.setFixedWidth(max(40, name_edit_w + delta))
        # 列ラベルに同期するため、デフォルト名は空でも良い。
        # （ただしデフォルトを渡された場合は、その値で初期表示する）
        if default_name:
            name_edit.setText(str(default_name))
        row_layout.addWidget(name_edit)

        # 対象カラムのレイアウトに追加（stretch の手前に挿入）
        target_layout = self._get_var_target_layout(idx)
        insert_pos = target_layout.count() - 1  # stretch の前
        if insert_pos < 0:
            insert_pos = 0
        target_layout.insertWidget(insert_pos, row_widget)

        self.var_name_widgets.append({
            'widget': row_widget,
            'col_combo': col_combo,
            'name_edit': name_edit,
        })
        self._update_var_count()

        # 追加後に列選択を元に変数名を再計算（8文字打ち切り＋重複回避）。
        self._sync_variable_name_edits()

        # 列を選び直したら、そのラベル名に合わせて変数名を即時更新する。
        # Qt のシグナル引数（str）を無視するため *args 対応のメソッドを使用。
        col_combo.currentTextChanged.connect(self._sync_variable_name_edits)

    def _remove_variable_row(self):
        """変数行を削除（末尾から削除）"""
        if not self.var_name_widgets:
            return
        item = self.var_name_widgets.pop()
        item['widget'].deleteLater()
        self._update_var_count()

    def _update_var_count(self):
        """変数数の表示を更新"""
        n = len(self.var_name_widgets)
        self.var_count_label.setText(f"({n}/8)")

    # ================================================================
    # 探索実行ボタン
    # ================================================================
    def _on_start_search_clicked(self):
        """探索実行ボタンが押された時"""
        # データの準備が完了しているか確認
        if self.df is None:
            QMessageBox.warning(
                self,
                "エラー",
                "データが読み込まれていません。\n"
                "先にCSV/Excelファイルを読み込んでください。",
            )
            return
        if not self.var_name_widgets:
            QMessageBox.warning(
                self,
                "エラー",
                "探索変数を1つ以上設定してください。",
            )
            return
        # シグナルを発行（メインウィンドウが受け取って処理する）
        self.search_requested.emit()

    # ================================================================
    # 設定の取得
    # ================================================================
    def get_search_config(self) -> Optional[SearchConfig]:
        """現在のUI設定からSearchConfigを生成"""
        if self.df is None:
            QMessageBox.warning(self, "エラー", "データが読み込まれていません")
            return None

        if not self.var_name_widgets:
            QMessageBox.warning(self, "エラー", "探索変数を1つ以上設定してください")
            return None

        # 許可する演算子を構成
        allowed = FUNC_GROUP_BASIC.copy()
        if self.chk_trig.isChecked():
            allowed |= FUNC_GROUP_TRIG
        if self.chk_exp.isChecked():
            allowed |= FUNC_GROUP_EXP
        if self.chk_hyperbolic.isChecked():
            allowed |= FUNC_GROUP_HYPERBOLIC
        if self.chk_normal.isChecked():
            allowed |= FUNC_GROUP_NORMAL

        # 精度指標
        metric = self.metric_combo.currentData()

        # 目標値
        target_value = None
        if self.radio_set_target.isChecked():
            target_value = self.target_value_spin.value()

        # 時間制限
        time_limit = None
        if self.radio_set_time.isChecked():
            time_limit = self.time_limit_spin.value() * 60  # 分 → 秒

        config = SearchConfig(
            max_complexity=self.max_complexity_spin.value(),
            allowed_operators=allowed,
            physics_mode=self.chk_physics.isChecked(),
            error_metric=metric,
            target_value=target_value,
            time_limit=time_limit,
        )

        return config

    def _get_cleaning_options(self):
        """現在のクリーニングオプションを辞書で返す"""
        anomaly = self.anomaly_combo.currentData()
        outlier = self.outlier_combo.currentData()

        anomaly_clip_val = None
        if anomaly == AnomalyHandling.CLIP:
            anomaly_clip_val = self.anomaly_clip_spin.value()

        outlier_upper = None
        outlier_lower = None
        if outlier == OutlierHandling.CLIP:
            outlier_upper = self.outlier_upper_spin.value()
            outlier_lower = self.outlier_lower_spin.value()

        return {
            'anomaly_handling': anomaly,
            'anomaly_clip_value': anomaly_clip_val,
            'outlier_handling': outlier,
            'outlier_clip_upper': outlier_upper,
            'outlier_clip_lower': outlier_lower,
        }

    def get_data(self):
        """検証済みデータを取得（警告ダイアログ付き）

        Returns:
            (X, y, var_names, target_name, feature_cols, error_msg)
        """
        if self.df is None:
            return None, None, [], "", [], "データが読み込まれていません"

        target_col = self.target_combo.currentText()
        feature_cols = []
        var_names = []

        for item in self.var_name_widgets:
            col = item['col_combo'].currentText()
            name = item['name_edit'].text().strip()
            if not name:
                name = col
            feature_cols.append(col)
            var_names.append(name)

        if not feature_cols:
            return None, None, [], "", [], "探索変数を設定してください"

        opts = self._get_cleaning_options()

        X, y, warnings_list, error = DataLoader.validate_and_clean(
            self.df, target_col, feature_cols, **opts,
        )

        if error:
            return None, None, [], "", [], error

        # 警告を表示
        if warnings_list:
            msg = "\n".join(warnings_list)
            QMessageBox.information(self, "データ検証結果", msg)

        return X, y, var_names, target_col, feature_cols, ""

    def get_data_silent(self):
        """検証済みデータを取得（ダイアログなし）

        Returns:
            (X, y, var_names, target_name, feature_cols) or None
        """
        if self.df is None:
            return None

        target_col = self.target_combo.currentText()
        feature_cols = []
        var_names = []

        for item in self.var_name_widgets:
            col = item['col_combo'].currentText()
            name = item['name_edit'].text().strip()
            if not name:
                name = col
            feature_cols.append(col)
            var_names.append(name)

        if not feature_cols:
            return None

        opts = self._get_cleaning_options()

        X, y, warnings_list, error = DataLoader.validate_and_clean(
            self.df, target_col, feature_cols, **opts,
        )

        if error or X is None:
            return None

        return X, y, var_names, target_col, feature_cols
