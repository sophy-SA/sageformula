"""
Matplotlibグラフウィジェットモジュール
=======================================
PySide6に埋め込むMatplotlibキャンバスと各種グラフ描画機能。
"""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from PySide6.QtCore import Qt

# === カラーマップ定義 ===
# 青の単色グラデーション（白→青）
_CMAP_BLUE = LinearSegmentedColormap.from_list(
    'blue_mono', ['#FFFFFF', '#0044CC'], N=256,
)
# 赤→灰色→青の2カラー
_CMAP_RED_BLUE = LinearSegmentedColormap.from_list(
    'red_gray_blue', ['#CC0000', '#999999', '#0000CC'], N=256,
)
# レインボー（定義は vmin→vmax 向き。スイープ2D/3Dでは反転して vmax 側を赤にする）
_CMAP_RAINBOW = LinearSegmentedColormap.from_list(
    'rainbow_custom',
    ['#CC0000', '#FF8800', '#DDDD00', '#00AA00', '#0088CC', '#0000CC'],
    N=256,
)

_CMAP_MAP = {
    'blue': _CMAP_BLUE,
    'red_blue': _CMAP_RED_BLUE,
    # 青・赤→青は従来どおり青が最大値側。レインボーだけ赤が最大値側になるよう反転
    'rainbow': _CMAP_RAINBOW.reversed(),
}


def _get_cmap(name: str = 'red_blue'):
    """名前からカラーマップを取得"""
    return _CMAP_MAP.get(name, _CMAP_RED_BLUE)

# 日本語フォント設定
import platform
if platform.system() == 'Windows':
    matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
else:
    matplotlib.rcParams['font.family'] = ['Hiragino Sans', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QDialog,
    QDialogButtonBox,
    QPushButton,
    QDoubleSpinBox,
    QGridLayout,
    QAbstractSpinBox,
    QSizePolicy,
)


def _style_big_plus_minus_button(btn: QPushButton) -> None:
    """サブプロット調整などで使う外付け +/- ボタンを大きく見やすくする。"""
    btn.setFixedSize(36, 36)
    btn.setStyleSheet(
        """
        QPushButton {
            font-size: 20px;
            font-weight: bold;
            padding: 0;
            border-radius: 6px;
            margin: 0;
        }
        QPushButton:hover {
            background-color: #e8e8e8;
        }
        QPushButton:pressed {
            background-color: #ddd;
        }
        """
    )


def _wrap_double_spinbox_with_plus_minus(
    spin: QDoubleSpinBox,
    *,
    spacing: int = 2,
) -> QWidget:
    """内蔵の増減矢印を消し、入力欄の右に外付け + / - を並べる。"""
    spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
    spin.setSizePolicy(
        QSizePolicy.Policy.Fixed,
        QSizePolicy.Policy.Fixed,
    )
    spin.setMinimumWidth(90)

    container = QWidget()
    container.setSizePolicy(
        QSizePolicy.Policy.Maximum,
        QSizePolicy.Policy.Fixed,
    )
    row = QHBoxLayout(container)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(spacing)
    row.addWidget(spin)

    btn_plus = QPushButton("+")
    btn_minus = QPushButton("-")
    _style_big_plus_minus_button(btn_plus)
    _style_big_plus_minus_button(btn_minus)
    btn_plus.clicked.connect(spin.stepUp)
    btn_minus.clicked.connect(spin.stepDown)

    row.addWidget(btn_plus)
    row.addWidget(btn_minus)
    row.addStretch(1)
    return container


class SubplotAdjustDialog(QDialog):
    """Matplotlib 標準のサブプロット調整に代わる、余白・間隔の設定ダイアログ。"""

    def __init__(self, figure: Figure, parent=None):
        super().__init__(parent)
        self._figure = figure
        self.setWindowTitle("グラフの余白・間隔")
        self.setModal(True)

        pars = figure.subplotpars
        layout = QGridLayout(self)
        layout.setColumnStretch(1, 0)

        specs = [
            ("左余白 (left)", "left", 0.0, 1.0, pars.left),
            ("下余白 (bottom)", "bottom", 0.0, 1.0, pars.bottom),
            ("右余白 (right)", "right", 0.0, 1.0, pars.right),
            ("上余白 (top)", "top", 0.0, 1.0, pars.top),
            ("横方向間隔 (wspace)", "wspace", 0.0, 2.0, pars.wspace),
            ("縦方向間隔 (hspace)", "hspace", 0.0, 2.0, pars.hspace),
        ]

        self._spins: dict[str, QDoubleSpinBox] = {}
        for i, (label, key, lo, hi, initial) in enumerate(specs):
            layout.addWidget(QLabel(label), i, 0)
            spin = QDoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setDecimals(3)
            spin.setSingleStep(0.01)
            spin.setValue(float(initial))
            self._spins[key] = spin
            wrap = _wrap_double_spinbox_with_plus_minus(spin)
            layout.addWidget(
                wrap,
                i,
                1,
                Qt.AlignLeft | Qt.AlignVCenter,
            )

        bbox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        bbox.accepted.connect(self._on_ok)
        bbox.rejected.connect(self.reject)
        layout.addWidget(bbox, len(specs), 0, 1, 2)

    def _on_ok(self) -> None:
        self._figure.subplots_adjust(
            left=self._spins["left"].value(),
            bottom=self._spins["bottom"].value(),
            right=self._spins["right"].value(),
            top=self._spins["top"].value(),
            wspace=self._spins["wspace"].value(),
            hspace=self._spins["hspace"].value(),
        )
        canvas = self._figure.canvas
        if canvas is not None:
            canvas.draw_idle()
        self.accept()


class ChartNavigationToolbar(NavigationToolbar):
    """Matplotlib 標準のサブプロット設定（マイナス不具合等）を避け、独自 UI を出す。"""

    def configure_subplots(self):
        dlg = SubplotAdjustDialog(self.canvas.figure, self.canvas)
        dlg.exec()


class MplCanvas(FigureCanvas):
    """Matplotlib FigureCanvas をPySide6に埋め込むウィジェット"""

    def __init__(self, parent=None, width=8, height=5, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.fig.set_tight_layout(True)

    def clear(self):
        """グラフをクリア"""
        self.fig.clear()
        self.axes = self.fig.add_subplot(111)
        self.draw()


class ChartWidget(QWidget):
    """グラフ表示ウィジェット（キャンバス＋ツールバー）"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = MplCanvas(self)
        self.toolbar = ChartNavigationToolbar(self.canvas, self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def clear(self):
        self.canvas.clear()

    # ================================================================
    # 精度確認（1変数）グラフ
    # ================================================================
    def plot_accuracy_1d(self, x_data, y_actual, y_predicted,
                         x_label="x", y_label="y",
                         title="精度確認（1変数）"):
        """1変数の精度確認グラフ"""
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)

        # ソートして表示
        sort_idx = np.argsort(x_data)
        x_sorted = x_data[sort_idx]
        y_act_sorted = y_actual[sort_idx]
        y_pred_sorted = y_predicted[sort_idx]

        ax.scatter(x_sorted, y_act_sorted, s=15, alpha=0.5,
                   label='実測値', color='#2196F3', zorder=2)
        ax.plot(x_sorted, y_pred_sorted, color='#F44336',
                linewidth=1.5, label='予測値', zorder=3)

        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.set_tight_layout(True)
        self.canvas.draw()

    # ================================================================
    # 精度確認（全体）グラフ
    # ================================================================
    def plot_accuracy_overall(self, y_actual, y_predicted,
                              title="精度確認（全体）"):
        """実測値 vs 予測値の散布図"""
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)

        ax.scatter(y_actual, y_predicted, s=15, alpha=0.5,
                   color='#2196F3', label='データ点', zorder=2)

        # 同スケールに設定
        all_vals = np.concatenate([y_actual, y_predicted])
        vmin = np.min(all_vals)
        vmax = np.max(all_vals)
        margin = (vmax - vmin) * 0.05
        ax.set_xlim(vmin - margin, vmax + margin)
        ax.set_ylim(vmin - margin, vmax + margin)

        # 理想線（y=x）
        ax.plot([vmin - margin, vmax + margin],
                [vmin - margin, vmax + margin],
                'k--', alpha=0.5, label='理想線 (y=x)')

        # 近似直線
        if len(y_actual) > 1:
            z = np.polyfit(y_actual, y_predicted, 1)
            p = np.poly1d(z)
            x_line = np.linspace(vmin, vmax, 100)
            ax.plot(x_line, p(x_line), color='#F44336', linewidth=1.5,
                    label=f'近似直線 (y={z[0]:.3f}x+{z[1]:.3f})')

        ax.set_xlabel('実測値', fontsize=10)
        ax.set_ylabel('予測値', fontsize=10)
        ax.set_title(title, fontsize=12)
        ax.set_aspect('equal', adjustable='box')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.set_tight_layout(True)
        self.canvas.draw()

    # ================================================================
    # 学習曲線
    # ================================================================
    def plot_learning_curve(self, iterations, errors,
                            log_scale=False,
                            title="学習曲線"):
        """学習曲線グラフ"""
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)

        ax.plot(iterations, errors, color='#4CAF50', linewidth=1.2)

        if log_scale:
            ax.set_yscale('log')
            title = title + "（対数スケール）"

        ax.set_xlabel('イテレーション', fontsize=10)
        ax.set_ylabel('誤差指標値', fontsize=10)
        ax.set_title(title, fontsize=12)
        ax.grid(True, alpha=0.3)
        fig.set_tight_layout(True)
        self.canvas.draw()

    # ================================================================
    # 関数規模の影響
    # ================================================================
    def plot_complexity_vs_error(self, complexities, errors,
                                title="関数規模の影響",
                                pareto_complexities=None,
                                pareto_errors=None):
        """複雑さ vs 誤差のグラフ（全解 + パレートフロント）"""
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)

        # 全解を薄い灰色で表示
        ax.scatter(complexities, errors, s=30, color='#BDBDBD',
                   edgecolors='#9E9E9E', alpha=0.6, zorder=1,
                   label='全候補')

        # パレート最適解をオレンジで強調
        if pareto_complexities and pareto_errors:
            ax.scatter(pareto_complexities, pareto_errors, s=60,
                       color='#FF9800', edgecolors='#E65100',
                       alpha=0.9, zorder=3, label='パレート最適')
            ax.plot(pareto_complexities, pareto_errors, color='#FF9800',
                    alpha=0.6, linewidth=1.5, zorder=2)

        ax.set_xlabel('候補式の規模（複雑さ）', fontsize=10)
        ax.set_ylabel('誤差指標値', fontsize=10)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.set_tight_layout(True)
        self.canvas.draw()

    # ================================================================
    # スイープ表示用グラフ
    # ================================================================
    def plot_sweep_1d(self, x_vals, y_vals,
                      x_label="x", y_label="予測値",
                      title="スイープ予測（1D）"):
        """1Dスイープグラフ"""
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)

        ax.plot(x_vals, y_vals, color='#2196F3', linewidth=2)
        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(title, fontsize=12)
        ax.grid(True, alpha=0.3)
        fig.set_tight_layout(True)
        self.canvas.draw()

    def plot_sweep_2d(self, x_vals, y_vals, z_grid,
                      x_label="x", y_label="y",
                      title="スイープ予測（2D）",
                      cmap_name='red_blue'):
        """2Dヒートマップ/等高線グラフ"""
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)

        cmap = _get_cmap(cmap_name)
        X, Y = np.meshgrid(x_vals, y_vals)
        contour = ax.contourf(X, Y, z_grid, levels=20, cmap=cmap)
        fig.colorbar(contour, ax=ax, label='予測値')

        cs = ax.contour(X, Y, z_grid, levels=10, colors='black',
                        linewidths=0.5, alpha=0.4)
        ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')

        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(title, fontsize=12)
        fig.set_tight_layout(True)
        self.canvas.draw()

    def plot_sweep_3d(self, x_vals, y_vals, z_vals, results,
                      x_label="x", y_label="y", z_label="z",
                      title="スイープ予測（3D）",
                      cmap_name='red_blue'):
        """3Dスキャッタープロット"""
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111, projection='3d')

        cmap = _get_cmap(cmap_name)
        scatter = ax.scatter(x_vals, y_vals, z_vals, c=results,
                            cmap=cmap, s=20, alpha=0.7)
        fig.colorbar(scatter, ax=ax, label='予測値', shrink=0.6)

        ax.set_xlabel(x_label, fontsize=9)
        ax.set_ylabel(y_label, fontsize=9)
        ax.set_zlabel(z_label, fontsize=9)
        ax.set_title(title, fontsize=12)
        fig.set_tight_layout(True)
        self.canvas.draw()
