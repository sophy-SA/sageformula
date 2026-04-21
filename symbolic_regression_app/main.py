"""
Symbolic Regression - 記号回帰 関数式探索アプリ
==============================================
エントリーポイント

Simulated Annealing と IT(Interaction-Transformation)表現を用いた
記号回帰（関数同定）デスクトップアプリケーション。
"""

import sys
import os

# アプリケーションのルートディレクトリをパスに追加
app_dir = os.path.dirname(os.path.abspath(__file__))
if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont
from PySide6.QtCore import Qt

from gui.main_window import MainWindow


def main():
    """アプリケーションのメインエントリーポイント"""
    # High DPI対応
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)

    # フォント設定（12pt = 10pt×1.2倍、太字）
    font = QFont()
    font.setFamily("Yu Gothic UI, Meiryo, MS Gothic, sans-serif")
    font.setPointSize(12)
    font.setBold(True)
    app.setFont(font)

    # スタイルシート
    app.setStyleSheet("""
        QMainWindow {
            background-color: #fafafa;
        }
        QGroupBox {
            font-weight: bold;
            border: 1px solid #ddd;
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 16px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 2px 8px;
            color: #333;
        }
        QPushButton {
            padding: 5px 12px;
            border: 1px solid #ccc;
            border-radius: 4px;
            background-color: #f5f5f5;
        }
        QPushButton:hover {
            background-color: #e8e8e8;
        }
        QPushButton:pressed {
            background-color: #ddd;
        }
        QComboBox {
            padding: 4px 8px;
            border: 1px solid #ccc;
            border-radius: 4px;
        }
        QSpinBox, QDoubleSpinBox {
            padding: 3px 6px;
            border: 1px solid #ccc;
            border-radius: 4px;
        }
        QLineEdit {
            padding: 4px 6px;
            border: 1px solid #ccc;
            border-radius: 4px;
        }
        QTableWidget {
            gridline-color: #e0e0e0;
            border: 1px solid #ddd;
            border-radius: 4px;
        }
        QTableWidget::item:selected {
            background-color: #BBDEFB;
            color: #333;
        }
        QScrollArea {
            border: none;
        }
    """)

    # メインウィンドウ作成・表示
    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
