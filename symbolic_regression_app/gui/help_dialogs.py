"""
ヘルプダイアログ / ヘルプタブ
==============================
「使い方」タブおよびメニューから表示されるヘルプコンテンツ。
- アプリの概要
- 使い方の手順
- 迷ったときは（Q&A）

HelpTab: メインウィンドウ内の4番目のタブとして表示
_HelpWindow: 別ウィンドウとして開く（非モーダル＝メインGUI操作可能）
"""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QTextBrowser, QPushButton, QHBoxLayout,
    QWidget, QButtonGroup,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont


# =====================================================================
# 別ウィンドウ（非モーダル）
# =====================================================================

class _HelpWindow(QWidget):
    """
    非モーダルのヘルプウィンドウ。
    メインウィンドウを操作しながら内容を閲覧できる。
    """

    def __init__(self, parent, title: str, html_content: str,
                 width: int = 780, height: int = 620):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(title)
        self.setMinimumSize(600, 400)
        self.resize(width, height)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(False)
        self.browser.setHtml(html_content)
        self.browser.setStyleSheet(
            "QTextBrowser { background-color: #FFFFFF; border: none; }"
        )
        layout.addWidget(self.browser)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_close = QPushButton("閉じる")
        btn_close.setFixedWidth(120)
        btn_close.setStyleSheet("QPushButton { padding: 6px 16px; }")
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)


# =====================================================================
# 使い方タブ（メインウィンドウ内）
# =====================================================================

_TAB_BTN_STYLE = """
QPushButton {{
    padding: 8px 18px; border: 1px solid #B0BEC5;
    border-radius: 4px; background: {bg}; color: {fg};
    font-weight: bold;
}}
QPushButton:hover {{ background: #BBDEFB; }}
"""


class HelpTab(QWidget):
    """4番目のタブ「使い方」。3セクションの切り替え＋別ウィンドウ表示。"""

    _SECTIONS = [
        ("このアプリの概要", None),      # html は後から設定
        ("使い方の手順", None),
        ("迷ったときは（Q&&A）", None),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        # HTML を遅延生成（モジュールレベル関数を参照）
        self._html = [_overview_html(), _usage_html(), _qa_html()]
        self._current_idx = 0
        self._popup_windows: list = []  # 非モーダルウィンドウの参照保持

        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # --- 上段: セクション切り替えボタン + 別ウィンドウボタン ---
        header = QHBoxLayout()
        header.setSpacing(6)

        self._section_btns: list[QPushButton] = []
        titles = ["このアプリの概要", "使い方の手順", "迷ったときは（Q&&A）"]
        for i, title in enumerate(titles):
            btn = QPushButton(title)
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked, idx=i: self._switch_section(idx))
            self._section_btns.append(btn)
            header.addWidget(btn)

        header.addStretch()

        # 別ウィンドウで開くボタン
        self.btn_popup = QPushButton("📖 別ウィンドウで開く")
        self.btn_popup.setStyleSheet(
            "QPushButton { padding: 8px 14px; border: 1px solid #90CAF9;"
            "  border-radius: 4px; background: #E3F2FD; font-weight: bold; }"
            "QPushButton:hover { background: #BBDEFB; }"
        )
        self.btn_popup.clicked.connect(self._open_popup)
        header.addWidget(self.btn_popup)

        layout.addLayout(header)

        # --- コンテンツブラウザ ---
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(False)
        self.browser.setStyleSheet(
            "QTextBrowser { background-color: #FFFFFF; border: 1px solid #ddd;"
            "  border-radius: 4px; }"
        )
        layout.addWidget(self.browser)

        # 初期表示
        self._switch_section(0)

    def _switch_section(self, idx: int):
        """セクションを切り替え"""
        self._current_idx = idx
        self.browser.setHtml(self._html[idx])
        from PySide6.QtGui import QTextCursor
        self.browser.moveCursor(QTextCursor.MoveOperation.Start)

        # ボタンのスタイル更新
        for i, btn in enumerate(self._section_btns):
            if i == idx:
                btn.setStyleSheet(_TAB_BTN_STYLE.format(
                    bg="#1976D2", fg="white"))
                btn.setChecked(True)
            else:
                btn.setStyleSheet(_TAB_BTN_STYLE.format(
                    bg="#FFFFFF", fg="#333"))
                btn.setChecked(False)

    def _open_popup(self):
        """現在表示中のセクションを別ウィンドウで開く"""
        titles = ["このアプリの概要", "使い方の手順", "迷ったときは（Q&A）"]
        idx = self._current_idx
        w = 840 if idx == 2 else 780
        h = 700 if idx == 2 else 620

        win = _HelpWindow(self.window(), titles[idx], self._html[idx], w, h)
        win.setAttribute(Qt.WA_DeleteOnClose)
        win.destroyed.connect(lambda: self._cleanup_window(win))
        self._popup_windows.append(win)
        win.show()
        win.raise_()
        win.activateWindow()

    def _cleanup_window(self, win):
        """閉じたウィンドウの参照を除去"""
        try:
            self._popup_windows.remove(win)
        except ValueError:
            pass


# =====================================================================
# 共通スタイル
# =====================================================================
_CSS = """
<style>
body { font-family: 'Yu Gothic', 'Meiryo', sans-serif;
       font-size: 11pt; line-height: 1.7; color: #222; }
h1   { font-size: 16pt; color: #1565C0; border-bottom: 2px solid #1565C0;
       padding-bottom: 4px; margin-top: 18px; }
h2   { font-size: 13pt; color: #1976D2; margin-top: 20px;
       border-left: 4px solid #1976D2; padding-left: 8px; }
h3   { font-size: 11pt; color: #333; margin-top: 14px; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; }
th   { background: #E3F2FD; padding: 6px 10px; border: 1px solid #B0BEC5;
       text-align: left; font-weight: bold; }
td   { padding: 5px 10px; border: 1px solid #B0BEC5; vertical-align: top; }
tr:nth-child(even) { background: #FAFAFA; }
ul, ol { padding-left: 22px; }
li   { margin-bottom: 4px; }
.tip { background: #FFF8E1; border-left: 4px solid #FFC107;
       padding: 8px 12px; margin: 8px 0; }
.warn { background: #FBE9E7; border-left: 4px solid #FF5722;
        padding: 8px 12px; margin: 8px 0; }
.info { background: #E3F2FD; border-left: 4px solid #2196F3;
        padding: 8px 12px; margin: 8px 0; }
code { background: #ECEFF1; padding: 1px 5px; border-radius: 3px;
       font-family: Consolas, monospace; }
</style>
"""


# =====================================================================
# 1. アプリの概要
# =====================================================================
def _overview_html() -> str:
    return _CSS + """
<h1 style="text-align:left; font-size:20pt; color:#0D47A1;
           border-bottom:3px solid #0D47A1; padding-bottom:8px;
           margin-bottom:4px;">- SageFormula -</h1>

<h1>このアプリの概要</h1>

<p>本アプリは<b>記号回帰（Symbolic Regression）</b>を用いた<b>関数式探索ツール</b>です。<br>
入力データ（CSV / Excel）に対して、データの関係性を表す<b>解釈可能な数学的関数式</b>を
自動的に発見します。</p>

<h2>何ができるか</h2>
<ul>
  <li><b>関数式の自動発見</b>: データから <code>y = 2x³ - 3x² + 1.5x + 5</code> のような
      数学式を自動探索</li>
  <li><b>多項式の完全な同定</b>: 多項式ターゲットなら最小二乗法で即座に正解を発見</li>
  <li><b>非線形関数の探索</b>: sin, cos, exp, log 等を含む複雑な関数も探索可能</li>
  <li><b>最大8変数</b>: 多変数の関係式にも対応</li>
  <li><b>予測・可視化</b>: 発見した関数で単一値予測、スイープ、一括予測が可能</li>
</ul>

<h2>想定される利用場面</h2>
<table>
  <tr><th>場面</th><th>例</th></tr>
  <tr><td>実験データの法則発見</td><td>物理実験の測定値から支配方程式を同定</td></tr>
  <tr><td>工程データの関係式</td><td>製造パラメータとアウトプットの関係を数式化</td></tr>
  <tr><td>ブラックボックスモデルの解釈</td><td>機械学習モデルの入出力を近似する解釈可能な数式</td></tr>
  <tr><td>フィッティング</td><td>カーブフィッティングでの最適な関数形の選択</td></tr>
</table>

<h2>探索アルゴリズムの特徴</h2>
<p>2フェーズの探索を行います:</p>
<ol>
  <li><b>Phase 1: 多項式フィッティング</b><br>
      候補モノミアル（x, x², x³, xy 等）を系統的に列挙し、
      前進選択法＋最小二乗法（OLS）で最適な多項式を各複雑さレベルで発見します。
      <b>多項式であればこのフェーズだけで正解に到達</b>します。</li>
  <li><b>Phase 2: Simulated Annealing（焼きなまし法）</b><br>
      三角関数・指数関数等を含む非線形構造を確率的に探索します。
      Phase 1 の結果をシード（出発点）として活用するため、効率的に非線形改善を行います。</li>
</ol>

<h2>対応する関数</h2>
<table>
  <tr><th>グループ</th><th>関数</th><th>選択</th></tr>
  <tr><td>基本演算</td><td>多項式項（x, x², xy 等）</td><td>常時ON</td></tr>
  <tr><td>指数関数</td><td>exp, log, log2, log10, sqrt</td><td>チェックボックス</td></tr>
  <tr><td>三角関数</td><td>sin, cos, tan, acos, atan</td><td>チェックボックス</td></tr>
  <tr><td>双曲線関数</td><td>sinh, cosh, tanh, asinh, acosh, atanh</td><td>チェックボックス</td></tr>
  <tr><td>工業データ</td><td>ガウシアン exp(-x²), 誤差関数 erf</td><td>チェックボックス</td></tr>
  <tr><td>物理法則モード</td><td>π, √2, e, 光速c 等の科学定数</td><td>チェックボックス</td></tr>
</table>

<div class="info">
<b>ヒント:</b> まずは基本演算のみ（追加関数なし）で探索し、
精度が不足していれば関数を追加していくのがおすすめです。
</div>
"""


# =====================================================================
# 2. 使い方の手順
# =====================================================================
def _usage_html() -> str:
    return _CSS + """
<h1>使い方の手順</h1>

<h2>Step 1: データの準備</h2>
<ol>
  <li><b>ファイルを読み込む</b><br>
      「ファイルを選択」ボタン、またはパネルへの<b>ドラッグ＆ドロップ</b>で
      CSV / Excel ファイルを読み込みます。</li>
  <li><b>データの確認</b><br>
      右側のプレビュー表でデータの内容を確認します。
      1行目はヘッダー（項目名）として解釈されます。</li>
  <li><b>異常値の処理を選択</b>
      <ul>
        <li><b>空白・異常値</b>: 非数値や空白セルの処理（除外 / ゼロ化 / 指定値で補完）</li>
        <li><b>外れ値</b>: IQR法で検出された統計的外れ値の処理（含める / 除外 / 上下限でクリップ）</li>
      </ul></li>
</ol>

<h2>Step 2: 学習項目の設定</h2>
<ol>
  <li><b>ターゲット値を選択</b><br>
      予測したい列（目的変数）をドロップダウンから選びます。
      デフォルトは最終列です。</li>
  <li><b>探索変数の数と割り当て</b><br>
      1～8個の説明変数を選びます。
      各変数にはデータの列を割り当て、変数名を設定します（予測タブでの表示名になります）。</li>
</ol>

<div class="tip">
<b>ポイント:</b> まずは少ない変数（1～2個）で試し、
精度が不十分なら変数を増やしていくのがコツです。
変数が多いと探索空間が爆発的に広がり、時間がかかります。
</div>

<h2>Step 3: 探索アルゴリズムの設定</h2>
<ol>
  <li><b>追加する関数</b><br>
      探索に使う関数グループのチェックを入れます。
      基本演算（多項式）は常時ONです。</li>
  <li><b>複雑さの上限</b><br>
      大きくすると複雑な式を探索できますが、時間がかかります。
      デフォルト（変数数×16）で多くの場合は十分です。</li>
  <li><b>精度指標</b><br>
      探索の目的に合った評価関数を選びます（詳細は Q&A 参照）。</li>
  <li><b>目標値・時間制限</b><br>
      必要に応じて設定します。</li>
</ol>

<h2>Step 4: 探索の実行</h2>
<ol>
  <li><b>探索を開始</b><br>
      「▶ 探索を実行」ボタンを押すと自動的に探索タブに移動し、探索が始まります。
      探索タブの「実行」ボタンからも開始できます。</li>
  <li><b>結果の確認</b><br>
      左側の候補式テーブルに結果が表示されます。
      <b>明るい背景の行がパレート最適解</b>（同じ複雑さで最も精度の高い式）です。</li>
  <li><b>式を選択してグラフ確認</b><br>
      テーブルの行をクリックするとグラフが更新されます。</li>
  <li><b>中断・再開</b><br>
      「中断」で一時停止、「再開」で続行、「終了」で探索を終了します。</li>
</ol>

<div class="info">
<b>ヒント:</b> 多項式フィッティング（Phase 1）は探索開始直後に完了します。
最初の数秒で候補式が表示されなければ、設定を見直してください。
</div>

<h2>Step 5: 予測モード</h2>
<ol>
  <li><b>関数を選択</b><br>
      探索タブで候補式を選択した状態で「3. 予測モード」タブに移動します。</li>
  <li><b>単一値予測</b><br>
      各変数に値を入力して「予測実行」ボタンを押すと予測値が計算されます。</li>
  <li><b>スイープ予測</b><br>
      変数にチェックを入れると、その変数を走査した予測結果をグラフ表示します。
      <ul>
        <li>チェック1つ: 1D折れ線グラフ</li>
        <li>チェック2つ: 2Dヒートマップ（コンター）</li>
        <li>チェック3つ: 3D散布図</li>
      </ul></li>
  <li><b>リストデータ予測</b><br>
      別のCSV/Excelファイルを読み込み、一括で予測結果をCSV保存できます。</li>
</ol>

<h2>Step 6: 結果の保存</h2>
<ul>
  <li><b>探索タブ</b>: 「結果の保存」→ CSV + JSON、「グラフデータ保存」→ CSV</li>
  <li><b>予測タブ</b>: 「CSV保存」→ 予測結果CSV、「画像保存」→ グラフPNG</li>
  <li>保存先: <code>output/</code> フォルダ（日時プレフィックス付き自動命名）</li>
</ul>
"""


# =====================================================================
# 3. 迷ったときは（Q&A）
# =====================================================================
def _qa_html() -> str:
    return _CSS + """
<h1>迷ったときは（Q&A）</h1>

<!-- ==================== 入力データ ==================== -->
<h2>入力データの準備</h2>

<h3>Q: どの列をターゲットにすべき？</h3>
<p>「結果」や「出力」にあたる列をターゲットに選びます。
例えば製造データなら品質特性値、実験データなら測定値です。
<b>ターゲットは連続値（数値）である必要があります。</b>
カテゴリ値（A/B/C等）はターゲットにできません。</p>

<h3>Q: 探索変数はどう選べばいい？</h3>
<table>
  <tr><th>指針</th><th>詳細</th></tr>
  <tr>
    <td>ドメイン知識を活用</td>
    <td>ターゲットに影響を与えることが分かっている変数を優先的に選択</td>
  </tr>
  <tr>
    <td>まずは少数で試す</td>
    <td><b>1～2変数</b>で始め、発見精度を確認してから追加。
        変数が増えると探索空間が指数関数的に拡大します</td>
  </tr>
  <tr>
    <td>冗長な変数は除外</td>
    <td>互いに強い相関を持つ変数（例: 温度℃と温度K）は片方だけで十分</td>
  </tr>
  <tr>
    <td>定数列は使わない</td>
    <td>値が全て同じ列は情報を持たないため選ばないこと</td>
  </tr>
</table>

<h3>Q: 空白・異常値の処理はどれを選ぶ？</h3>
<table>
  <tr><th>選択肢</th><th>推奨場面</th></tr>
  <tr>
    <td><b>除外</b>（デフォルト）</td>
    <td>欠損がランダムに発生している場合。データ数が十分なら最も安全</td>
  </tr>
  <tr>
    <td><b>ゼロ化</b></td>
    <td>欠損が「測定値なし＝ゼロ」を意味する場合（例: 売上ゼロ）</td>
  </tr>
  <tr>
    <td><b>指定値</b></td>
    <td>センサー異常値を特定の値（例: -999）で置換したい場合</td>
  </tr>
</table>

<h3>Q: 外れ値の処理はどれを選ぶ？</h3>
<table>
  <tr><th>選択肢</th><th>推奨場面</th></tr>
  <tr>
    <td><b>含める</b>（デフォルト）</td>
    <td>外れ値も真の現象を反映している場合（ほとんどのケースで推奨）</td>
  </tr>
  <tr>
    <td><b>除外</b></td>
    <td>明らかな測定ミスや入力ミスによる外れ値がある場合</td>
  </tr>
  <tr>
    <td><b>指定値</b></td>
    <td>外れ値を物理的に妥当な上限/下限でクリップしたい場合。
        上限・下限を別々に指定可能</td>
  </tr>
</table>

<div class="warn">
<b>注意:</b> 外れ値を安易に除外すると、実際の現象を見落とす危険があります。
まずは「含める」で探索し、結果が悪ければ外れ値の影響を検討してください。
</div>

<!-- ==================== アルゴリズム設定 ==================== -->
<h2>アルゴリズム設定の指針</h2>

<h3>Q: 追加する関数はどれを選べばいい？</h3>
<table>
  <tr><th>関数グループ</th><th>選ぶべき場面</th><th>データの特徴</th></tr>
  <tr>
    <td><b>なし（基本演算のみ）</b></td>
    <td>まず最初に試す</td>
    <td>多項式で近似できそうなデータ。<br>
        単調増加/減少、放物線的、べき乗的な関係</td>
  </tr>
  <tr>
    <td><b>指数関数</b></td>
    <td>指数的成長/減衰がある</td>
    <td>対数目盛で直線的になるデータ、<br>
        飽和現象、急激な増減</td>
  </tr>
  <tr>
    <td><b>三角関数</b></td>
    <td>周期性・振動がある</td>
    <td>季節変動、波形データ、回転に関連するデータ</td>
  </tr>
  <tr>
    <td><b>双曲線関数</b></td>
    <td>S字型・飽和・対称性がある</td>
    <td>sigmoid的な遷移、懸垂線形状</td>
  </tr>
  <tr>
    <td><b>工業データ（正規分布）</b></td>
    <td>ベル型・正規分布的な形状</td>
    <td>ピークを持つ分布データ、品質管理の規格範囲</td>
  </tr>
  <tr>
    <td><b>物理法則モード</b></td>
    <td>科学/工学の法則式を探す</td>
    <td>物理定数（光速、ボルツマン定数等）を含む式が予想される場合</td>
  </tr>
</table>

<div class="tip">
<b>推奨手順:</b>
<ol>
  <li>まず<b>基本演算のみ</b>で探索（多項式フィッティングで即座に結果が出る）</li>
  <li>R² が不十分なら、データの特徴に応じた関数を<b>1グループずつ</b>追加</li>
  <li>不要な関数を多く有効にすると探索空間が広がり、精度が下がる場合がある</li>
</ol>
</div>

<h3>Q: 複雑さの上限はどう設定する？</h3>
<table>
  <tr><th>設定値</th><th>適用場面</th></tr>
  <tr>
    <td><b>小さめ（10～20）</b></td>
    <td>シンプルな式を見つけたい場合、1～2変数の場合</td>
  </tr>
  <tr>
    <td><b>デフォルト（変数数×16）</b></td>
    <td>ほとんどのケースで適切</td>
  </tr>
  <tr>
    <td><b>大きめ（50～100）</b></td>
    <td>複雑な関係式が予想される場合。探索時間が大幅に増加する点に注意</td>
  </tr>
</table>

<p><b>複雑さの意味:</b> 各項の「変換関数コスト ＋ 使用変数数 ＋ 定数の有無」の合計です。<br>
例: <code>x</code> → 2、<code>x²</code> → 2、<code>sin(2x)</code> → 6、<code>x·y</code> → 3</p>

<!-- ==================== 精度指標 ==================== -->
<h2>精度指標（損失関数）の選択</h2>

<h3>Q: どの精度指標を使うべき？</h3>
<table>
  <tr><th>指標</th><th>特徴</th><th>推奨場面</th></tr>
  <tr>
    <td><b>1 - R²（決定係数）</b></td>
    <td>0に近いほど良い。1.0で完全にフィット。<br>
        データのばらつきに対する説明力を評価</td>
    <td><b>最も汎用的。迷ったらこれ（デフォルト）</b></td>
  </tr>
  <tr>
    <td><b>RMSE</b></td>
    <td>誤差の二乗平均の平方根。<br>
        ターゲットと同じ単位で解釈可能</td>
    <td>予測値の絶対的な精度を重視する場合。<br>
        外れ値に敏感</td>
  </tr>
  <tr>
    <td><b>MAE</b></td>
    <td>誤差の絶対値の平均。<br>
        外れ値に対してRMSEより頑健</td>
    <td>外れ値が多い、または外れ値への過剰適合を避けたい場合</td>
  </tr>
  <tr>
    <td><b>Huber損失</b></td>
    <td>小さい誤差はRMSE的、大きい誤差はMAE的に扱う</td>
    <td>外れ値が一部あるが、通常のデータ範囲では高精度を求める場合</td>
  </tr>
  <tr>
    <td><b>誤差率</b></td>
    <td>相対誤差（|実測-予測|/|実測|）の平均</td>
    <td>値の大きさが桁違いに異なるデータ。<br>
        小さい値も大きい値も同等に重要な場合</td>
  </tr>
</table>

<div class="info">
<b>まとめ:</b> ほとんどのケースでは <b>1 - R²</b> がベストです。
外れ値が気になる場合は <b>Huber損失</b> か <b>MAE</b> を試してください。
値の桁が大きく異なるデータでは <b>誤差率</b> が有効です。
</div>

<!-- ==================== 探索の実行 ==================== -->
<h2>探索の実行について</h2>

<h3>Q: 探索が始まったのに候補が出てこない</h3>
<ul>
  <li><b>Phase 1（多項式フィッティング）</b>は数秒以内に完了し、候補が表示されるはずです。
      表示されない場合はデータの読み込みや変数設定を確認してください。</li>
  <li>非多項式関数（sin, exp等）を含む解は Phase 2（SA）で発見されるため、
      時間がかかる場合があります。</li>
</ul>

<h3>Q: 探索にどのくらい時間をかけるべき？</h3>
<ul>
  <li><b>多項式</b>: 数秒で十分。Phase 1 で正解に到達するため、SAをほとんど待つ必要がありません。</li>
  <li><b>非線形関数を含む場合</b>: 数分～十数分が目安。
      「時間制限」機能で上限を設定するのもおすすめです。</li>
  <li>候補式テーブルの誤差が十分小さくなり、改善が見られなくなったら停止して構いません。</li>
</ul>

<h3>Q: 候補式テーブルの色分けの意味は？</h3>
<table>
  <tr><th>背景色</th><th>意味</th></tr>
  <tr>
    <td>明るい背景（白/薄黄）</td>
    <td><b>パレート最適解</b>: その複雑さレベルで最も精度が高く、
        より単純な式で同等以上の精度は出ていない</td>
  </tr>
  <tr>
    <td>灰色背景＋薄い文字</td>
    <td><b>非パレート解</b>: より単純な式で同等以上の精度が存在する。
        参考情報として表示</td>
  </tr>
</table>

<!-- ==================== 予測モード ==================== -->
<h2>予測モードについて</h2>

<h3>Q: スイープ予測の変数数は？</h3>
<table>
  <tr><th>チェック数</th><th>グラフ</th><th>説明</th></tr>
  <tr><td>1つ</td><td>1D折れ線</td><td>1変数を走査、他は固定値</td></tr>
  <tr><td>2つ</td><td>2Dヒートマップ</td><td>2変数を格子走査。配色を選択可能</td></tr>
  <tr><td>3つ</td><td>3D散布図</td><td>3変数を格子走査。点の色で値を表現</td></tr>
</table>

<h3>Q: スイープのカラーマップはどれを選ぶ？</h3>
<table>
  <tr><th>配色</th><th>適用場面</th></tr>
  <tr><td><b>青</b></td><td>値の大小だけを見たいシンプルな用途</td></tr>
  <tr><td><b>赤→青</b>（デフォルト）</td><td>中間値のグレーで高低のコントラストが明確。汎用的</td></tr>
  <tr><td><b>レインボー</b></td><td>値の細かい段階を視覚的に区別したい場合</td></tr>
</table>

<!-- ==================== トラブルシューティング ==================== -->
<h2>トラブルシューティング</h2>

<h3>Q: 精度が悪い（正解の式に到達しない）</h3>
<ol>
  <li><b>基本演算のみで試す</b>: 不要な関数を有効にすると探索空間が広がり逆効果になることがあります</li>
  <li><b>変数を減らす</b>: 変数が多すぎると探索が困難になります</li>
  <li><b>複雑さの上限を確認</b>: 目的の式の複雑さをカバーする値に設定されているか確認</li>
  <li><b>データ量を確認</b>: データ数が少ないと精度が出にくくなります（最低50行推奨）</li>
  <li><b>探索時間を延ばす</b>: 非線形関数を含む場合は十分な時間が必要です</li>
</ol>

<h3>Q: 探索中にGUIが重い</h3>
<p>探索中でもタブの切り替えやグラフの変更は可能ですが、
若干の遅延が発生する場合があります。探索を「中断」すれば即座に操作が軽くなります。</p>

<h3>Q: ファイルが読み込めない</h3>
<ul>
  <li>CSV（カンマ区切り）または Excel（.xlsx / .xls）形式であることを確認</li>
  <li>1行目がヘッダー（項目名）、2行目以降が数値データであること</li>
  <li>文字コードは UTF-8 を推奨。Shift-JIS も対応していますが、変換エラーが起きる場合があります</li>
</ul>
"""


# =====================================================================
# メニューバーからの表示用ファクトリ関数（非モーダル）
# =====================================================================

# 開いたウィンドウの参照を保持（GC防止）
_open_windows: list = []


def _show_help_window(parent, title, html, width=780, height=620):
    """非モーダルヘルプウィンドウを表示"""
    win = _HelpWindow(parent, title, html, width, height)
    win.setAttribute(Qt.WA_DeleteOnClose)
    win.destroyed.connect(lambda: _cleanup(win))
    _open_windows.append(win)
    win.show()
    win.raise_()
    win.activateWindow()


def _cleanup(win):
    try:
        _open_windows.remove(win)
    except ValueError:
        pass


def show_overview(parent):
    """「このアプリの概要」を非モーダルウィンドウで表示"""
    _show_help_window(parent, "このアプリの概要", _overview_html())


def show_usage(parent):
    """「使い方の手順」を非モーダルウィンドウで表示"""
    _show_help_window(parent, "使い方の手順", _usage_html())


def show_qa(parent):
    """「迷ったときは（Q&A）」を非モーダルウィンドウで表示"""
    _show_help_window(parent, "迷ったときは（Q&A）", _qa_html(),
                      width=840, height=700)
