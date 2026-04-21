# Symbolic Regression - 記号回帰 関数式探索アプリ

多項式フィッティング + マルチスタート Simulated Annealing と IT（Interaction-Transformation）表現を用いた記号回帰（関数同定）デスクトップアプリケーション。  
入力データに対して解釈可能な数学的関数を自動的に発見する。

**リポジトリ:** [https://github.com/sophy-SA/sagefomula](https://github.com/sophy-SA/sagefomula)  
（クローン後は `symbolic_regression_app/input/` に CSV を置き、生成物は `output/` に保存されます。これらは `.gitignore` で除外されています。）

---

## 起動方法

```bash
cd symbolic_regression_app
python main.py
```

## 動作環境

| 項目     | バージョン                                        |
| ------ | -------------------------------------------- |
| Python | 3.10 以上                                      |
| OS     | Windows 10/11（開発環境: Windows 10, Python 3.13） |

### 依存パッケージ（requirements.txt）

```
PySide6>=6.5.0
numpy>=1.24.0
scipy>=1.10.0
pandas>=2.0.0
openpyxl>=3.1.0
matplotlib>=3.7.0
```

インストール:

```bash
pip install -r requirements.txt
```

---

## ディレクトリ構成

```
symbolic_regression_app/
├── main.py                          # エントリーポイント
│                                      QApplication起動、フォント/スタイル設定
│
├── engine/                          # 探索エンジン
│   ├── __init__.py                  #   全クラスのre-export
│   ├── expression.py                #   IT式の表現・評価
│   ├── optimizer.py                 #   探索設定と係数最適化
│   ├── pareto.py                    #   Pareto front管理
│   ├── simplifier.py                #   式の簡約化
│   └── sr_engine.py                 #   メイン探索ループ（学習曲線は50反復ごと記録）
│
├── gui/                             # GUI
│   ├── __init__.py
│   ├── main_window.py               #   メインウィンドウ・タブ統合
│   ├── data_setup_tab.py            #   タブ1: データと設定
│   ├── search_tab.py                #   タブ2: 探索の実行
│   ├── prediction_tab.py            #   タブ3: 予測（単一値・スイープ・リスト）
│   ├── chart_widgets.py             #   Matplotlib（サブプロット設定独自ダイアログ等）
│   └── help_dialogs.py              #   ヘルプ
│
├── utils/                           # ユーティリティ
│   ├── __init__.py
│   ├── data_loader.py               #   CSV/Excel読み込み・検証
│   └── file_export.py               #   ファイル出力
│
├── input/                           # 入力CSV等（Gitでは .gitignore、.gitkeep のみ）
├── output/                          # 出力先（同上。実行時に自動作成）
├── requirements.txt                 # 依存パッケージ
├── README.md                        # 本ファイル
├── 引継ぎ指示書.md                   # 開発ガイドライン・注意点
└── アルゴリズム解説.md                # 探索アルゴリズムの詳細解説
```

**総コード量: Python 約5,100行（17ファイル目安）**

---

## アプリケーション構成

### 3タブ構成

| タブ           | クラス                          | 役割                        |
| ------------ | ---------------------------- | ------------------------- |
| 1. データと設定 | `DataSetupTab`               | ファイル読込、変数設定、アルゴリズム設定、探索開始 |
| 2. 探索の実行     | `SearchTab` + `SearchWorker` | 探索実行/中断/終了、結果表示、グラフ       |
| 3. 予測モード     | `PredictionTab`              | 単一値予測、スイープ、リスト予測          |

### データフロー

```
[DataSetupTab]
    │  get_data() / get_data_silent() / get_search_config()
    │  「探索を実行」ボタン → search_requested シグナル
    ▼
[MainWindow]
    │  _on_search_requested() でデータ/設定を検証・タブ切替
    ▼
[SearchTab] ←→ [SearchWorker(QThread)]
    │              │
    │              └→ [SymbolicRegressionEngine.run()]
    │                     │  Phase 1: 多項式フィッティング（OLS）
    │                     │  Phase 2: マルチスタート SA
    │                     │  progress_callback (1秒ごと)
    │                     ▼
    │              [ParetoFront] → Pareto最適解リスト + 全解リスト
    │
    │  expression_selected シグナル
    ▼
[PredictionTab]
    │  expression.predict()
    ▼
  予測結果表示 / CSV保存
```

---

## エンジン仕様

### 探索アルゴリズム（2フェーズ構成）

#### Phase 1: 多項式フィッティング（高速・高精度）

候補モノミアルを系統的に列挙し、前進選択法（Forward Stepwise Selection）＋最小二乗法（OLS）で
各複雑さレベルの最適な多項式を発見する。多項式ターゲットの場合はこのフェーズだけで正解に到達可能。

候補モノミアルの種類:

- **1変数項**: x_i^k （k ∈ [-3, 3], k ≠ 0）
- **2変数交互作用項**: x_i^k1 · x_j^k2 （k1, k2 ∈ [-2, 2]）
- **3変数交互作用項**: x_i · x_j · x_k （変数4個以下のみ、指数は ±1）

#### Phase 2: マルチスタート Simulated Annealing（非線形関数探索）

SA探索で非多項式構造（sin, exp, log等）を含む複雑な式を発見する。

- **パレートシーディング**: 40%の確率でPhase 1の結果をSAの初期解として活用
- **残差相関ガイド付き摂動**: 項追加時に残差との相関から最も有用なモノミアルを選択
- **適応的摂動**: 温度に応じて構造変更と微調整の比率を変更
- **改良型Metropolis基準**: エラー差分をyスケールで正規化

※アルゴリズムの詳細は `アルゴリズム解説.md` を参照。

### IT式の形式

```
f(x) = w₀ + Σᵢ wᵢ · tᵢ(cᵢ · Πⱼ xⱼ^kⱼ)
```

| 記号   | 意味                               |
| ---- | -------------------------------- |
| `tᵢ` | 変換関数（sin, cos, exp, log, sqrt 等） |
| `cᵢ` | 内部定数                             |
| `kⱼ` | 各変数の整数指数（範囲: -3 ～ +3）            |
| `wᵢ` | 線形係数（最小二乗法で決定）                   |

### 主要クラス（engine/）

| クラス                        | ファイル          | 役割                   |
| -------------------------- | ------------- | -------------------- |
| `OperatorType`             | expression.py | 変換関数の列挙型（Enum）       |
| `EnhancedTerm`             | expression.py | IT式の1項（dataclass）    |
| `EnhancedExpression`       | expression.py | IT式全体（dataclass）     |
| `SearchConfig`             | optimizer.py  | 探索パラメータ設定（dataclass） |
| `ErrorMetric`              | optimizer.py  | 精度指標の列挙型（Enum）       |
| `CoefficientOptimizer`     | optimizer.py  | ハイブリッド係数最適化          |
| `ExpressionSimplifier`     | simplifier.py | 式の簡約化（staticmethod群） |
| `ParetoFront`              | pareto.py     | Pareto front管理       |
| `ParetoSolution`           | pareto.py     | Pareto解1つ（dataclass） |
| `SymbolicRegressionEngine` | sr_engine.py  | メイン探索クラス（スレッド対応）     |

### 対応する変換関数

| グループ        | 関数                                    | GUI表示順 | 定数                                  |
| ----------- | ------------------------------------- | ------ | ----------------------------------- |
| 基本演算（常時ON）  | identity                              | -      | -                                   |
| 指数関数        | exp, log, log2, log10, sqrt           | 1番目    | -                                   |
| 三角関数        | sin, cos, tan, acos, atan             | 2番目    | -                                   |
| 双曲線関数       | sinh, cosh, tanh, asinh, acosh, atanh | 3番目    | -                                   |
| 工業データ（正規分布） | gaussian (exp(-x²)), erf              | 4番目    | -                                   |
| 物理法則モード     | -                                     | 5番目    | π, √2, e, c, μ₀, ε₀, g, k, F, R, Nₐ |

### 精度指標

| 指標     | Enum値          | 説明             |
| ------ | -------------- | -------------- |
| 1 - R² | `ONE_MINUS_R2` | 決定係数の補数（デフォルト） |
| MAE    | `MAE`          | 平均絶対誤差         |
| RMSE   | `RMSE`         | 二乗平均平方根誤差      |
| Huber  | `HUBER`        | ロバスト損失関数       |
| 誤差率    | `ERROR_RATE`   | 相対誤差の平均        |

### 摂動演算子（10種類）

| 演算子            | 区分   | 説明                  |
| -------------- | ---- | ------------------- |
| replace_func   | 構造変更 | 変換関数を別の関数に置換        |
| add_term       | 構造変更 | 新しい項を追加（残差ガイド付き60%） |
| remove_term    | 構造変更 | 既存の項を削除（最小係数を優先50%） |
| reset_term     | 構造変更 | 1つの項を完全にランダム化       |
| inc_exp        | 微調整  | 変数の指数を+1            |
| dec_exp        | 微調整  | 変数の指数を-1            |
| swap_exponents | 微調整  | 2つの変数の指数を交換         |
| mutate_const   | 微調整  | 内部定数をガウス変異          |

構造変更と微調整の選択確率は温度と停滞度に依存（高温/停滞時: 構造変更優先）。

### SearchConfig 主要パラメータ

| パラメータ                     | デフォルト        | 説明                        |
| ------------------------- | ------------ | ------------------------- |
| `T_max`                   | 1.0          | 初期温度                      |
| `T_min`                   | 0.0001       | 最小温度                      |
| `n_iterations`            | 500,000      | 最大反復回数                    |
| `n_restarts`              | 5            | マルチスタート回数                 |
| `max_complexity`          | 30           | 複雑さの上限（GUI設定: 変数数×16）     |
| `k_range`                 | (-3, 3)      | 変数の指数範囲                   |
| `const_init_range`        | (0.1, 3.0)   | 内部定数の初期値範囲                |
| `const_min` / `const_max` | -10 / 10     | 内部定数の境界                   |
| `optimization_method`     | 'hybrid'     | 最適化方式（linear → nonlinear） |
| `error_metric`            | ONE_MINUS_R2 | 精度指標                      |

---

## GUI仕様

### 共通スタイル

- **フォント**: 12pt 太字（全ウィジェット共通）
- **ウィンドウ初期サイズ**: 最小サイズ（1200×800）

### タブ1: データと設定（DataSetupTab）

**入力データパネル**（背景: 白）:

- 2カラム構成: 左側=ファイル選択・異常値設定、右側=データプレビュー
- **ファイル読込**: CSV / Excel（.xlsx, .xls）対応、ドラッグ＆ドロップ対応
- ファイル名はパスを省略し名前のみ表示（長い名前は先頭省略）
- **空白・異常値処理**: 除外 / ゼロ化 / 指定値（入力セル）
- **外れ値処理**: 含める / 除外 / 指定値（上限・下限を別々に指定）

**学習項目の設定パネル**（背景: 薄い水色 #E3F2FD）:

- 4カラム構成（固定3行高さ）
  - 1カラム目: ターゲット値、探索変数の数
  - 2カラム目: 変数1～3
  - 3カラム目: 変数4～6
  - 4カラム目: 変数7～8

**探索アルゴリズムの設定パネル**（背景: 薄い水色 #E3F2FD）:

- 2段構成: 上段=関数チェックボックス（全幅使用）、下段=設定グリッド＋探索ボタン
- 「関数の追加」: 指数関数 → 三角関数 → 双曲線 → 工業データ → 物理法則モード（1行）
- 「複雑さの上限」: 3～100（デフォルト: 変数数×16）
- 「探索を実行」ボタン: 緑色、右下配置

公開メソッド:

- `get_data()` → `(X, y, var_names, target_name, feature_cols, error)` ※警告ダイアログあり
- `get_data_silent()` → `(X, y, var_names, target_name, feature_cols)` or `None` ※ダイアログなし
- `get_search_config()` → `SearchConfig` or `None`

### タブ2: 探索の実行（SearchTab）

- **制御**: 実行/中断(一時停止)/終了ボタン、結果の保存・グラフデータ保存（白ボタン）
- **マルチスレッド**: `SearchWorker(QThread)` でバックグラウンド実行
- **候補式テーブル**: 全候補を表示。Pareto最適解は明るいハイライト、それ以外は薄灰色
- **グラフ**: 5種類切替（精度確認1D/全体、学習曲線/log、関数規模）

**重要**: 探索中はグラフ自動更新しない（GUI応答性のため）。ユーザー操作時または探索完了時に描画。QTimerで50msの遅延描画を使用。

### タブ3: 予測モード（PredictionTab）

- **関数表示**: 上部に読み取り専用 `QTextEdit`（太字・やや大きめフォント、スプリッターでリサイズ可能）
- **単一値予測**（背景: 薄いピンク #FCE4EC）: 2カラム（変数1-4左、5-8右）。数値スピンは増分ボタン非表示（`NoButtons`）
- **スイープ予測**（背景: 薄いピンク #FCE4EC）: グリッドの縦間隔は単一値と同じ 6px。値・最小・最大は列 stretch で横幅を確保。配色「青」「赤→青」は最大値側が青。「レインボー」だけ最大値側が赤（`chart_widgets.py` で `reversed()`）。スイープ用チェックは `SweepCheckBox`（自前描画で黒レ点）
- **リストデータ予測**（背景: 白）: 条件ファイル読み込みボタン（左寄せ・縦方向は stretch で中央寄せを試行中）
- **保存ボタン**: 「CSV保存」「画像保存」（白ボタン）

### タブ間のデータ連携

- `MainWindow._on_tab_changed()` がタブ切替時にデータを受け渡す
- `SearchTab.expression_selected` シグナル → `PredictionTab.update_expression` スロット
- `DataSetupTab.search_requested` シグナル → `MainWindow._on_search_requested` スロット
- タブ切替時は `get_data_silent()` を使用（ダイアログを出さない）

---

## ファイル出力規則

- 保存先: `symbolic_regression_app/output/`（自動作成）
- ファイル名プレフィックス: `YYYYMMDDhhmmss_`（重複防止）
- 形式: CSV, JSON, PNG

---

## マルチスレッド設計

```
[GUIスレッド (メインスレッド)]
    ├── MainWindow
    ├── DataSetupTab
    ├── SearchTab ←── progress シグナル受信（Slot）
    └── PredictionTab

[ワーカースレッド (QThread)]
    └── SearchWorker.run()
        └── SymbolicRegressionEngine.run()
            ├── Phase 1: _polynomial_fitting_phase() [高速、通常1秒以下]
            ├── Phase 2: マルチスタートSA
            │   ├── progress_callback → progress シグナル発行
            │   ├── _pause_event.wait() で一時停止
            │   ├── _stop_event.is_set() で停止検知
            │   └── 20反復ごとに time.sleep(0) でGIL解放（数値は実装に合わせて変更しないこと）
            └── _monomial_cache: Phase 1で計算したモノミアル値を
                SAのガイド付き摂動で再利用
```

---

## 入力データ形式

- 1行目: ヘッダー（項目ラベル）
- 2行目以降: 数値データ（列方向）
- 最低2列、最低3行の有効データが必要

例（input_test01.csv: 2変数）:

```
x,y
-0.007248511,0.485660602
-0.318423631,0.167333564
...
```

例（input_test05.csv: 5変数）:

```
m1,m2,x,y,target
1.376456968,0.576519018,-0.831515668,0.343525758,2.92271145
...
```
