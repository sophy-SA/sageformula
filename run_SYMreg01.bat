@echo off
setlocal

REM --- 1) venv を有効化 ---
call "C:\ORGinstall_program\python_env3135\std_env3135\Scripts\activate.bat"

REM --- 2) 作業フォルダへ移動 ---
cd /d "C:\ORGinstall_program\Conda\symreg01\symbolic_regression_app"

REM --- 3) 実行 ---
python main.py

REM --- 4) 終了コードを表示したい場合（任意） ---
echo ExitCode=%ERRORLEVEL%

endlocal
