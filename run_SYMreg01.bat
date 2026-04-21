@echo off
setlocal

REM --- 1) venv を有効化（環境に合わせてパスを変更してください）---
call "C:\ORGinstall_program\python_env3135\std_env3135\Scripts\activate.bat"

REM --- 2) このバッチと同じフォルダ（リポジトリ直下）へ移動 ---
cd /d "%~dp0"

REM --- 3) 実行 ---
python main.py

echo ExitCode=%ERRORLEVEL%

endlocal
