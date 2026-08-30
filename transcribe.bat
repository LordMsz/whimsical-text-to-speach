@echo off
REM Usage: transcribe.bat <input\filename.mp3> [--engine local|api] [--model medium] [--language cs]
REM Path is relative to this project folder, e.g. input\myfile.mp3.
REM This Docker path is CUDA-only and covers the "local" engine; for --engine api you
REM don't need Docker or a GPU at all — see README for the plain "python transcribe.py" usage.

set SCRIPT_DIR=%~dp0
set FILE=%~1

if "%FILE%"=="" (
    echo Usage: transcribe.bat ^<input\file.mp3^> [--engine local^|api] [options]
    exit /b 1
)

REM Normalize backslashes to forward slashes for the Linux container
set "FILE=%FILE:\=/%"

REM Collect remaining args (%* doesn't update after shift, so loop manually)
set EXTRA_ARGS=
:args_loop
shift
if "%~1"=="" goto args_done
set EXTRA_ARGS=%EXTRA_ARGS% %1
goto args_loop
:args_done

docker run --rm --gpus all ^
    -v "%SCRIPT_DIR%:/audio" ^
    -v "whisper-models:/root/.cache/huggingface" ^
    --env-file "%SCRIPT_DIR%.env" ^
    whisper-transcribe ^
    "/audio/%FILE%" %EXTRA_ARGS%
