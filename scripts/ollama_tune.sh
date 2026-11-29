#!/bin/zsh
# 16 ГБ RAM: 1 поток и контекст 6144 (при 2 потоках модель уходила в своп). Прописывает настройки в launchd-агент Ollama (brew services) и перезапускает сервер.
# Внимание: `brew services restart ollama` пересоздаёт plist и сбрасывает эти настройки — после него запустите скрипт снова.
set -e
P=~/Library/LaunchAgents/sh.brew.ollama.plist
set_env() { /usr/libexec/PlistBuddy -c "Set :EnvironmentVariables:$1 $2" "$P" 2>/dev/null || /usr/libexec/PlistBuddy -c "Add :EnvironmentVariables:$1 string $2" "$P"; }
set_env OLLAMA_CONTEXT_LENGTH "${OLLAMA_CONTEXT_LENGTH:-6144}"
set_env OLLAMA_FLASH_ATTENTION 1
set_env OLLAMA_KV_CACHE_TYPE q8_0
set_env OLLAMA_NUM_PARALLEL "${OLLAMA_NUM_PARALLEL:-1}"
launchctl bootout gui/$(id -u) "$P" 2>/dev/null || true
sleep 2
launchctl bootstrap gui/$(id -u) "$P"
until curl -s localhost:11434/api/version >/dev/null; do sleep 1; done
echo "Ollama перезапущена. Проверьте после первого запроса: ollama ps  (должно быть 100% GPU)"
