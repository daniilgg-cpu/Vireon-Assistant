# Карта проекта Vireon-Assistant (map)

Быстрая навигация по репозиторию: где какой файл лежит и за что отвечает.
Подробности об устройстве, архитектуре и планах — в файле [`data.md`](data.md).

Родительский проект **Vireon** (`daniilgg-cpu/Vireon`) — только для чтения и копирования
файлов; вся разработка идёт здесь.

## Дерево проекта (текущее состояние)

```
Vireon-Assistant/
├── Cargo.toml               # Пакет vireon-assistant 0.1.0; deps: slint 1.13, ureq 2 (json),
│                            # serde_json 1, cpal 0.18.2, whisper-rs 0.16 (optional, local-whisper),
│                            # global-hotkey 0.11 (F1), ksni 0.2 (трей)
├── Cargo.lock               # Зафиксированные версии (унаследован от Vireon + новые крейты)
├── build.rs                 # slint_build::compile("ui/app-window.slint")
├── README.md                # Описание, зависимости сборки, использование
├── map.md                   # Этот файл — карта проекта
├── data.md                  # База знаний: архитектура, что вырезано из Vireon, трей/F1, планы
├── prompts/
│   └── assistant.md         # Системный промпт ассистента (вшивается через include_str!)
├── src/
│   └── main.rs              # ВЕСЬ код (~5296 строк, монолит унаследован от Vireon)
├── voice-references/
│   └── README.md            # Формат референсов голоса (имя.wav + имя.txt) и путь на ПК
└── ui/
    ├── app-window.slint     # ВЕСЬ UI (~3655 строк): AppWindow, темы, чат, настройки
    └── images/              # Картинки UI (логотипы, иконки) — скопированы из Vireon
```

## Структура src/main.rs (по строкам, приблизительно)

| Строки | Содержимое |
|---|---|
| 1–12 | use-импорты (slint, std, thread) |
| 14–100 | `ModelCfg` (конфиг модели: name/id/url/key/power), `from_info`, ротация ключей |
| 100–480 | HTTP-слой: `normalize_endpoint`, `chat_request_body`, `request_chat`, `request_chat_stream` (SSE), `fetch_models`, `request_transcription` |
| 480–745 | Markdown-рендер: `parse_markdown`, `push_text_blocks`, `highlight_code` |
| 745–880 | Системные диалоги файлов (zenity/kdialog): `pick_open_file` и др. |
| 1660–1930 | Аудио: `start_voice_recording` (cpal), `mono_resample`, `write_wav`, `ensure_whisper_model`, `transcribe_local` |
| 1160–1230 | `voice_state()`, `VoiceRec`, `normalize_audio_endpoint` |
| 880–1030 | Хелперы TTS-установки: `tts_install_dir` (учитывает `VIREON_TTS_DIR`), `tts_set_status`, `tts_set_busy`, `tts_set_progress`, `last_log_percent` (парсинг «NN%» из install.log), `remove_hf_locks` (очистка зависших HF-локов), `disk_free_bytes` (через `df`), `find_model_dir`, `upsert_env_var`, `first_voice_name` |
| 1333–1650 | Система озвучки: `split_sentences`, `sentence_end_byte`, адаптер ComfyUI (`comfy_base`, `comfy_reference_files`, `comfy_upload_reference` — multipart `/upload/image` с кэшем COMFY_UPLOADS, `comfy_synthesize` — графы клона по референсу и через `*.pt` голос, очередь `/prompt` → опрос `/history` → `GET /view`), `tts_synthesize` (диспетчер: comfy / POST /v1/audio/speech), `play_audio_file_blocking` |
| 1663–1810 | Очередь TTS: `TTS_SENDER` + `tts_enqueue` + `tts_worker` (последовательное воспроизведение, кэш фраз), `tts_stream_begin` (озвучка завершённых предложений пока LLM генерирует), `tts_warm_up` (прогрев сервера), `phrase_intent`, `maybe_play_phrase` |
| 1310–1600 | `phrases_prompt` (инъекция фраз в системный промпт), `request_transcription` |
| 1440–1530 | Вложения: `collect_attachments`, `refresh_attachments` |
| 1935–2080 | `ChatSession`, `save_sessions`, `load_sessions` (JSON-хранилище чатов) |
| 1430–1540 | `load_chat_into_ui`, `is_local_url`, `trs`/`trf` (локализация) |
| 2130–2790 | Настройки: `AppSettings` (фразы-тексты + TTS-поля), `save_settings`, `load_settings`, `refresh_phrases_ui`, `refresh_tts_ui`, кэш ответов |
| 1900–2400 | Темы: `Palette`, 4 палитры, `apply_theme`; `system_prompt_for`, `merge_system_prompts` |
| ~2882 | **`static APP_UI/APP_SETTINGS`** (OnceLock для трея/хоткея; модели берутся из `ui.get_connected_models()`) |
| ~3352 | `toggle_voice_recording` — единая точка старта/стопа записи (из UI, трея и F1); после распознавания пустой черновик → автосообщение `ui.invoke_send_message`, непустой → текст дописывается в поле ввода |
| ~2850 | `ui_toggle_voice`, `ui_show_window` — вызовы UI из чужих потоков через `invoke_from_event_loop` |
| ~2875 | `tray_icon_pixmap` — 32×32 ARGB-иконка (медный круг) |
| ~2890 | `AssistantTray` — реализация `ksni::Tray` (меню: показать окно / запись голоса / выход) |
| ~2941 | `spawn_tray` (ksni::TrayService), `spawn_f1_hotkey` (global-hotkey, поток-поллинг) |
| ~3631 | **`fn main()`** — запуск UI, восстановление чатов, регистрация всех колбэков (в т.ч. `on_send_message` ~4346, `on_tts_changed` ~4640, `on_tts_test` ~4661 — тестовая озвучка «Все работает!», `on_tts_install` ~4724 / `on_tts_launch` ~4822 с ползунком прогресса и прогревом сервера), close-to-tray, `spawn_tray()`, `spawn_f1_hotkey()` |
| конец | `mod tests` — 7 юнит-тестов (chat_request_body, cache_key, parse_markdown, settings_roundtrip, model_cfg, is_local_url, highlight_code) |

## Структура ui/app-window.slint

| Блок | Содержимое |
|---|---|
| `import` + `Theme` | Палитры, `export global Theme` (4 темы) |
| `export global L10n` | Локализация RU/EN (`tr()`) |
| Компоненты | ModelChip, PromptCard, ModeCard (1 шт.), MsgBlock, ChatBubble, NavItem, FieldInput, RadioOption, ToggleSwitch и пр. (TabButton/SidebarItem удалены) |
| `AppWindow` (~строка 3210, title: "Vireon Assistant") | Окно 1.6:1 (preferred 880×550, min 640×400). Один диалог без списка чатов. Свойства: current-tab, selected-model, settings-open, chat-history, voice-recording, draft-text, attachments, phrases-*, ack-text, tts-* (вкл. tts-progress/tts-busy)… |
| Колбэки | send-message, toggle-voice, refresh-models, add/remove/edit-model, theme/lang/opts-changed, phrases-changed, greet-count-changed, greeting-changed, ack-changed, tts-changed и др. (new-chat/sidebar-click/delete-chat удалены) |
| Страница «Готовые фразы» | Toggle включения, кол-во приветствий (1–5), 5 текстовых слотов приветствий (FieldInput), фраза «Включаю» (FieldInput); фразы сохраняются в settings.json и подставляются в системный промпт |
| Страница «Озвучка (TTS)» | Toggle включения, источник: Локально / API (ключ), URL сервера (/v1/audio/speech), API-ключ, модель озвучки, голос, кнопки «Установить Qwen-TTS» / «Запустить сервер», ползунок прогресса (tts-progress/tts-busy), кнопка «Сохранить» |

## Папка voice-references/

Справочная папка в репозитории с README: описывает формат референсов голоса (`имя.wav` +
`имя.txt`) и реальный путь на машине пользователя
`~/.local/share/vireon-assistant/tts/voice-references/`.

## Данные во время выполнения

- `~/.local/share/vireon-assistant/settings.json` — настройки (модели, ключи, тема, голос, тексты фраз, TTS)
- `/tmp/vireon-assistant-tts-<ts>.mp3` — временный файл озвучки (удаляется через 30 с)
- `~/.local/share/vireon-assistant/sessions.json` — история чатов
- `~/.local/share/vireon-assistant/response_cache.json` — кэш ответов
- `~/.local/share/vireon-assistant/phrase-cache/` — кэш озвученных готовых фраз (wav)
- `~/.local/share/vireon-assistant/ggml-base.bin` — локальная модель whisper
- `/tmp/vireon_voice_<ts>.wav` — временный файл записи голоса (удаляется после распознавания)

## Сборка и проверки

- `cargo run --release` — запуск; на Linux нужны `pkg-config`, `libfontconfig1-dev`, `libasound2-dev`, `libdbus-1-dev`, X11-заголовки (см. README)
- `cargo test` — юнит-тесты
- `rustfmt --edition 2021 --check src/main.rs` — синтаксис (в коде остались стилевые отличия от rustfmt, унаследованные от Vireon)
