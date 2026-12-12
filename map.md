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
│   └── main.rs              # ВЕСЬ код (~3800 строк, монолит унаследован от Vireon)
└── ui/
    ├── app-window.slint     # ВЕСЬ UI (~3560 строк): AppWindow, темы, чат, настройки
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
| 880–1160 | Аудио: `start_voice_recording` (cpal), `mono_resample`, `write_wav`, `ensure_whisper_model`, `transcribe_local` |
| 1160–1230 | `voice_state()`, `VoiceRec`, `normalize_audio_endpoint` |
| 1230–1330 | Готовые фразы: `play_audio_file` (mpv/ffplay/sox/paplay), `phrase_intent` (приветствие/действие), `maybe_play_phrase`, `phrase_display`, `refresh_phrases_ui` |
| 1230–1350 | Вложения: `collect_attachments`, `refresh_attachments` |
| 1350–1430 | `ChatSession`, `save_sessions`, `load_sessions` (JSON-хранилище чатов) |
| 1430–1550 | `load_chat_into_ui`, `is_local_url`, `refresh_sidebar` (только чаты), `trs`/`trf` (локализация) |
| 1550–1900 | Настройки: `AppSettings` (без фич-флагов), `save_settings`, `load_settings`, кэш ответов |
| 1900–2290 | Темы: `Palette`, 4 палитры, `apply_theme` |
| ~2299 | **`static APP_UI/APP_MODELS/APP_SETTINGS`** (OnceLock для трея/хоткея) |
| ~2303 | `toggle_voice_recording` — единая точка старта/стопа записи (из UI, трея и F1) |
| ~2445 | `ui_toggle_voice`, `ui_show_window` — вызовы UI из чужих потоков через `invoke_from_event_loop` |
| ~2470 | `tray_icon_pixmap` — 32×32 ARGB-иконка (медный круг) |
| ~2490 | `AssistantTray` — реализация `ksni::Tray` (меню: показать окно / запись голоса / выход) |
| ~2545 | `spawn_tray` (ksni::TrayService), `spawn_f1_hotkey` (global-hotkey, поток-поллинг) |
| ~2565 | **`fn main()`** — запуск UI, восстановление чатов, регистрация всех колбэков, close-to-tray, `spawn_tray()`, `spawn_f1_hotkey()` |
| конец | `mod tests` — 7 юнит-тестов (chat_request_body, cache_key, parse_markdown, settings_roundtrip, model_cfg, is_local_url, highlight_code) |

## Структура ui/app-window.slint

| Блок | Содержимое |
|---|---|
| `import` + `Theme` | Палитры, `export global Theme` (4 темы) |
| `export global L10n` | Локализация RU/EN (`tr()`) |
| Компоненты | ModelChip, PromptCard, ModeCard (1 шт.), TabButton, MsgBlock, ChatBubble, SidebarItem и пр. |
| `AppWindow` (~строка 3048, title: "Vireon Assistant") | Свойства: current-tab, selected-model, settings-open, chat-history, sidebar-items, voice-recording, draft-text, attachments… |
| Колбэки | send-message, toggle-voice, new-chat, sidebar-click, delete-chat, refresh-models, add/remove/edit-model, theme/lang/opts-changed, phrases-changed, greet-count-changed, pick/clear-greeting, pick/clear-ack и др. (полный список — data.md) |
| Страница «Готовые фразы» | Toggle включения, кол-во приветствий (1–5), 5 слотов с выбором файлов, фраза «Включаю», подсказка о форматах |

## Данные во время выполнения

- `~/.local/share/vireon-assistant/settings.json` — настройки (модели, ключи, тема, голос, фразы)
- `~/.local/share/vireon-assistant/sessions.json` — история чатов
- `~/.local/share/vireon-assistant/response_cache.json` — кэш ответов
- `~/.local/share/vireon-assistant/ggml-base.bin` — локальная модель whisper
- `/tmp/vireon_voice_<ts>.wav` — временный файл записи голоса (удаляется после распознавания)

## Сборка и проверки

- `cargo run --release` — запуск; на Linux нужны `pkg-config`, `libfontconfig1-dev`, `libasound2-dev`, `libdbus-1-dev`, X11-заголовки (см. README)
- `cargo test` — юнит-тесты
- `rustfmt --edition 2021 --check src/main.rs` — синтаксис (в коде остались стилевые отличия от rustfmt, унаследованные от Vireon)
