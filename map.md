# Карта проекта Vireon-Assistant (map)

Быстрая навигация по репозиторию: где какой файл лежит и за что отвечает.
Подробности об устройстве, архитектуре и планах — в файле [`data.md`](data.md).

Родительский проект **Vireon** (`daniilgg-cpu/Vireon`) — только для чтения и копирования
файлов; его `map.md`/`data.md` — источник документации по копируемым компонентам.

## Дерево проекта (текущее состояние)

```
Vireon-Assistant/
├── README.md               # Заглушка «Vireon-Assistant» — заполнить при первом MVP
├── map.md                  # Этот файл — карта проекта
├── data.md                 # База знаний: концепция «Джарвиса», стек, архитектура, фазы
└── .git/
```

Кода пока нет. Целевое дерево проекта (см. data.md, раздел 3):

```
Vireon-Assistant/
├── Cargo.toml              # Пакет vireon-assistant 0.1.0; deps: slint 1.13, ureq 2 (json),
│                           # serde_json 1, cpal 0.18, whisper-rs 0.16 (optional, local-whisper)
├── build.rs                # slint_build::compile("ui/app-window.slint")
├── prompts/
│   └── jarvis.md           # Системный промпт ассистента (вшивается через include_str!)
├── src/
│   ├── main.rs             # Точка входа: запуск UI, трей, глобальное состояние, темы
│   ├── net.rs              # HTTP-слой: ModelCfg, normalize_endpoint, request_chat(_stream),
│   │                       # ротация API-ключей, fetch_models (копия из Vireon)
│   ├── agent.rs            # Агентный цикл: tool calling, лимит итераций, фолбэк-парсер JSON
│   ├── tools.rs            # Инструменты: белый список, подтверждение опасных, таймауты
│   ├── voice.rs            # cpal-запись, mono_resample, whisper-rs STT, фолбэк на API
│   ├── tts.rs              # Озвучивание: spd-say / pico2wave (подпроцессы)
│   ├── memory.rs           # memory.json: долгосрочные факты, remember/forget
│   └── settings.rs         # settings.json: модели, ключи, тема, wake word, TTS, хоткеи
└── ui/
    └── app-window.slint    # AppWindow: HUD-орб, диалог, панель ввода, настройки;
                            # тема из Vireon (export global Theme, 4 палитры)
```

## Что откуда копируется (из Vireon, src/main.rs)

| Компонент в Vireon | Куда здесь |
|---|---|
| `ModelCfg` + `from_info`, `rotate_step`, `request_chat_keys`, `persist_active_key` | `src/net.rs` |
| `normalize_endpoint`, `normalize_models_endpoint`, `chat_request_body`, `request_error` | `src/net.rs` |
| `request_chat`, `request_chat_stream` (SSE, `invoke_from_event_loop`) | `src/net.rs` |
| `fetch_models` | `src/net.rs` |
| `parse_markdown`, `push_text_blocks`, `fence_parts`, `trailing_filename`, `default_filename` | рендер ответа в UI |
| Запись `cpal`, `mono_resample`, `ensure_whisper_model`, `transcribe_local`, `request_transcription` | `src/voice.rs` |
| `apply_theme` + палитры (4 темы), токены `export global Theme` | `ui/app-window.slint` |
| `prompts/assistant.md` | `prompts/jarvis.md` (переработать под агента) |

## Данные во время выполнения

- `~/.local/share/vireon-assistant/settings.json` — настройки (модели, ключи, тема, голос)
- `~/.local/share/vireon-assistant/sessions.json` — история чатов
- `~/.local/share/vireon-assistant/memory.json` — долгосрочная память
- `~/.local/share/vireon-assistant/ggml-base.bin` — локальная модель whisper

## Сборка и проверки

- `cargo run --release` — запуск (нужны `pkg-config`, `libfontconfig1-dev`)
- `cargo test` — юнит-тесты (см. data.md, раздел 13)
