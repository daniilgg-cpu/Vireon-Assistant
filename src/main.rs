slint::include_modules!();

use slint::{ComponentHandle, Model, ModelRc, VecModel};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

#[derive(Clone)]
struct ModelCfg {
    name: String,
    id: String,
    url: String,
    key: String,
    keys: Vec<String>,
    key_idx: usize,
}

impl ModelCfg {
    fn from_info(m: &ModelInfo) -> Self {
        let keys: Vec<String> = m.keys.iter().map(|k| k.to_string()).collect();
        let id = {
            let s = m.id.trim();
            if s.is_empty() { m.name.to_string() } else { s.to_string() }
        };
        if keys.is_empty() {
            return Self {
                name: m.name.to_string(),
                id,
                url: m.url.to_string(),
                key: m.key.to_string(),
                keys,
                key_idx: 0,
            };
        }
        let idx = (m.key_index.max(0) as usize).min(keys.len() - 1);
        Self {
            name: m.name.to_string(),
            id,
            url: m.url.to_string(),
            key: keys[idx].clone(),
            keys,
            key_idx: idx,
        }
    }
}

fn normalize_endpoint(url: &str) -> String {
    let mut u = url.trim().to_string();
    if !u.starts_with("http://") && !u.starts_with("https://") {
        u = format!("http://{u}");
    }
    let u = u.trim_end_matches('/').to_string();
    if u.ends_with("/chat/completions") {
        u
    } else if u.ends_with("/v1") {
        format!("{u}/chat/completions")
    } else {
        format!("{u}/v1/chat/completions")
    }
}

fn normalize_models_endpoint(url: &str) -> String {
    let mut u = url.trim().to_string();
    if !u.starts_with("http://") && !u.starts_with("https://") {
        u = format!("http://{u}");
    }
    let mut u = u.trim_end_matches('/').to_string();
    if u.ends_with("/chat/completions") {
        u = u.trim_end_matches("/chat/completions").to_string();
    }
    if u.ends_with("/models") {
        u
    } else if u.ends_with("/v1") {
        format!("{u}/models")
    } else {
        format!("{u}/v1/models")
    }
}

static GEN_TEMPERATURE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static GEN_HASHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn gen_temperature() -> f32 {
    f32::from_bits(GEN_TEMPERATURE.load(std::sync::atomic::Ordering::SeqCst))
}

fn set_gen_options(temperature: f32, hashing: bool) {
    GEN_TEMPERATURE.store(
        temperature.to_bits(),
        std::sync::atomic::Ordering::SeqCst,
    );
    GEN_HASHING.store(hashing, std::sync::atomic::Ordering::SeqCst);
}

fn chat_request_body(
    cfg: &ModelCfg,
    messages: &[(String, String)],
    stream: bool,
    images: &[(String, String)],
) -> serde_json::Value {
    let t = gen_temperature();
    let mut msgs_json: Vec<serde_json::Value> = messages
        .iter()
        .map(|(role, content)| serde_json::json!({"role": role, "content": content}))
        .collect();
    if !images.is_empty() {
        if let Some(last) = msgs_json.iter_mut().rev().find(|m| m["role"] == "user") {
            let text = last["content"].as_str().unwrap_or_default().to_string();
            let mut parts = vec![serde_json::json!({"type": "text", "text": text})];
            for (mime, b64) in images {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:{mime};base64,{b64}")}
                }));
            }
            last["content"] = serde_json::Value::Array(parts);
        }
    }
    let mut body = serde_json::json!({
        "model": cfg.id,
        "messages": msgs_json,
        "stream": stream
    });
    if t > 0.0 {
        body["temperature"] = serde_json::json!(t);
    }
    body
}

fn request_error(e: ureq::Error) -> String {
    match e {
        ureq::Error::Status(code, r) => format!(
            "HTTP {code}: {}",
            r.into_string()
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>()
        ),
        ureq::Error::Transport(t) => format!("Сеть: {t}"),
    }
}

fn request_chat(
    cfg: &ModelCfg,
    messages: &[(String, String)],
    images: &[(String, String)],
) -> Result<String, String> {
    let hashing = GEN_HASHING.load(std::sync::atomic::Ordering::SeqCst);
    let key = if hashing && images.is_empty() {
        Some(cache_key(cfg, messages, gen_temperature()))
    } else {
        None
    };
    if let Some(k) = &key {
        if let Some(hit) = cache_lookup(k) {
            return Ok(hit);
        }
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(120))
        .timeout_write(Duration::from_secs(30))
        .build();
    let mut req = agent.post(&normalize_endpoint(&cfg.url));
    if !cfg.key.is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", cfg.key));
    }
    let resp = req
        .send_json(chat_request_body(cfg, messages, false, images))
        .map(|resp| {
            diag_log(&format!(
                "сервер ответил HTTP {} (stream=false)",
                resp.status()
            ));
            resp
        })
        .map_err(|e| {
            diag_log(&format!("HTTP-ошибка запроса: {e}"));
            request_error(e)
        })?;
    let v: serde_json::Value = resp.into_json().map_err(|e| e.to_string())?;
    let answer = v["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "Неожиданный формат ответа".to_string())?;
    if let Some(k) = &key {
        cache_store(k, &answer);
    }
    Ok(answer)
}

fn post_chat(
    cfg: &ModelCfg,
    messages: &[(String, String)],
    stream: bool,
    images: &[(String, String)],
) -> Result<ureq::Response, String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(120))
        .timeout_write(Duration::from_secs(30))
        .build();
    let mut req = agent.post(&normalize_endpoint(&cfg.url));
    if !cfg.key.is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", cfg.key));
    }
    req.send_json(chat_request_body(cfg, messages, stream, images))
        .map(|resp| {
            diag_log(&format!(
                "сервер ответил HTTP {} (stream={stream})",
                resp.status()
            ));
            resp
        })
        .map_err(|e| {
            diag_log(&format!("HTTP-ошибка запроса: {e}"));
            request_error(e)
        })
}

fn read_sse_lines(
    reader: std::io::BufReader<impl std::io::Read>,
    acc: &std::sync::Mutex<String>,
    mut on_chunk: impl FnMut(),
) -> Result<(), String> {
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        let line = line.trim();
        if !line.starts_with("data:") {
            continue;
        }
        let data = line[5..].trim();
        if data == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else {
            continue;
        };
        let Some(chunk) = v["choices"][0]["delta"]["content"].as_str() else {
            continue;
        };
        if chunk.is_empty() {
            continue;
        }
        {
            let mut a = acc.lock().unwrap();
            a.push_str(chunk);
        }
        on_chunk();
    }
    Ok(())
}

fn request_chat_stream(
    cfg: &ModelCfg,
    messages: &[(String, String)],
    images: &[(String, String)],
    acc: &std::sync::Mutex<String>,
    _send_idx: usize,
    ui_weak: &slint::Weak<AppWindow>,
    rendered: &Arc<std::sync::atomic::AtomicBool>,
) -> Result<String, String> {
    let resp = post_chat(cfg, messages, true, images)?;
    let reader = std::io::BufReader::new(resp.into_reader());
    read_sse_lines(reader, acc, || {
        let full = acc.lock().unwrap().clone();
        let ui_w = ui_weak.clone();
        let rendered = rendered.clone();
        let _ = slint::invoke_from_event_loop(move || {
                let Some(ui) = ui_w.upgrade() else { return };
                let model = ui.get_chat_history();
                let Some(vm) = model.as_any().downcast_ref::<VecModel<ChatMsg>>() else {
                    return;
                };
                let msg = ChatMsg {
                    role: "assistant".into(),
                    blocks: parse_markdown(&full),
                };
                if rendered.swap(true, std::sync::atomic::Ordering::SeqCst) {
                    if let Some(last) = vm.row_count().checked_sub(1) {
                        vm.set_row_data(last, msg);
                    }
                } else {
                    vm.push(msg);
                }
            });
    })?;
    let answer = acc.lock().unwrap().clone();
    if answer.trim().is_empty() {
        return Err("Пустой ответ модели".to_string());
    }
    Ok(answer)
}

fn rotate_step(keys_len: usize, current: usize) -> usize {
    if keys_len == 0 {
        0
    } else {
        (current + 1) % keys_len
    }
}

type KeySwitch<'a> = &'a mut dyn FnMut(usize, String);

fn request_chat_keys(
    cfg: &ModelCfg,
    messages: &[(String, String)],
    images: &[(String, String)],
    on_switch: KeySwitch,
) -> Result<String, String> {
    if cfg.keys.len() <= 1 {
        return request_chat(cfg, messages, images);
    }
    let start = cfg.key_idx.min(cfg.keys.len() - 1);
    let mut idx = start;
    let mut last_err = String::new();
    for _ in 0..cfg.keys.len() {
        if idx != cfg.key_idx {
            on_switch(idx, cfg.keys[idx].clone());
        }
        let mut c = cfg.clone();
        c.key_idx = idx;
        c.key = cfg.keys[idx].clone();
        match request_chat(&c, messages, images) {
            Ok(a) => return Ok(a),
            Err(e) => {
                last_err = e;
                idx = rotate_step(cfg.keys.len(), idx);
            }
        }
    }
    Err(last_err)
}

fn request_chat_stream_keys(
    cfg: &ModelCfg,
    messages: &[(String, String)],
    images: &[(String, String)],
    acc: &std::sync::Mutex<String>,
    send_idx: usize,
    ui_weak: &slint::Weak<AppWindow>,
    rendered: &Arc<std::sync::atomic::AtomicBool>,
    on_switch: KeySwitch,
) -> Result<String, String> {
    if cfg.keys.len() <= 1 {
        return request_chat_stream(cfg, messages, images, acc, send_idx, ui_weak, rendered);
    }
    let start = cfg.key_idx.min(cfg.keys.len() - 1);
    let mut idx = start;
    let mut last_err = String::new();
    for _ in 0..cfg.keys.len() {
        if idx != cfg.key_idx {
            on_switch(idx, cfg.keys[idx].clone());
        }
        let mut c = cfg.clone();
        c.key_idx = idx;
        c.key = cfg.keys[idx].clone();
        match request_chat_stream(&c, messages, images, acc, send_idx, ui_weak, rendered) {
            Ok(a) => return Ok(a),
            Err(e) => {
                if !acc.lock().unwrap().trim().is_empty() {
                    return Err(e);
                }
                last_err = e;
                idx = rotate_step(cfg.keys.len(), idx);
            }
        }
    }
    Err(last_err)
}

thread_local! {
    static KEY_TOAST_TIMER: std::cell::RefCell<Option<slint::Timer>> =
        std::cell::RefCell::new(None);
}

fn diag_log(msg: &str) {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    eprintln!("[vireon {stamp}] {msg}");
    if let Some(home) = std::env::var_os("HOME") {
        let path = PathBuf::from(home).join(".local/share/vireon-assistant/diag.log");
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = writeln!(f, "[{stamp}] {msg}");
        }
    }
}

static GEN_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn start_gen_status_timer(ui_weak: slint::Weak<AppWindow>) {
    let my = GEN_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
    let start = std::time::Instant::now();
    thread::spawn(move || {
        for _ in 0..600 {
            thread::sleep(Duration::from_secs(1));
            if GEN_SEQ.load(std::sync::atomic::Ordering::SeqCst) != my {
                return;
            }
            let secs = start.elapsed().as_secs();
            let ui_weak = ui_weak.clone();
            let _ = slint::invoke_from_event_loop(move || {
                let Some(ui) = ui_weak.upgrade() else {
                    return;
                };
                if !ui.get_generating() {
                    return;
                }
                let mut msg = trf(
                    "Жду ответ модели… {} с",
                    "Waiting for model reply… {} s",
                    &[&secs],
                );
                if secs >= 45 {
                    msg.push_str(" · ");
                    msg.push_str(&trs(
                        "сервер модели долго не отвечает (если он на той же GPU, что ComfyUI — он ждёт VRAM)",
                        "the model server is slow to reply (if it shares the GPU with ComfyUI, it may be waiting for VRAM)",
                    ));
                }
                ui.set_status(msg.into());
            });
        }
    });
}

fn persist_active_key(
    ui_weak: &slint::Weak<AppWindow>,
    settings: &Arc<Mutex<AppSettings>>,
    name: &str,
    idx: usize,
    key: &str,
) {
    let name = name.to_string();
    let key = key.to_string();
    let settings = settings.clone();
    let ui_weak = ui_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        let Some(ui) = ui_weak.upgrade() else {
            return;
        };
        let model_rc = ui.get_connected_models();
        let Some(vm) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>() else {
            return;
        };
        for i in 0..vm.row_count() {
            let Some(mut row) = vm.row_data(i) else {
                continue;
            };
            if row.name.as_str() == name {
                row.key_index = idx as i32;
                row.key = key.clone().into();
                vm.set_row_data(i, row);
                break;
            }
        }
        let mut st = settings.lock().unwrap();
        sync_models_settings(&vm, &mut st);
        save_settings(&st);
        drop(st);
        ui.set_key_toast_text(trf(
            "Ошибка генерации — переключён на другой API-ключ (№{})",
            "Generation error — switched to another API key (#{})",
            &[&(idx + 1)],
        ).into());
        ui.set_key_toast_visible(true);
        let ui2 = ui_weak.clone();
        KEY_TOAST_TIMER.with(|t| {
            let mut t = t.borrow_mut();
            let timer = t.get_or_insert_with(slint::Timer::default);
            timer.start(
                slint::TimerMode::SingleShot,
                std::time::Duration::from_secs(4),
                move || {
                    if let Some(ui) = ui2.upgrade() {
                        ui.set_key_toast_visible(false);
                    }
                },
            );
        });
    });
}

fn fetch_models(base: &str, key: &str) -> Result<Vec<String>, String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(30))
        .timeout_write(Duration::from_secs(10))
        .build();
    let url = normalize_models_endpoint(base);
    let mut req = agent.get(&url);
    if !key.is_empty() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    let resp = req.call().map_err(|e| match e {
        ureq::Error::Status(code, r) => format!(
            "HTTP {code}: {}",
            r.into_string()
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>()
        ),
        ureq::Error::Transport(t) => format!("Сеть: {t}"),
    })?;
    let v: serde_json::Value = resp.into_json().map_err(|e| e.to_string())?;

    let mut names: Vec<String> = Vec::new();
    if let Some(data) = v["data"].as_array() {
        for m in data {
            if let Some(id) = m["id"].as_str() {
                names.push(id.to_string());
            }
        }
    }
    if names.is_empty() {
        if let Some(data) = v["models"].as_array() {
            for m in data {
                if let Some(id) = m["name"].as_str() {
                    names.push(id.to_string());
                } else if let Some(id) = m["id"].as_str() {
                    names.push(id.to_string());
                } else if let Some(s) = m.as_str() {
                    names.push(s.to_string());
                }
            }
        } else if let Some(data) = v.as_array() {
            for m in data {
                if let Some(s) = m.as_str() {
                    names.push(s.to_string());
                } else if let Some(id) = m["id"].as_str() {
                    names.push(id.to_string());
                } else if let Some(n) = m["name"].as_str() {
                    names.push(n.to_string());
                }
            }
        }
    }
    if names.is_empty() {
        Err("Список моделей пуст или в неожиданном формате".to_string())
    } else {
        Ok(names)
    }
}

fn inline_clean(s: &str) -> String {
    s.replace("**", "").replace('`', "").replace("__", "")
}

fn flush_para(para: &mut Vec<String>, out: &mut Vec<Block>) {
    if !para.is_empty() {
        out.push(Block {
            kind: 0,
            text: para.join("\n").into(),
            lang: "".into(),
            filename: "".into(),
            code_lines: empty_code_lines(),
        });
        para.clear();
    }
}

fn push_text_blocks(s: &str, out: &mut Vec<Block>) {
    let mut para: Vec<String> = Vec::new();
    for line in s.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush_para(&mut para, out);
            continue;
        }
        if trimmed.starts_with("[📎 ") && trimmed.ends_with(']') {
            flush_para(&mut para, out);
            let inner = &trimmed["[📎 ".len()..trimmed.len() - 1];
            let (name, meta) = match inner.rfind(" (") {
                Some(pos) => (
                    inner[..pos].to_string(),
                    inner[pos + 2..].trim_end_matches(')').to_string(),
                ),
                None => (inner.to_string(), String::new()),
            };
            out.push(Block {
                kind: 4,
                text: name.into(),
                lang: "".into(),
                filename: meta.into(),
                code_lines: empty_code_lines(),
            });
            continue;
        }
        let after = trimmed.trim_start_matches('#');
        let hashes = trimmed.len() - after.len();
        if hashes >= 1 && hashes <= 6 && after.starts_with(' ') {
            flush_para(&mut para, out);
            out.push(Block {
                kind: 2,
                text: inline_clean(after.trim()).into(),
                lang: "".into(),
                filename: "".into(),
                code_lines: empty_code_lines(),
            });
            continue;
        }
        if trimmed.starts_with("- ") || trimmed.starts_with("* ") || trimmed.starts_with("+ ") {
            para.push(format!("•  {}", inline_clean(&trimmed[2..])));
            continue;
        }
        if let Some(pos) = trimmed.find(['.', ')']) {
            if pos > 0
                && pos <= 3
                && trimmed[..pos].chars().all(|c| c.is_ascii_digit())
                && trimmed[pos + 1..].starts_with(' ')
            {
                para.push(format!("•  {}", inline_clean(&trimmed[pos + 2..])));
                continue;
            }
        }
        para.push(inline_clean(trimmed));
    }
    flush_para(&mut para, out);
}

fn looks_like_filename(token: &str) -> bool {
    let t = token.trim_matches('"').trim_matches('\'');
    if t.is_empty() || t.len() > 100 {
        return false;
    }
    if t.contains('/') || t.contains('\\') || t.contains('<') {
        return false;
    }
    let Some(dot) = t.rfind('.') else {
        return false;
    };
    let (stem, ext) = t.split_at(dot);
    let ext = &ext[1..];
    !stem.is_empty()
        && !ext.is_empty()
        && ext.len() <= 10
        && stem.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
        && ext.chars().all(|c| c.is_ascii_alphanumeric())
        && [
            "py", "rs", "js", "ts", "jsx", "tsx", "html", "htm", "css", "scss", "json", "toml",
            "yaml", "yml", "xml", "md", "txt", "sh", "bash", "zsh", "c", "h", "cpp", "hpp",
            "cc", "cxx", "java", "kt", "kts", "go", "rb", "php", "sql", "ini", "cfg", "conf",
            "env", "csv", "svg", "vue", "svelte", "gradle", "properties", "bat", "cmd", "ps1",
            "pl", "lua", "r", "swift", "dart", "ex", "exs", "hs", "clj", "scala", "groovy",
            "cmake", "mk", "lock", "proto", "asm", "v", "sv", "f90", "pas", "cs", "fs",
        ]
        .contains(&ext.to_ascii_lowercase().as_str())
}

fn fence_parts(info: &str) -> (String, Option<String>) {
    let mut tokens = info.split_whitespace();
    let first = tokens.next().unwrap_or("").to_string();
    let mut lang = first.clone();
    let mut filename = None;
    if let Some((l, f)) = first.split_once(':') {
        if !l.is_empty()
            && l.chars().all(|c| c.is_ascii_alphanumeric())
            && looks_like_filename(f.trim_matches('"').trim_matches('\''))
        {
            lang = l.to_string();
            filename = Some(f.trim_matches('"').trim_matches('\'').to_string());
            return (lang, filename);
        }
    }
    for t in tokens {
        if looks_like_filename(t) {
            filename = Some(t.trim_matches('"').trim_matches('\'').to_string());
            break;
        }
    }
    if filename.is_none() && looks_like_filename(&first) {
        filename = Some(first.clone());
        lang = String::new();
    }
    (lang, filename)
}

fn comment_filename(code: &str) -> Option<String> {
    let first = code.lines().next()?.trim();
    let stripped = if let Some(s) = first.strip_prefix("<!--").and_then(|s| s.strip_suffix("-->")) {
        s
    } else if let Some(s) = first.strip_prefix("/*").and_then(|s| s.strip_suffix("*/")) {
        s
    } else if let Some(s) = first.strip_prefix("//") {
        s
    } else if let Some(s) = first.strip_prefix('#') {
        s
    } else {
        return None;
    };
    let token = stripped.trim().split_whitespace().next()?;
    if looks_like_filename(token) {
        Some(token.trim_matches('"').trim_matches('\'').to_string())
    } else {
        None
    }
}

fn parse_markdown(src: &str) -> ModelRc<Block> {
    let mut out: Vec<Block> = Vec::new();
    let mut trailing: Option<String> = None;
    for (i, seg) in src.split("```").enumerate() {
        if i % 2 == 1 {
            let mut lines = seg.splitn(2, '\n');
            let info = lines.next().unwrap_or("").trim().to_string();
            let code = lines.next().unwrap_or("").trim_end().to_string();
            let (mut lang, mut filename) = fence_parts(&info);
            if filename.is_none() {
                filename = comment_filename(&code);
            }
            if filename.is_none() {
                filename = trailing.take();
            } else {
                trailing = None;
            }
            if filename.is_none() {
                filename = Some(default_filename(&lang));
            }
            if filename.is_some() && lang.is_empty() {
                lang = "код".into();
            }
            let code_lines = highlight_code(&code, &lang);
            out.push(Block {
                kind: 1,
                text: code.into(),
                lang: lang.into(),
                filename: filename.unwrap_or_default().into(),
                code_lines: ModelRc::from(Rc::new(VecModel::from(code_lines))),
            });
        } else {
            trailing = if seg.trim().is_empty() {
                trailing
            } else {
                trailing_filename(seg)
            };
            push_text_blocks(seg, &mut out);
        }
    }
    ModelRc::from(Rc::new(VecModel::from(out)))
}

fn trailing_filename(text: &str) -> Option<String> {
    let last = text.lines().rev().find(|l| !l.trim().is_empty())?.trim();
    let t = last
        .trim_end_matches(':')
        .trim()
        .trim_start_matches('*')
        .trim_end_matches('*')
        .trim_matches('`')
        .trim()
        .to_string();
    if t.split_whitespace().count() == 1 && looks_like_filename(&t) {
        Some(t)
    } else {
        None
    }
}

fn default_filename(lang: &str) -> String {
    let ext = match lang.trim().to_ascii_lowercase().as_str() {
        "python" | "py" | "python3" => "py",
        "rust" | "rs" => "rs",
        "javascript" | "js" | "node" => "js",
        "typescript" | "ts" => "ts",
        "html" | "htm" => "html",
        "css" => "css",
        "scss" => "scss",
        "json" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yml",
        "xml" => "xml",
        "markdown" | "md" => "md",
        "bash" | "sh" | "shell" | "zsh" => "sh",
        "powershell" | "ps1" => "ps1",
        "bat" | "cmd" => "bat",
        "c" => "c",
        "h" => "h",
        "cpp" | "c++" | "cc" | "cxx" => "cpp",
        "hpp" => "hpp",
        "java" => "java",
        "kotlin" | "kt" => "kt",
        "go" | "golang" => "go",
        "ruby" | "rb" => "rb",
        "php" => "php",
        "sql" => "sql",
        "swift" => "swift",
        "dart" => "dart",
        "lua" => "lua",
        "csharp" | "cs" | "c#" => "cs",
        "slint" => "slint",
        "ini" => "ini",
        "csv" => "csv",
        "svg" => "svg",
        "jsx" => "jsx",
        "tsx" => "tsx",
        _ => "txt",
    };
    format!("code.{ext}")
}

fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .filter(|c| !c.is_control() && *c != '/' && *c != '\\')
        .collect();
    cleaned.trim_matches('.').to_string()
}

fn downloads_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        for name in ["Downloads", "Загрузки"] {
            let dir = home.join(name);
            if dir.is_dir() {
                return dir;
            }
        }
        let dir = home.join("Downloads");
        if std::fs::create_dir_all(&dir).is_ok() {
            return dir;
        }
        return home;
    }
    PathBuf::from(".")
}

fn ask_dir_path() -> Option<PathBuf> {
    if let Ok(out) = Command::new("zenity")
        .args([
            "--file-selection",
            "--directory",
            "--title=Выбор папки проекта",
        ])
        .output()
    {
        if out.status.success() {
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
            return None;
        }
    }
    if let Ok(out) = Command::new("kdialog")
        .args(["--getexistingdirectory", std::env::var("HOME").unwrap_or_default().as_str()])
        .output()
    {
        if out.status.success() {
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
        }
    }
    None
}

fn ask_open_file_path() -> Option<PathBuf> {
    if let Ok(out) = Command::new("zenity")
        .args(["--file-selection", "--title=Прикрепить файл"])
        .output()
    {
        if out.status.success() {
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
            return None;
        }
    }
    if let Ok(out) = Command::new("kdialog")
        .args([
            "--getopenfilename",
            std::env::var("HOME").unwrap_or_default().as_str(),
        ])
        .output()
    {
        if out.status.success() {
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
        }
    }
    None
}

fn ask_save_path(fname: &str) -> Option<PathBuf> {
    let suggested = downloads_dir().join(fname);
    if let Ok(out) = Command::new("zenity")
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            format!("--filename={}", suggested.display()).as_str(),
            "--title=Сохранить файл",
        ])
        .output()
    {
        if out.status.success() {
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
            return None;
        }
    }
    if let Ok(out) = Command::new("kdialog")
        .args([
            "--getsavefilename",
            suggested.display().to_string().as_str(),
            "*",
        ])
        .output()
    {
        if out.status.success() {
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
            return None;
        }
    }
    let mut target = downloads_dir().join(fname);
    let stem = target
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let ext = target
        .extension()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let mut n = 1;
    while target.exists() {
        target = if ext.is_empty() {
            downloads_dir().join(format!("{stem} ({n})"))
        } else {
            downloads_dir().join(format!("{stem} ({n}).{ext}"))
        };
        n += 1;
    }
    Some(target)
}

fn normalize_audio_endpoint(url: &str) -> String {
    let mut u = url.trim().to_string();
    if !u.starts_with("http://") && !u.starts_with("https://") {
        u = format!("http://{u}");
    }
    let mut u = u.trim_end_matches('/').to_string();
    if u.ends_with("/chat/completions") {
        u = u.trim_end_matches("/chat/completions").to_string();
    }
    if u.ends_with("/audio/transcriptions") {
        u
    } else if u.ends_with("/v1") {
        format!("{u}/audio/transcriptions")
    } else {
        format!("{u}/v1/audio/transcriptions")
    }
}

fn phrase_intent(text: &str) -> i32 {
    let t = text.to_lowercase();
    let words: Vec<&str> = t
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let greeting = words.iter().any(|w| {
        ["привет", "здравств", "хай"].iter().any(|g| w.starts_with(g))
            || ["hello", "hi", "hey"].contains(w)
    }) || [
        "доброе утро",
        "добрый день",
        "добрый вечер",
        "доброй ночи",
        "good morning",
        "good evening",
    ]
    .iter()
    .any(|g| t.contains(g));
    if greeting {
        return 1;
    }
    let action = words.iter().any(|w| {
        [
            "включи",
            "запусти",
            "открой",
            "закрой",
            "выключи",
            "сделай",
            "найди",
            "поставь",
            "загрузи",
            "сохрани",
            "удали",
            "переключ",
            "открыва",
            "open",
            "launch",
            "start",
            "run",
            "close",
        ]
        .iter()
        .any(|g| w.starts_with(g))
    });
    if action {
        2
    } else {
        0
    }
}

fn tts_endpoint(url: &str) -> String {
    let mut u = url.trim().to_string();
    if !u.starts_with("http://") && !u.starts_with("https://") {
        u = format!("http://{u}");
    }
    let u = u.trim_end_matches('/').to_string();
    if u.ends_with("/audio/speech") {
        return u;
    }
    if u.ends_with("/v1") {
        format!("{u}/audio/speech")
    } else {
        format!("{u}/v1/audio/speech")
    }
}

fn tts_install_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("VIREON_TTS_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(d));
    }
    if let Some(d) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(d).join("vireon-assistant/tts"));
    }
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(h).join(".local/share/vireon-assistant/tts"));
    }
    None
}

fn tts_set_status(ui: &slint::Weak<AppWindow>, msg: String) {
    let _ = ui.upgrade_in_event_loop(move |u| u.set_tts_status(msg.into()));
}

fn tts_set_busy(ui: &slint::Weak<AppWindow>, busy: bool) {
    let _ = ui.upgrade_in_event_loop(move |u| u.set_tts_busy(busy));
}

fn tts_set_progress(ui: &slint::Weak<AppWindow>, value: f32) {
    let _ = ui.upgrade_in_event_loop(move |u| u.set_tts_progress(value));
}

fn last_log_percent(path: &Path) -> Option<i32> {
    let data = std::fs::read(path).ok()?;
    let from = data.len().saturating_sub(8192);
    let text = String::from_utf8_lossy(&data[from..]).replace('\r', "\n");
    for line in text.lines().rev() {
        if line.contains("Fetching") && line.contains("files:") {
            if let Some(v) = parse_percent_in(line) {
                return Some(v);
            }
        }
    }
    for line in text.lines().rev() {
        if let Some(v) = parse_percent_in(line) {
            return Some(v);
        }
    }
    None
}

fn parse_percent_in(line: &str) -> Option<i32> {
    let bytes = line.as_bytes();
    for i in (0..bytes.len()).rev() {
        if bytes[i] == b'%' {
            let mut j = i;
            while j > 0 && bytes[j - 1].is_ascii_digit() && i - j < 3 {
                j -= 1;
            }
            if j < i {
                if let Ok(v) = line[j..i].parse::<i32>() {
                    if (0..=100).contains(&v) {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

fn remove_hf_locks(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.filter_map(|e| e.ok()) {
        let p = e.path();
        if p.is_dir() {
            remove_hf_locks(&p);
        } else if p.extension().map(|x| x == "lock").unwrap_or(false) {
            let _ = std::fs::remove_file(&p);
        }
    }
}

fn disk_free_bytes(path: &Path) -> Option<u64> {
    let out = Command::new("df")
        .args(["--output=avail", "-B1"])
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines().nth(1)?.trim().parse::<u64>().ok()
}

fn gb_str(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / 1e9)
}

fn tts_repair_models(repo: &Path, ui: &slint::Weak<AppWindow>) -> bool {
    let models_dir = repo.join("models");
    let mut repaired = false;
    if models_dir.join(".cache").exists() {
        remove_hf_locks(&models_dir.join(".cache"));
    }
    if let Ok(rd) = std::fs::read_dir(&models_dir) {
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() && p.join(".cache").exists() {
                remove_hf_locks(&p.join(".cache"));
            }
            if p.is_dir() && p.join("config.json").exists() && !model_dir_complete(&p) {
                let name = e.file_name().to_string_lossy().to_string();
                tts_set_status(
                    ui,
                    trf(
                        "Найдена неполная модель {} — перекачиваю...",
                        "Found incomplete model {} — re-downloading...",
                        &[&name],
                    ),
                );
                let _ = std::fs::remove_dir_all(&p);
                repaired = true;
            }
        }
    }
    repaired
}

fn run_install_sh(repo: &Path, ui: &slint::Weak<AppWindow>) -> bool {
    let need_download = find_model_dir(&repo.join("models"), "VoiceDesign").is_none()
        || find_model_dir(&repo.join("models"), "Base").is_none();
    if need_download {
        if let Some(free) = disk_free_bytes(repo) {
            const NEED: u64 = 9_000_000_000;
            if free < NEED {
                let free_gb = gb_str(free);
                let path_str = repo.display().to_string();
                tts_set_busy(ui, false);
                tts_set_progress(ui, 0.0);
                tts_set_status(
                    ui,
                    trf(
                        "Недостаточно места: нужно ~9 ГБ, свободно {} ГБ на {}. Освободите место или задайте VIREON_TTS_DIR=/путь/на/другом/диске и переустановите",
                        "Not enough disk space: need ~9 GB, only {} GB free on {}. Free up space or set VIREON_TTS_DIR=/path/on/another/disk and reinstall",
                        &[&free_gb, &path_str],
                    ),
                );
                return false;
            }
        }
    }
    let log_path = repo.join("install.log");
    let _ = std::fs::write(&log_path, b"");
    let mut cmd = Command::new("bash");
    cmd.args([
        "-c",
        "set -o pipefail; stdbuf -oL -eL bash deploy/install.sh 2>&1 | tee install.log",
    ])
    .current_dir(repo)
    .stdout(std::process::Stdio::inherit())
    .stderr(std::process::Stdio::inherit());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => {
            tts_set_busy(ui, false);
            tts_set_status(
                ui,
                trs(
                    "Не удалось запустить deploy/install.sh",
                    "Failed to run deploy/install.sh",
                ),
            );
            return false;
        }
    };
    let mut installed_ok = false;
    let mut tick = 0u32;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                installed_ok = status.success();
                break;
            }
            Ok(None) => {
                thread::sleep(Duration::from_secs(1));
                tick += 1;
                if let Some(p) = last_log_percent(&log_path) {
                    tts_set_progress(ui, p as f32 / 100.0);
                }
                if tick % 2 == 0 {
                    let tail = log_tail(&log_path, 1, 120);
                    if !tail.is_empty() {
                        tts_set_status(ui, trf("Установка: {}", "Installing: {}", &[&tail]));
                    }
                }
            }
            Err(_) => break,
        }
    }
    if installed_ok {
        tts_set_progress(ui, 1.0);
    } else {
        tts_set_busy(ui, false);
        tts_set_progress(ui, 0.0);
        tts_set_status(
            ui,
            trs(
                "Ошибка установки — смотрите лог tts/qwen3-tts-server/install.log",
                "Install failed — see tts/qwen3-tts-server/install.log",
            ),
        );
    }
    installed_ok
}

fn log_tail(path: &Path, lines_n: usize, max_chars: usize) -> String {
    let data = std::fs::read(path).unwrap_or_default();
    let text = String::from_utf8_lossy(&data).replace('\r', "\n");
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let from = lines.len().saturating_sub(lines_n);
    let mut tail = lines[from..].join(" | ");
    let chars: Vec<char> = tail.chars().collect();
    if chars.len() > max_chars {
        tail = chars[chars.len() - max_chars..].iter().collect();
    }
    tail
}

fn repo_voice_refs() -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("voice-references");
    if manifest.is_dir() {
        return Some(manifest);
    }
    let cwd = std::env::current_dir().ok()?.join("voice-references");
    if cwd.is_dir() {
        return Some(cwd);
    }
    None
}

fn sync_voice_references(dest: &Path) {
    let Some(src) = repo_voice_refs() else {
        return;
    };
    let _ = std::fs::create_dir_all(dest);
    if let Ok(rd) = std::fs::read_dir(&src) {
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let Some(name) = p.file_name() else { continue };
            if name == "README.md" {
                continue;
            }
            let target = dest.join(name);
            let need = match (std::fs::metadata(&p), std::fs::metadata(&target)) {
                (Ok(s), Ok(t)) => s.len() != t.len() || s.modified().ok() > t.modified().ok(),
                (Ok(_), Err(_)) => true,
                _ => false,
            };
            if need {
                let _ = std::fs::copy(&p, &target);
            }
        }
    }
}

fn first_voice_name(dir: &Path) -> Option<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().map(|x| x == "wav").unwrap_or(false))
        .filter_map(|e| {
            e.path()
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
        })
        .collect();
    names.sort();
    names.into_iter().next()
}

fn model_dir_complete(dir: &Path) -> bool {
    if !dir.join("config.json").exists() {
        return false;
    }
    if dir.join("model.safetensors").exists() || dir.join("pytorch_model.bin").exists() {
        return true;
    }
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok()).any(|e| {
                e.path()
                    .file_name()
                    .map(|n| n.to_string_lossy().ends_with(".safetensors"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

fn find_model_dir(models_dir: &Path, needle: &str) -> Option<String> {
    let mut names: Vec<String> = std::fs::read_dir(models_dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .filter(|e| model_dir_complete(&e.path()))
        .filter(|e| {
            e.path()
                .file_name()
                .map(|n| n.to_string_lossy().contains(needle))
                .unwrap_or(false)
        })
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    names.sort();
    names.into_iter().next()
}

fn upsert_env_var(path: &Path, key: &str, value: &str) {
    let content = std::fs::read_to_string(path).unwrap_or_default();
    let mut lines: Vec<String> = content
        .lines()
        .filter(|l| !l.trim_start().starts_with(&format!("{key}=")))
        .map(|l| l.to_string())
        .collect();
    lines.push(format!("{key}={value}"));
    let mut out = lines.join("\n");
    if !out.ends_with('\n') {
        out.push('\n');
    }
    let _ = std::fs::write(path, out);
}

fn fnv1a_str(data: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in data.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn phrase_cache_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join(".local/share/vireon-assistant/phrase-cache");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn strip_code_blocks(text: &str) -> String {
    let mut out = String::new();
    let mut in_fence = false;
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("```") {
            in_fence = !in_fence;
            out.push('\n');
            continue;
        }
        if !in_fence {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in strip_code_blocks(text).chars() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | '…' | ';' | '\n') {
            parts.push(std::mem::take(&mut cur));
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    let short = |s: &str| s.trim().chars().count() < 24;
    let mut merged: Vec<String> = Vec::new();
    for p in parts {
        if !merged.is_empty() && (short(merged.last().unwrap()) || short(&p)) {
            merged.last_mut().unwrap().push_str(&p);
        } else {
            merged.push(p);
        }
    }
    merged
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn sentence_end_byte(text: &str) -> Option<usize> {
    let mut end = None;
    for (idx, b) in text.bytes().enumerate() {
        if matches!(b, b'.' | b'!' | b'?' | b'\n' | b';') {
            end = Some(idx + 1);
        }
    }
    end
}

static COMFY_UPLOADS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, String>>,
> = std::sync::OnceLock::new();

fn comfy_base(settings: &AppSettings) -> Option<String> {
    let base = settings.tts_url.trim().trim_end_matches('/').to_string();
    if base.is_empty() {
        None
    } else {
        Some(base)
    }
}

fn comfy_reference_files(settings: &AppSettings) -> Option<(PathBuf, String)> {
    let voice = if settings.tts_voice.trim().is_empty() {
        let mut name =
            tts_install_dir().and_then(|d| first_voice_name(&d.join("voice-references")));
        if name.is_none() {
            name = first_voice_name(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("voices"));
        }
        name?
    } else {
        settings.tts_voice.trim().to_string()
    };
    let wav_name = format!("{voice}.wav");
    let mut dirs = Vec::new();
    if let Some(d) = tts_install_dir() {
        dirs.push(d.join("voice-references"));
    }
    dirs.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("voices"));
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("voices"));
    }
    let wav = dirs
        .iter()
        .map(|d| d.join(&wav_name))
        .find(|p| p.exists())?;
    let txt = wav.with_extension("txt");
    let text = std::fs::read_to_string(&txt).unwrap_or_default();
    Some((wav, text.trim().to_string()))
}

fn comfy_upload_reference(base: &str, path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    let key = format!(
        "{}|{}|{}|{:?}",
        base,
        path.display(),
        meta.len(),
        meta.modified().ok()
    );
    let cache =
        COMFY_UPLOADS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(v) = map.get(&key) {
            return Some(v.clone());
        }
    }
    let data = std::fs::read(path).ok()?;
    let name = path.file_name()?.to_string_lossy().to_string();
    let boundary = "VireonAssistantFormBoundary7d1a2c";
    let mut body = Vec::with_capacity(data.len() + 256);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&data);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let resp = ureq::post(&format!("{base}/upload/image"))
        .set(
            "Content-Type",
            &format!("multipart/form-data; boundary={boundary}"),
        )
        .timeout(Duration::from_secs(120))
        .send_bytes(&body)
        .ok()?;
    let json: serde_json::Value = serde_json::from_reader(resp.into_reader()).ok()?;
    let uploaded = json.get("name")?.as_str()?.to_string();
    if let Ok(mut map) = cache.lock() {
        map.insert(key, uploaded.clone());
    }
    Some(uploaded)
}

fn comfy_synthesize(text: &str, settings: &AppSettings) -> Option<PathBuf> {
    let base = comfy_base(settings)?;
    let model_size = if settings.tts_model.contains("0.6") {
        "0.6B"
    } else {
        "1.7B"
    };
    let voice = settings.tts_voice.trim().to_string();
    let prompt = if voice.ends_with(".pt") {
        serde_json::json!({
            "2": {"class_type": "AILab_Qwen3TTSVoiceClone", "inputs": {
                "target_text": text,
                "model_size": model_size,
                "language": "Russian",
                "voice": ["4", 0],
                "reference_text": "",
                "x_vector_only": false,
                "unload_models": false,
                "seed": -1
            }},
            "3": {"class_type": "SaveAudio", "inputs": {
                "audio": ["2", 0], "filename_prefix": "vireon-tts"
            }},
            "4": {"class_type": "AILab_Qwen3TTSLoadVoice", "inputs": {"voice_name": voice}}
        })
    } else {
        let (ref_path, ref_text) = comfy_reference_files(settings)?;
        let uploaded = comfy_upload_reference(&base, &ref_path)?;
        let ref_text_input: serde_json::Value = if ref_text.is_empty() {
            serde_json::json!(["4", 0])
        } else {
            serde_json::json!(ref_text)
        };
        let mut p = serde_json::json!({
            "1": {"class_type": "LoadAudio", "inputs": {"audio": uploaded}},
            "2": {"class_type": "AILab_Qwen3TTSVoiceClone", "inputs": {
                "target_text": text,
                "model_size": model_size,
                "language": "Russian",
                "reference_audio": ["1", 0],
                "reference_text": ref_text_input,
                "x_vector_only": false,
                "unload_models": false,
                "seed": -1
            }},
            "3": {"class_type": "SaveAudio", "inputs": {
                "audio": ["2", 0], "filename_prefix": "vireon-tts"
            }}
        });
        if ref_text.is_empty() {
            p["4"] = serde_json::json!({
                "class_type": "AILab_Qwen3TTSWhisperSTT",
                "inputs": {
                    "audio": ["1", 0],
                    "model_size": "base",
                    "language": "ru",
                    "unload_models": false
                }
            });
        }
        p
    };
    let body = serde_json::json!({"prompt": prompt, "client_id": "vireon-assistant"});
    let resp = ureq::post(&format!("{base}/prompt"))
        .timeout(Duration::from_secs(30))
        .send_json(body)
        .ok()?;
    let json: serde_json::Value = serde_json::from_reader(resp.into_reader()).ok()?;
    let prompt_id = json.get("prompt_id")?.as_str()?.to_string();
    for _ in 0..300 {
        thread::sleep(Duration::from_secs(1));
        let Ok(resp) = ureq::get(&format!("{base}/history/{prompt_id}"))
            .timeout(Duration::from_secs(15))
            .call()
        else {
            continue;
        };
        let hist: serde_json::Value = match serde_json::from_reader(resp.into_reader()) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let Some(entry) = hist.get(&prompt_id) else {
            continue;
        };
        let done = entry
            .pointer("/status/completed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if !done {
            continue;
        }
        if entry.pointer("/status/status_str").and_then(|v| v.as_str()) == Some("error") {
            return None;
        }
        let audio = entry
            .pointer("/outputs/3/audio")?
            .as_array()?
            .first()?
            .clone();
        let filename = audio.get("filename")?.as_str()?.to_string();
        let subfolder = audio
            .get("subfolder")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let kind = audio
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("output")
            .to_string();
        let view_url = if subfolder.is_empty() {
            format!("{base}/view?filename={filename}&type={kind}")
        } else {
            format!("{base}/view?filename={filename}&subfolder={subfolder}&type={kind}")
        };
        let resp = ureq::get(&view_url)
            .timeout(Duration::from_secs(60))
            .call()
            .ok()?;
        let mut bytes = Vec::new();
        resp.into_reader().read_to_end(&mut bytes).ok()?;
        if bytes.is_empty() {
            return None;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("vireon-assistant-tts-{stamp}.wav"));
        std::fs::write(&path, &bytes).ok()?;
        return Some(path);
    }
    None
}

fn tts_synthesize(text: &str, settings: &AppSettings) -> Option<PathBuf> {
    if settings.tts_source == "comfy" {
        return comfy_synthesize(text, settings);
    }
    if settings.tts_url.trim().is_empty() {
        return None;
    }
    let url = tts_endpoint(&settings.tts_url);
    let model = if settings.tts_model.trim().is_empty() {
        "tts-1"
    } else {
        settings.tts_model.trim()
    };
    let mut body = serde_json::json!({
        "model": model,
        "input": text,
        "response_format": "wav",
    });
    if !settings.tts_voice.trim().is_empty() {
        body["voice"] = serde_json::json!(settings.tts_voice.trim());
    }
    let mut req = ureq::post(&url).timeout(Duration::from_secs(120));
    if settings.tts_source == "api" && !settings.tts_key.trim().is_empty() {
        req = req.set(
            "Authorization",
            &format!("Bearer {}", settings.tts_key.trim()),
        );
    }
    let resp = req.send_json(body).ok()?;
    let mut bytes = Vec::new();
    if resp.into_reader().read_to_end(&mut bytes).is_err() || bytes.is_empty() {
        return None;
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let ext = if bytes.starts_with(b"RIFF") {
        "wav"
    } else {
        "mp3"
    };
    let path = std::env::temp_dir().join(format!("vireon-assistant-tts-{stamp}.{ext}"));
    std::fs::write(&path, &bytes).ok()?;
    Some(path)
}

fn play_audio_file_blocking(path: &str) {
    let players: [(&str, &[&str]); 4] = [
        ("mpv", &["--no-video", "--really-quiet"]),
        ("ffplay", &["-nodisp", "-autoexit", "-loglevel", "quiet"]),
        ("play", &["-q"]),
        ("paplay", &[]),
    ];
    for (prog, args) in players {
        if let Ok(mut child) = Command::new(prog).args(args).arg(path).spawn() {
            let _ = child.wait();
            return;
        }
    }
}

struct TtsJob {
    text: String,
    settings: AppSettings,
    cacheable: bool,
}

static TTS_SENDER: std::sync::OnceLock<std::sync::mpsc::Sender<TtsJob>> =
    std::sync::OnceLock::new();

fn tts_enqueue(text: String, settings: &AppSettings, cacheable: bool) {
    if !settings.tts_enabled || text.trim().is_empty() {
        return;
    }
    let sender = TTS_SENDER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<TtsJob>();
        thread::spawn(move || tts_worker(rx));
        tx
    });
    let _ = sender.send(TtsJob {
        text,
        settings: settings.clone(),
        cacheable,
    });
}

fn tts_worker(rx: std::sync::mpsc::Receiver<TtsJob>) {
    for job in rx {
        if !job.settings.tts_enabled {
            continue;
        }
        for sentence in split_sentences(&job.text) {
            let key = format!(
                "{:016x}",
                fnv1a_str(&format!(
                    "{}|{}|{}|{}",
                    job.settings.tts_url, job.settings.tts_model, job.settings.tts_voice, sentence
                ))
            );
            if job.cacheable {
                if let Some(dir) = phrase_cache_dir() {
                    let cached = dir.join(format!("{key}.wav"));
                    if cached.exists() {
                        play_audio_file_blocking(&cached.to_string_lossy());
                        continue;
                    }
                }
            }
            let Some(path) = tts_synthesize(&sentence, &job.settings) else {
                continue;
            };
            if job.cacheable {
                if let Some(dir) = phrase_cache_dir() {
                    let _ = std::fs::copy(&path, dir.join(format!("{key}.wav")));
                }
            }
            play_audio_file_blocking(&path.to_string_lossy());
            let _ = std::fs::remove_file(&path);
        }
    }
}

type TtsStopFlag = Arc<std::sync::Mutex<bool>>;

fn tts_stream_begin(
    acc: Arc<std::sync::Mutex<String>>,
    settings: Arc<Mutex<AppSettings>>,
) -> TtsStopFlag {
    let stop: TtsStopFlag = Arc::new(std::sync::Mutex::new(false));
    let stop_flag = stop.clone();
    thread::spawn(move || {
        let mut cursor = 0usize;
        loop {
            thread::sleep(Duration::from_millis(150));
            let buf = acc.lock().unwrap().clone();
            let stopping = *stop_flag.lock().unwrap();
            let rest = if cursor < buf.len() {
                &buf[cursor..]
            } else {
                ""
            };
            let snapshot = settings.lock().unwrap().clone();
            if stopping {
                for s in split_sentences(rest) {
                    tts_enqueue(s, &snapshot, false);
                }
                return;
            }
            if let Some(end) = sentence_end_byte(rest) {
                let complete = rest[..end].to_string();
                cursor += end;
                for s in split_sentences(&complete) {
                    tts_enqueue(s, &snapshot, false);
                }
            }
        }
    });
    stop
}

fn tts_warm_up(settings: &AppSettings) {
    if !settings.tts_enabled || settings.tts_url.trim().is_empty() {
        return;
    }
    let model = if settings.tts_model.trim().is_empty() {
        "tts-1"
    } else {
        settings.tts_model.trim()
    };
    let mut body = serde_json::json!({
        "model": model,
        "input": "Проверка связи.",
        "response_format": "wav",
    });
    if !settings.tts_voice.trim().is_empty() {
        body["voice"] = serde_json::json!(settings.tts_voice.trim());
    }
    let mut req = ureq::post(&tts_endpoint(&settings.tts_url)).timeout(Duration::from_secs(300));
    if settings.tts_source == "api" && !settings.tts_key.trim().is_empty() {
        req = req.set(
            "Authorization",
            &format!("Bearer {}", settings.tts_key.trim()),
        );
    }
    let _ = req.send_json(body);
}

fn maybe_play_phrase(text: &str, settings: &AppSettings) {
    if !settings.phrases_enabled {
        return;
    }
    match phrase_intent(text) {
        1 => {
            let pool: Vec<&String> = settings
                .phrases_greetings
                .iter()
                .take(settings.phrases_greeting_count.clamp(1, 5))
                .filter(|p| !p.trim().is_empty())
                .collect();
            if pool.is_empty() {
                return;
            }
            let idx = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos() as usize)
                .unwrap_or(0)
                % pool.len();
            tts_enqueue(pool[idx].clone(), settings, true);
        }
        2 => {
            if !settings.phrases_ack.trim().is_empty() {
                tts_enqueue(settings.phrases_ack.clone(), settings, true);
            }
        }
        _ => {}
    }
}

fn phrases_prompt(s: &AppSettings) -> Option<String> {
    if !s.phrases_enabled {
        return None;
    }
    let greetings: Vec<&str> = s
        .phrases_greetings
        .iter()
        .take(s.phrases_greeting_count.clamp(1, 5))
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    let ack = s.phrases_ack.trim();
    if greetings.is_empty() && ack.is_empty() {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    if !greetings.is_empty() {
        let list = greetings
            .iter()
            .enumerate()
            .map(|(i, g)| format!("{}. \"{}\"", i + 1, g))
            .collect::<Vec<_>>()
            .join(" ");
        if s.lang_en {
            parts.push(format!(
                "When the user greets you, start your reply with exactly one of these phrases (choose randomly, do not modify them): {list}"
            ));
        } else {
            parts.push(format!(
                "Когда пользователь приветствует тебя, начни ответ ровно с одной из этих фраз (выбирай случайно, не изменяя их): {list}"
            ));
        }
    }
    if !ack.is_empty() {
        if s.lang_en {
            parts.push(format!(
                "When the user asks you to perform an action, start your reply with the phrase \"{ack}\"."
            ));
        } else {
            parts.push(format!(
                "Когда пользователь просит что-то сделать, начни ответ с фразы \"{ack}\"."
            ));
        }
    }
    Some(parts.join(" "))
}

fn request_transcription(
    endpoint: &str,
    key: &str,
    stt_model: &str,
    wav_path: &std::path::Path,
) -> Result<String, String> {
    let data = std::fs::read(wav_path).map_err(|e| e.to_string())?;
    if data.is_empty() {
        return Err(trs("Пустая аудиозапись", "Empty audio recording"));
    }
    let boundary = "----VireonVoice7f3a9c2b";
    let mut body: Vec<u8> = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{}\r\n",
            stt_model.trim()
        )
        .as_bytes(),
    );
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&data);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let mut req = ureq::post(endpoint)
        .timeout(Duration::from_secs(120))
        .set(
            "Content-Type",
            &format!("multipart/form-data; boundary={boundary}"),
        );
    if !key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", key.trim()));
    }
    let resp = req.send(&body[..]).map_err(|e| match e {
        ureq::Error::Status(code, resp) => {
            let text = resp.into_string().unwrap_or_default();
            let msg = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|doc| {
                    doc.get("error").map(|err| match err {
                        serde_json::Value::String(s) => s.clone(),
                        other => other
                            .get("message")
                            .and_then(|m| m.as_str())
                            .unwrap_or("")
                            .to_string(),
                    })
                })
                .filter(|s| !s.is_empty())
                .unwrap_or(text);
            if msg.is_empty() {
                format!("HTTP {code}")
            } else {
                format!("HTTP {code}: {msg}")
            }
        }
        e => e.to_string(),
    })?;
    let text = resp.into_string().map_err(|e| e.to_string())?;
    let doc = serde_json::from_str::<serde_json::Value>(&text)
        .map_err(|_| trs("Некорректный ответ сервера", "Invalid server response"))?;
    if let Some(err) = doc.get("error") {
        let msg = match err {
            serde_json::Value::String(s) => s.clone(),
            other => other
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("")
                .to_string(),
        };
        if !msg.is_empty() {
            return Err(msg);
        }
    }
    let out = doc
        .get("text")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if out.is_empty() {
        return Err(trs("Речь не распознана", "No speech recognized"));
    }
    Ok(out)
}

fn mono_resample(samples: &[f32], channels: usize, rate: u32) -> Vec<f32> {
    let channels = channels.max(1);
    let mono: Vec<f32> = samples
        .chunks(channels)
        .map(|ch| ch.iter().sum::<f32>() / channels as f32)
        .collect();
    if rate == 16000 || rate == 0 {
        return mono;
    }
    let step = rate as f32 / 16000.0;
    let mut out = Vec::new();
    let mut t = 0.0f32;
    while (t as usize) < mono.len() {
        let i = t as usize;
        let frac = t - i as f32;
        let a = mono[i];
        let b = mono.get(i + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
        t += step;
    }
    out
}

fn write_wav(path: &std::path::Path, samples: &[f32], rate: u32) -> std::io::Result<()> {
    let data_len = (samples.len() * 2) as u32;
    let mut bytes: Vec<u8> = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes)
}

#[cfg(feature = "local-whisper")]
const WHISPER_MODEL_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin";

#[cfg(feature = "local-whisper")]
fn whisper_model_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(d).join("vireon"));
    }
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(h).join(".local/share/vireon-assistant"));
    }
    if let Some(a) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(a).join("vireon"));
    }
    None
}

#[cfg(not(feature = "local-whisper"))]
fn ensure_whisper_model(_progress: &mut dyn FnMut(String)) -> Result<PathBuf, String> {
    Err(trs(
        "Локальное распознавание отключено в этой сборке",
        "Local transcription is disabled in this build",
    )
    .to_string())
}

#[cfg(feature = "local-whisper")]
fn ensure_whisper_model(progress: &mut dyn FnMut(String)) -> Result<PathBuf, String> {
    let dir = whisper_model_dir().ok_or_else(|| {
        trs(
            "Не найден каталог данных пользователя",
            "User data directory not found",
        )
        .to_string()
    })?;
    let path = dir.join("ggml-base.bin");
    if std::fs::metadata(&path)
        .map(|m| m.len() > 10_000_000)
        .unwrap_or(false)
    {
        return Ok(path);
    }
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    progress(
        trs(
            "Скачивание модели распознавания (base, ~148 МБ)…",
            "Downloading the recognition model (base, ~148 MB)…",
        )
        .to_string(),
    );
    let tmp = dir.join("ggml-base.bin.part");
    let resp = ureq::get(WHISPER_MODEL_URL)
        .timeout(Duration::from_secs(600))
        .call()
        .map_err(|e| e.to_string())?;
    let mut reader = resp.into_reader();
    let mut file = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
    let mut buf = [0u8; 65536];
    let mut total = 0u64;
    let mut next = 32u64;
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                total += n as u64;
                if total >= next * 1024 * 1024 {
                    next += 32;
                    progress(format!(
                        "Скачивание модели… {} МБ",
                        total / 1024 / 1024
                    ));
                }
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e.to_string());
            }
        }
    }
    drop(file);
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(not(feature = "local-whisper"))]
fn transcribe_local(_model_path: &std::path::Path, _samples: &[f32]) -> Result<String, String> {
    Err(trs(
        "Локальное распознавание отключено в этой сборке",
        "Local transcription is disabled in this build",
    )
    .to_string())
}

#[cfg(feature = "local-whisper")]
fn transcribe_local(model_path: &std::path::Path, samples: &[f32]) -> Result<String, String> {
    let ctx = whisper_rs::WhisperContext::new_with_params(
        model_path,
        whisper_rs::WhisperContextParameters::default(),
    )
    .map_err(|e| e.to_string())?;
    let mut state = ctx.create_state().map_err(|e| e.to_string())?;
    let mut params =
        whisper_rs::FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
    params.set_language(Some("auto"));
    params.set_print_progress(false);
    params.set_print_special(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    state.full(params, samples).map_err(|e| e.to_string())?;
    let mut out = String::new();
    for seg in state.as_iter() {
        if let Ok(t) = seg.to_str_lossy() {
            out.push_str(t.trim());
            out.push(' ');
        }
    }
    let out = out.trim().to_string();
    if out.is_empty() {
        return Err(trs("Речь не распознана", "No speech recognized").to_string());
    }
    Ok(out)
}

struct VoiceRec {
    stream: cpal::Stream,
    stop: Arc<AtomicBool>,
}

fn voice_state() -> &'static Mutex<Option<VoiceRec>> {
    static V: std::sync::OnceLock<Mutex<Option<VoiceRec>>> = std::sync::OnceLock::new();
    V.get_or_init(|| Mutex::new(None))
}

fn start_voice_recording() -> Result<(cpal::Stream, Arc<Mutex<Vec<f32>>>, u32, usize), String> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| trs("Микрофон не найден", "No microphone found").to_string())?;
    let config = device.default_input_config().map_err(|e| e.to_string())?;
    let rate = config.sample_rate();
    let channels = config.channels() as usize;
    let samples = Arc::new(Mutex::new(Vec::<f32>::new()));
    let err_fn = |_: cpal::Error| {};
    let format = config.sample_format();
    let stream_cfg: cpal::StreamConfig = config.into();
    let stream = match format {
        cpal::SampleFormat::F32 => {
            let buf = samples.clone();
            device.build_input_stream(
                stream_cfg.clone(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    buf.lock().unwrap().extend_from_slice(data);
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::I16 => {
            let buf = samples.clone();
            device.build_input_stream(
                stream_cfg.clone(),
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    buf.lock().unwrap().extend(data.iter().map(|&v| v as f32 / 32768.0));
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::U16 => {
            let buf = samples.clone();
            device.build_input_stream(
                stream_cfg.clone(),
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    buf.lock()
                        .unwrap()
                        .extend(data.iter().map(|&v| (v as f32 - 32768.0) / 32768.0));
                },
                err_fn,
                None,
            )
        }
        other => return Err(format!("{other:?}")),
    }
    .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok((stream, samples, rate, channels))
}

fn ask_open_paths() -> Vec<PathBuf> {
    if let Ok(out) = Command::new("zenity")
        .args([
            "--file-selection",
            "--multiple",
            "--separator=|",
            "--title=Выбрать файлы",
        ])
        .output()
    {
        if out.status.success() {
            let paths = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return paths
                .split('|')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
                .collect();
        }
        return Vec::new();
    }
    if let Ok(out) = Command::new("kdialog")
        .args(["--getopenfilename", ".", "*", "--multiple", "--separate-output"])
        .output()
    {
        if out.status.success() {
            return String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
                .collect();
        }
    }
    Vec::new()
}

struct AttachedFile {
    name: String,
    meta: String,
    text: Option<String>,
    mime: Option<String>,
    data: Vec<u8>,
}

fn attachments() -> &'static Mutex<Vec<AttachedFile>> {
    static V: std::sync::OnceLock<Mutex<Vec<AttachedFile>>> = std::sync::OnceLock::new();
    V.get_or_init(|| Mutex::new(Vec::new()))
}

fn refresh_phrases_ui(ui: &AppWindow, s: &AppSettings) {
    let items: Vec<slint::SharedString> = (0..5)
        .map(|i| s.phrases_greetings.get(i).map(|x| x.as_str()).unwrap_or("").to_string().into())
        .collect();
    ui.set_phrases_list(ModelRc::from(Rc::new(VecModel::from(items))));
    ui.set_ack_text(s.phrases_ack.clone().into());
    ui.set_phrases_enabled(s.phrases_enabled);
    ui.set_phrases_count_text(format!("{}", s.phrases_greeting_count).into());
}

fn refresh_tts_ui(ui: &AppWindow, s: &AppSettings) {
    ui.set_tts_enabled(s.tts_enabled);
    ui.set_tts_source(s.tts_source.clone().into());
    ui.set_tts_url_text(s.tts_url.clone().into());
    ui.set_tts_key_text(s.tts_key.clone().into());
    ui.set_tts_model_text(s.tts_model.clone().into());
    ui.set_tts_voice_text(s.tts_voice.clone().into());
}

fn refresh_attachments(ui: &AppWindow) {
    let items: Vec<AttachInfo> = attachments()
        .lock()
        .unwrap()
        .iter()
        .map(|f| AttachInfo {
            name: f.name.clone().into(),
            meta: f.meta.clone().into(),
        })
        .collect();
    ui.set_attachments(ModelRc::from(Rc::new(VecModel::from(items))));
}

fn human_size(len: u64) -> String {
    let kb = (len / 1024).max(1);
    if kb >= 1024 {
        let mb = format!("{:.1}", kb as f64 / 1024.0).replace('.', ",");
        trf("{} МБ", "{} MB", &[&mb])
    } else {
        trf("{} КБ", "{} KB", &[&kb])
    }
}

fn is_image_ext(ext: &str) -> Option<&'static str> {
    match ext.to_ascii_lowercase().as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "bmp" => Some("image/bmp"),
        _ => None,
    }
}

fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn inject_attachments(msgs: &mut [(String, String)], texts: &[String]) {
    if texts.is_empty() {
        return;
    }
    if let Some(pos) = msgs.iter().rposition(|(r, _)| r == "user") {
        let extra = texts
            .iter()
            .map(|t| format!("\n\n{t}"))
            .collect::<String>();
        msgs[pos].1.push_str(&extra);
    }
}

#[derive(Clone)]
struct ChatSession {
    title: String,
    messages: Vec<(String, String)>,
}

fn sessions_file() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join(".local/share/vireon-assistant");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join("sessions.json"))
}

fn save_sessions(sessions: &[ChatSession], active: usize) {
    let Some(path) = sessions_file() else {
        return;
    };
    let chats: Vec<serde_json::Value> = sessions
        .iter()
        .map(|s| {
            serde_json::json!({
                "title": s.title,
                "messages": s
                    .messages
                    .iter()
                    .map(|(r, m)| serde_json::json!([r, m]))
                    .collect::<Vec<_>>(),
            })
        })
        .collect();
    let doc = serde_json::json!({ "active": active, "chats": chats });
    let _ = std::fs::write(&path, doc.to_string());
}

fn load_sessions() -> (Vec<ChatSession>, usize) {
    let empty: Vec<serde_json::Value> = Vec::new();
    let Some(path) = sessions_file() else {
        return (Vec::new(), 0);
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return (Vec::new(), 0);
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&text) else {
        return (Vec::new(), 0);
    };
    let mut out = Vec::new();
    for chat in doc.get("chats").and_then(|c| c.as_array()).unwrap_or(&empty) {
        let title = chat
            .get("title")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        let mut messages = Vec::new();
        for msg in chat
            .get("messages")
            .and_then(|m| m.as_array())
            .unwrap_or(&empty)
        {
            let Some(pair) = msg.as_array() else {
                continue;
            };
            if pair.len() != 2 {
                continue;
            }
            messages.push((
                pair[0].as_str().unwrap_or("user").to_string(),
                pair[1].as_str().unwrap_or("").to_string(),
            ));
        }
        out.push(ChatSession { title, messages });
    }
    let active = doc.get("active").and_then(|a| a.as_u64()).unwrap_or(0) as usize;
    (out, active)
}

fn chat_title_from(text: &str) -> String {
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = joined.chars().collect();
    if chars.len() > 40 {
        format!("{}…", chars[..40].iter().collect::<String>())
    } else {
        joined
    }
}

fn load_chat_into_ui(ui: &AppWindow, s: &ChatSession) {
    let msgs: Vec<ChatMsg> = s
        .messages
        .iter()
        .map(|(role, content)| ChatMsg {
            role: role.clone().into(),
            blocks: if role == "user" {
                ModelRc::from(Rc::new(VecModel::from(vec![Block {
                    kind: 0,
                    text: content.clone().into(),
                    lang: "".into(),
                    filename: "".into(),
                    code_lines: empty_code_lines(),
                }])))
            } else {
                parse_markdown(content)
            },
        })
        .collect();
    let model = ui.get_chat_history();
    if let Some(vm) = model.as_any().downcast_ref::<VecModel<ChatMsg>>() {
        vm.set_vec(msgs);
    }
}

fn is_local_url(url: &str) -> bool {
    let rest = url.split("://").nth(1).unwrap_or(url);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        stripped.split(']').next().unwrap_or(stripped)
    } else {
        authority.split(':').next().unwrap_or(authority)
    };
    let host = host.trim().to_ascii_lowercase();
    if host.is_empty() {
        return false;
    }
    if host == "::1" || !host.contains(['.', ':']) {
        return true;
    }
    if host.contains(':') {
        return host.starts_with("fe80") || host.starts_with("fc") || host.starts_with("fd");
    }
    let octets: Vec<Option<u8>> = host.split('.').map(|p| p.parse().ok()).collect();
    if octets.len() == 4 && octets.iter().all(|o| o.is_some()) {
        let o: Vec<u8> = octets.into_iter().flatten().collect();
        return o[0] == 127
            || o[0] == 10
            || (o[0] == 192 && o[1] == 168)
            || (o[0] == 172 && (16..=31).contains(&o[1]));
    }
    host.ends_with(".local") || host.ends_with(".lan")
}

fn merge_system_prompts(parts: &[Option<String>]) -> Option<String> {
    let joined: Vec<String> = parts
        .iter()
        .flatten()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if joined.is_empty() {
        None
    } else {
        Some(joined.join("\n\n"))
    }
}

fn scroll_chat_to_bottom(ui: &AppWindow) {
    let view = ui.get_chat_view_height();
    let content = ui.get_chat_content_height();
    ui.set_chat_content_y((view - content).min(0.0));
}


static LANG_EN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn trs(ru: &str, en: &str) -> String {
    if LANG_EN.load(std::sync::atomic::Ordering::Relaxed) {
        en.to_string()
    } else {
        ru.to_string()
    }
}

fn trf(ru: &str, en: &str, args: &[&dyn std::fmt::Display]) -> String {
    let mut out = trs(ru, en);
    for a in args {
        out = out.replacen("{}", &a.to_string(), 1);
    }
    out
}

#[derive(Clone)]
struct PromptEntry {
    enabled: bool,
    text: String,
}

#[derive(Clone)]
struct StoredModel {
    name: String,
    id: String,
    url: String,
    key: String,
    keys: Vec<String>,
    key_index: usize,
    power: String,
    manual: bool,
}

#[derive(Clone)]
struct AppSettings {
    theme_id: i32,
    lang_en: bool,
    auto_scroll: bool,
    open_last_chat: bool,
    gen_temperature: f32,
    gen_streaming: bool,
    gen_hashing: bool,
    voice_model: String,
    phrases_enabled: bool,
    phrases_greeting_count: usize,
    phrases_greetings: Vec<String>,
    phrases_ack: String,
    tts_enabled: bool,
    tts_source: String,
    tts_url: String,
    tts_key: String,
    tts_model: String,
    tts_voice: String,
    sys_default: PromptEntry,
    model_prompts: std::collections::BTreeMap<String, PromptEntry>,
    models: Vec<StoredModel>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            theme_id: 0,
            lang_en: false,
            auto_scroll: true,
            open_last_chat: true,
            gen_temperature: 0.7,
            gen_streaming: false,
            gen_hashing: false,
            voice_model: "whisper-1".to_string(),
            phrases_enabled: false,
            phrases_greeting_count: 3,
            phrases_greetings: Vec::new(),
            phrases_ack: String::new(),
            tts_enabled: false,
            tts_source: "local".to_string(),
            tts_url: "http://127.0.0.1:8000".to_string(),
            tts_key: String::new(),
            tts_model: String::new(),
            tts_voice: String::new(),
            sys_default: PromptEntry {
                enabled: false,
                text: String::new(),
            },
            model_prompts: std::collections::BTreeMap::new(),
            models: Vec::new(),
        }
    }
}

fn settings_file() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join(".local/share/vireon-assistant");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join("settings.json"))
}

fn cache_file() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join(".local/share/vireon-assistant");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join("response_cache.json"))
}

fn cache_key(cfg: &ModelCfg, messages: &[(String, String)], temperature: f32) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    feed(cfg.name.as_bytes());
    feed(&temperature.to_bits().to_le_bytes());
    for (role, content) in messages {
        feed(role.as_bytes());
        feed(b"\x1f");
        feed(content.as_bytes());
        feed(b"\x1e");
    }
    format!("{h:016x}")
}

fn cache_lookup(key: &str) -> Option<String> {
    let path = cache_file()?;
    let text = std::fs::read_to_string(path).ok()?;
    let doc = serde_json::from_str::<serde_json::Value>(&text).ok()?;
    doc.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

fn cache_store(key: &str, answer: &str) {
    let Some(path) = cache_file() else {
        return;
    };
    let mut doc = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&t).ok())
        .unwrap_or_default();
    while doc.len() >= 100 {
        let Some(first) = doc.keys().next().cloned() else {
            break;
        };
        doc.remove(&first);
    }
    doc.insert(
        key.to_string(),
        serde_json::Value::String(answer.to_string()),
    );
    let _ = std::fs::write(&path, serde_json::Value::Object(doc).to_string());
}

fn empty_blocks() -> ModelRc<Block> {
    ModelRc::from(Rc::new(VecModel::from(Vec::<Block>::new())))
}

fn save_settings(s: &AppSettings) {
    let Some(path) = settings_file() else {
        return;
    };
    let prompts = |m: &PromptEntry| serde_json::json!({ "enabled": m.enabled, "text": m.text });
    let doc = serde_json::json!({
        "theme_id": s.theme_id,
        "lang_en": s.lang_en,
        "auto_scroll": s.auto_scroll,
        "open_last_chat": s.open_last_chat,
        "gen_temperature": s.gen_temperature,
        "gen_streaming": s.gen_streaming,
        "gen_hashing": s.gen_hashing,
        "voice_model": s.voice_model,
        "phrases_enabled": s.phrases_enabled,
        "phrases_greeting_count": s.phrases_greeting_count,
        "phrases_greetings": s.phrases_greetings,
        "phrases_ack": s.phrases_ack,
        "tts_enabled": s.tts_enabled,
        "tts_source": s.tts_source,
        "tts_url": s.tts_url,
        "tts_key": s.tts_key,
        "tts_model": s.tts_model,
        "tts_voice": s.tts_voice,
        "sys_default": prompts(&s.sys_default),
        "model_prompts": s
            .model_prompts
            .iter()
            .map(|(k, v)| (k.clone(), prompts(v)))
            .collect::<serde_json::Map<String, serde_json::Value>>(),
        "models": s
            .models
            .iter()
            .map(|m| serde_json::json!({
                "name": m.name,
                "id": m.id,
                "url": m.url,
                "key": m.key,
                "keys": m.keys,
                "key_index": m.key_index,
                "power": m.power,
                "manual": m.manual,
            }))
            .collect::<Vec<serde_json::Value>>(),
    });
    let _ = std::fs::write(&path, doc.to_string());
}

fn load_prompt(v: Option<&serde_json::Value>) -> PromptEntry {
    match v {
        Some(v) => PromptEntry {
            enabled: v.get("enabled").and_then(|e| e.as_bool()).unwrap_or(false),
            text: v
                .get("text")
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .to_string(),
        },
        None => PromptEntry {
            enabled: false,
            text: String::new(),
        },
    }
}

fn load_settings() -> AppSettings {
    let Some(path) = settings_file() else {
        return AppSettings::default();
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return AppSettings::default();
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&text) else {
        return AppSettings::default();
    };
    let mut prompts = std::collections::BTreeMap::new();
    if let Some(map) = doc.get("model_prompts").and_then(|m| m.as_object()) {
        for (k, v) in map {
            prompts.insert(k.clone(), load_prompt(Some(v)));
        }
    }
    let mut models = Vec::new();
    if let Some(arr) = doc.get("models").and_then(|m| m.as_array()) {
        for m in arr {
            let name = m
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let key = m
                .get("key")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let mut keys: Vec<String> = m
                .get("keys")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|k| k.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            if keys.is_empty() && !key.is_empty() {
                keys.push(key.clone());
            }
            let id = m
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| name.clone());
            models.push(StoredModel {
                name,
                id,
                url: m
                    .get("url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                key,
                keys,
                key_index: m
                    .get("key_index")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
                    .max(0) as usize,
                power: m
                    .get("power")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Средняя")
                    .to_string(),
                manual: m.get("manual").and_then(|v| v.as_bool()).unwrap_or(true),
            });
        }
    }
    AppSettings {
        theme_id: doc
            .get("theme_id")
            .and_then(|t| t.as_i64())
            .map(|v| if v == 7 {
                3
            } else if v == 6 {
                1
            } else if v == 1 {
                2
            } else {
                0
            })
            .unwrap_or_else(|| {
                if doc.get("theme_dark").and_then(|t| t.as_bool()).unwrap_or(true) {
                    0
                } else {
                    1
                }
            }),
        lang_en: doc.get("lang_en").and_then(|t| t.as_bool()).unwrap_or(false),
        auto_scroll: doc.get("auto_scroll").and_then(|t| t.as_bool()).unwrap_or(true),
        open_last_chat: doc
            .get("open_last_chat")
            .and_then(|t| t.as_bool())
            .unwrap_or(true),
        gen_temperature: doc
            .get("gen_temperature")
            .and_then(|t| t.as_f64())
            .map(|v| (v as f32).clamp(0.0, 2.0))
            .unwrap_or(0.7),
        gen_streaming: doc
            .get("gen_streaming")
            .and_then(|t| t.as_bool())
            .unwrap_or(false),
        gen_hashing: doc
            .get("gen_hashing")
            .and_then(|t| t.as_bool())
            .unwrap_or(false),
        voice_model: {
            let m = doc
                .get("voice_model")
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if m.is_empty() {
                "whisper-1".to_string()
            } else {
                m
            }
        },
        sys_default: load_prompt(doc.get("sys_default")),
        model_prompts: prompts,
        models,
        phrases_enabled: doc
            .get("phrases_enabled")
            .and_then(|t| t.as_bool())
            .unwrap_or(false),
        phrases_greeting_count: doc
            .get("phrases_greeting_count")
            .and_then(|t| t.as_u64())
            .map(|v| v.clamp(1, 5) as usize)
            .unwrap_or(3),
        phrases_greetings: {
            let mut g: Vec<String> = doc
                .get("phrases_greetings")
                .and_then(|t| t.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|p| p.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            g.resize(5, String::new());
            g
        },
        phrases_ack: doc
            .get("phrases_ack")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string(),
        tts_enabled: doc
            .get("tts_enabled")
            .and_then(|t| t.as_bool())
            .unwrap_or(false),
        tts_source: {
            let v = doc
                .get("tts_source")
                .and_then(|t| t.as_str())
                .unwrap_or("local");
            if v == "api" {
                "api".to_string()
            } else {
                "local".to_string()
            }
        },
        tts_url: doc
            .get("tts_url")
            .and_then(|t| t.as_str())
            .unwrap_or("http://127.0.0.1:8000")
            .to_string(),
        tts_key: doc
            .get("tts_key")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string(),
        tts_model: doc
            .get("tts_model")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string(),
        tts_voice: doc
            .get("tts_voice")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string(),
    }
}

fn sync_models_settings(vec_model: &VecModel<ModelInfo>, s: &mut AppSettings) {
    s.models = vec_model
        .iter()
        .map(|m| StoredModel {
            name: m.name.to_string(),
            id: m.id.to_string(),
            url: m.url.to_string(),
            key: m.key.to_string(),
            keys: m.keys.iter().map(|k| k.to_string()).collect(),
            key_index: m.key_index.max(0) as usize,
            power: m.power.to_string(),
            manual: m.manual,
        })
        .collect();
}

fn system_prompt_for(s: &AppSettings, model: &str) -> Option<String> {
    if let Some(p) = s.model_prompts.get(model) {
        if p.enabled && !p.text.trim().is_empty() {
            return Some(p.text.trim().to_string());
        }
    }
    let d = &s.sys_default;
    if d.enabled && !d.text.trim().is_empty() {
        Some(d.text.trim().to_string())
    } else {
        None
    }
}

fn with_system_prompt(history: &[(String, String)], sys: Option<&str>) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(history.len() + 1);
    if let Some(sp) = sys {
        if !sp.is_empty() {
            out.push(("system".to_string(), sp.to_string()));
        }
    }
    out.extend(history.iter().cloned());
    out
}

fn on_off(v: bool) -> &'static str {
    if v { "вкл" } else { "выкл" }
}


struct Palette {
    bg: slint::Color,
    surface: slint::Color,
    card: slint::Color,
    card_hover: slint::Color,
    stroke: slint::Color,
    stroke_soft: slint::Color,
    copper: slint::Color,
    copper_deep: slint::Color,
    copper_light: slint::Color,
    text: slint::Color,
    text_dim: slint::Color,
    text_faint: slint::Color,
    error: slint::Color,
    bg_grad_1: slint::Color,
    bg_grad_2: slint::Color,
    bg_grad_3: slint::Color,
    side_grad_1: slint::Color,
    side_grad_2: slint::Color,
    menu_bg: slint::Color,
    menu_border: slint::Color,
    hover_bg: slint::Color,
    chip_bg: slint::Color,
    chip_hover: slint::Color,
    code_bg: slint::Color,
    row_bg: slint::Color,
    row_hover: slint::Color,
    row_active: slint::Color,
    input_grad_1: slint::Color,
    input_grad_2: slint::Color,
    badge_bg: slint::Color,
    del_hover_bg: slint::Color,
    btn_grad_1: slint::Color,
    btn_grad_2: slint::Color,
    btn_grad_hover_1: slint::Color,
    btn_grad_hover_2: slint::Color,
    user_grad_1: slint::Color,
    user_grad_2: slint::Color,
    user_border: slint::Color,
    user_text: slint::Color,
    logo_grad_1: slint::Color,
    logo_grad_2: slint::Color,
    welcome_grad_1: slint::Color,
    welcome_grad_2: slint::Color,
    welcome_grad_3: slint::Color,
    copper_btn_text: slint::Color,
    mode_grad_1: slint::Color,
    mode_grad_2: slint::Color,
    mode_border: slint::Color,
    code_keyword: slint::Color,
    code_string: slint::Color,
    code_number: slint::Color,
    glow: slint::Color,
    glow_soft: slint::Color,
    glow_ring: slint::Color,
    glow_ring_0: slint::Color,
}

macro_rules! palette {
    ($($field:ident : ($($ch:expr),*)),+ $(,)?) => {
        Palette {
            $($field: slint::Color::from_argb_u8($($ch),*)),+
        }
    };
}

fn apply_palette(th: &Theme, p: &Palette) {
    th.set_bg(p.bg);
    th.set_surface(p.surface);
    th.set_card(p.card);
    th.set_card_hover(p.card_hover);
    th.set_stroke(p.stroke);
    th.set_stroke_soft(p.stroke_soft);
    th.set_copper(p.copper);
    th.set_copper_deep(p.copper_deep);
    th.set_copper_light(p.copper_light);
    th.set_text(p.text);
    th.set_text_dim(p.text_dim);
    th.set_text_faint(p.text_faint);
    th.set_error(p.error);
    th.set_bg_grad_1(p.bg_grad_1);
    th.set_bg_grad_2(p.bg_grad_2);
    th.set_bg_grad_3(p.bg_grad_3);
    th.set_side_grad_1(p.side_grad_1);
    th.set_side_grad_2(p.side_grad_2);
    th.set_menu_bg(p.menu_bg);
    th.set_menu_border(p.menu_border);
    th.set_hover_bg(p.hover_bg);
    th.set_chip_bg(p.chip_bg);
    th.set_chip_hover(p.chip_hover);
    th.set_code_bg(p.code_bg);
    th.set_row_bg(p.row_bg);
    th.set_row_hover(p.row_hover);
    th.set_row_active(p.row_active);
    th.set_input_grad_1(p.input_grad_1);
    th.set_input_grad_2(p.input_grad_2);
    th.set_badge_bg(p.badge_bg);
    th.set_del_hover_bg(p.del_hover_bg);
    th.set_btn_grad_1(p.btn_grad_1);
    th.set_btn_grad_2(p.btn_grad_2);
    th.set_btn_grad_hover_1(p.btn_grad_hover_1);
    th.set_btn_grad_hover_2(p.btn_grad_hover_2);
    th.set_user_grad_1(p.user_grad_1);
    th.set_user_grad_2(p.user_grad_2);
    th.set_user_border(p.user_border);
    th.set_user_text(p.user_text);
    th.set_logo_grad_1(p.logo_grad_1);
    th.set_logo_grad_2(p.logo_grad_2);
    th.set_welcome_grad_1(p.welcome_grad_1);
    th.set_welcome_grad_2(p.welcome_grad_2);
    th.set_welcome_grad_3(p.welcome_grad_3);
    th.set_copper_btn_text(p.copper_btn_text);
    th.set_mode_grad_1(p.mode_grad_1);
    th.set_mode_grad_2(p.mode_grad_2);
    th.set_mode_border(p.mode_border);
    th.set_code_keyword(p.code_keyword);
    th.set_code_string(p.code_string);
    th.set_code_number(p.code_number);
    th.set_glow(p.glow);
    th.set_glow_soft(p.glow_soft);
    th.set_glow_ring(p.glow_ring);
    th.set_glow_ring_0(p.glow_ring_0);
}

fn theme_pearl() -> Palette {
    palette! {
        bg: (0xFF,0x0d,0x12,0x1a), surface: (0xFF,0x11,0x17,0x21), card: (0xFF,0x16,0x1e,0x2b),
        card_hover: (0xFF,0x1c,0x26,0x35), stroke: (0xFF,0x2e,0x3d,0x52), stroke_soft: (0xFF,0x22,0x2e,0x40),
        copper: (0xFF,0x5f,0x9f,0xd9), copper_deep: (0xFF,0x2f,0x6e,0xa0), copper_light: (0xFF,0x9f,0xc8,0xe8),
        text: (0xFF,0xe4,0xec,0xf4), text_dim: (0xFF,0x93,0xa5,0xb8), text_faint: (0xFF,0x62,0x74,0x88),
        error: (0xFF,0xe0,0x76,0x6a), bg_grad_1: (0xFF,0x12,0x19,0x24), bg_grad_2: (0xFF,0x0d,0x12,0x1a),
        bg_grad_3: (0xFF,0x08,0x0c,0x12), side_grad_1: (0xFF,0x13,0x1a,0x26), side_grad_2: (0xFF,0x0f,0x15,0x1f),
        menu_bg: (0xFF,0x0c,0x11,0x19), menu_border: (0xFF,0x24,0x30,0x42), hover_bg: (0xFF,0x24,0x30,0x42),
        chip_bg: (0xFF,0x18,0x22,0x30), chip_hover: (0xFF,0x22,0x2f,0x42), code_bg: (0xFF,0x0a,0x0f,0x17),
        row_bg: (0xFF,0x11,0x18,0x24), row_hover: (0xFF,0x18,0x22,0x30), row_active: (0xFF,0x20,0x2c,0x3e),
        input_grad_1: (0xFF,0x17,0x20,0x2d), input_grad_2: (0xFF,0x12,0x19,0x24), badge_bg: (0x88,0x22,0x2f,0x42),
        del_hover_bg: (0xFF,0x3a,0x20,0x26), btn_grad_1: (0xFF,0x4f,0x9f,0xd9), btn_grad_2: (0xFF,0x2a,0x6c,0xa8),
        btn_grad_hover_1: (0xFF,0x5f,0xae,0xe8), btn_grad_hover_2: (0xFF,0x3a,0x7c,0xbc),
        user_grad_1: (0xFF,0x2e,0x5f,0x9a), user_grad_2: (0xFF,0x27,0x50,0x84), user_border: (0xFF,0x3a,0x72,0xb4),
        user_text: (0xFF,0xe6,0xf4,0xff), logo_grad_1: (0xFF,0x9f,0xc8,0xe8), logo_grad_2: (0xFF,0x4f,0x8f,0xc8),
        welcome_grad_1: (0xFF,0x9f,0xc8,0xe8), welcome_grad_2: (0xFF,0x5f,0x9f,0xd9), welcome_grad_3: (0xFF,0x3a,0x7c,0xbc),
        copper_btn_text: (0xFF,0xf2,0xfa,0xff), mode_grad_1: (0xFF,0x20,0x2a,0x3c), mode_grad_2: (0xFF,0x18,0x21,0x2e),
        mode_border: (0xFF,0x2e,0x3d,0x52), code_keyword: (0xFF,0x9f,0xc8,0xe8), code_string: (0xFF,0xa9,0xc1,0x78),
        code_number: (0xFF,0xe8,0xc0,0x7a),
        glow: (0x52,0x5f,0x9f,0xd9), glow_soft: (0x1a,0x5f,0x9f,0xd9),
        glow_ring: (0x38,0x5f,0x9f,0xd9), glow_ring_0: (0x00,0x5f,0x9f,0xd9)
    }
}

fn theme_pearl_light() -> Palette {
    palette! {
        bg: (0xFF,0xe8,0xed,0xf2), surface: (0xFF,0xec,0xf1,0xf5), card: (0xFF,0xf7,0xfa,0xfc),
        card_hover: (0xFF,0xea,0xef,0xf4), stroke: (0xFF,0xb3,0xc2,0xcf), stroke_soft: (0xFF,0xcd,0xd8,0xe0),
        copper: (0xFF,0x2f,0x7f,0xb8), copper_deep: (0xFF,0x25,0x6a,0x99), copper_light: (0xFF,0x25,0x6a,0x99),
        text: (0xFF,0x1e,0x2a,0x35), text_dim: (0xFF,0x55,0x67,0x7a), text_faint: (0xFF,0x82,0x92,0xa2),
        error: (0xFF,0xc2,0x54,0x3c), bg_grad_1: (0xFF,0xee,0xf2,0xf7), bg_grad_2: (0xFF,0xe8,0xed,0xf2),
        bg_grad_3: (0xFF,0xdf,0xe6,0xed), side_grad_1: (0xFF,0xf7,0xfa,0xfc), side_grad_2: (0xFF,0xee,0xf2,0xf7),
        menu_bg: (0xFF,0xdd,0xe5,0xec), menu_border: (0xFF,0xc5,0xd1,0xdb), hover_bg: (0xFF,0xd5,0xdf,0xe8),
        chip_bg: (0xFF,0xe2,0xea,0xf1), chip_hover: (0xFF,0xd3,0xde,0xe8), code_bg: (0xFF,0xf9,0xfb,0xfd),
        row_bg: (0xFF,0xe9,0xee,0xf4), row_hover: (0xFF,0xe0,0xe8,0xef), row_active: (0xFF,0xdf,0xe9,0xf2),
        input_grad_1: (0xFF,0xee,0xf2,0xf6), input_grad_2: (0xFF,0xe7,0xed,0xf2), badge_bg: (0xaa,0xaa,0xc3,0xd8),
        del_hover_bg: (0xFF,0xec,0xc8,0xc0), btn_grad_1: (0xFF,0x3f,0x93,0xcc), btn_grad_2: (0xFF,0x28,0x67,0x9c),
        btn_grad_hover_1: (0xFF,0x4f,0xa3,0xdc), btn_grad_hover_2: (0xFF,0x2f,0x76,0xac),
        user_grad_1: (0xFF,0x28,0x67,0x9c), user_grad_2: (0xFF,0x22,0x5a,0x88), user_border: (0xFF,0x2f,0x7f,0xb8),
        user_text: (0xFF,0xff,0xff,0xff), logo_grad_1: (0xFF,0x2f,0x7f,0xb8), logo_grad_2: (0xFF,0x1f,0x54,0x80),
        welcome_grad_1: (0xFF,0x2f,0x7f,0xb8), welcome_grad_2: (0xFF,0x28,0x67,0x9c), welcome_grad_3: (0xFF,0x1f,0x54,0x80),
        copper_btn_text: (0xFF,0xff,0xff,0xff), mode_grad_1: (0xFF,0xe6,0xec,0xf2), mode_grad_2: (0xFF,0xdb,0xe3,0xea),
        mode_border: (0xFF,0xc0,0xcd,0xd8), code_keyword: (0xFF,0x2f,0x7f,0xb8), code_string: (0xFF,0x5c,0x7a,0x3f),
        code_number: (0xFF,0x8a,0x63,0x20),
        glow: (0x52,0x2f,0x7f,0xb8), glow_soft: (0x1a,0x2f,0x7f,0xb8),
        glow_ring: (0x38,0x2f,0x7f,0xb8), glow_ring_0: (0x00,0x2f,0x7f,0xb8)
    }
}

fn theme_sakura() -> Palette {
    palette! {
        bg: (0xFF,0x1a,0x0f,0x15), surface: (0xFF,0x20,0x13,0x1a), card: (0xFF,0x28,0x18,0x20),
        card_hover: (0xFF,0x33,0x1f,0x2a), stroke: (0xFF,0x52,0x32,0x42), stroke_soft: (0xFF,0x3c,0x24,0x31),
        copper: (0xFF,0xe0,0x8b,0xb0), copper_deep: (0xFF,0xb0,0x4a,0x74), copper_light: (0xFF,0xf0,0xa8,0xc6),
        text: (0xFF,0xf5,0xe0,0xe8), text_dim: (0xFF,0xc0,0x9a,0xab), text_faint: (0xFF,0x8a,0x66,0x77),
        error: (0xFF,0xe0,0x7a,0x6a), bg_grad_1: (0xFF,0x21,0x13,0x1b), bg_grad_2: (0xFF,0x1a,0x0f,0x15),
        bg_grad_3: (0xFF,0x12,0x09,0x0e), side_grad_1: (0xFF,0x23,0x15,0x1d), side_grad_2: (0xFF,0x1c,0x11,0x17),
        menu_bg: (0xFF,0x17,0x0d,0x12), menu_border: (0xFF,0x3e,0x26,0x31), hover_bg: (0xFF,0x3e,0x26,0x31),
        chip_bg: (0xFF,0x2b,0x1a,0x22), chip_hover: (0xFF,0x3c,0x24,0x2e), code_bg: (0xFF,0x14,0x0b,0x10),
        row_bg: (0xFF,0x21,0x14,0x1a), row_hover: (0xFF,0x2c,0x1b,0x23), row_active: (0xFF,0x3a,0x23,0x2e),
        input_grad_1: (0xFF,0x2a,0x19,0x21), input_grad_2: (0xFF,0x21,0x13,0x1a), badge_bg: (0x88,0x3c,0x24,0x2e),
        del_hover_bg: (0xFF,0x3a,0x1d,0x24), btn_grad_1: (0xFF,0xe0,0x8b,0xb0), btn_grad_2: (0xFF,0xb4,0x50,0x7c),
        btn_grad_hover_1: (0xFF,0xf0,0x9b,0xc0), btn_grad_hover_2: (0xFF,0xc4,0x60,0x8c),
        user_grad_1: (0xFF,0xb4,0x50,0x7c), user_grad_2: (0xFF,0x9c,0x3f,0x64), user_border: (0xFF,0xd4,0x6a,0x94),
        user_text: (0xFF,0xff,0xf0,0xf6), logo_grad_1: (0xFF,0xf0,0xa8,0xc6), logo_grad_2: (0xFF,0xd4,0x70,0x9a),
        welcome_grad_1: (0xFF,0xf0,0xa8,0xc6), welcome_grad_2: (0xFF,0xe0,0x8b,0xb0), welcome_grad_3: (0xFF,0xc4,0x60,0x8c),
        copper_btn_text: (0xFF,0xff,0xf4,0xf8), mode_grad_1: (0xFF,0x3a,0x24,0x2e), mode_grad_2: (0xFF,0x2b,0x1a,0x22),
        mode_border: (0xFF,0x52,0x32,0x42), code_keyword: (0xFF,0xf0,0xa8,0xc6), code_string: (0xFF,0xa9,0xc1,0x78),
        code_number: (0xFF,0xe8,0xc0,0x7a),
        glow: (0x52,0xe0,0x8b,0xb0), glow_soft: (0x1a,0xe0,0x8b,0xb0),
        glow_ring: (0x38,0xe0,0x8b,0xb0), glow_ring_0: (0x00,0xe0,0x8b,0xb0)
    }
}

fn theme_sakura_light() -> Palette {
    palette! {
        bg: (0xFF,0xf7,0xed,0xf0), surface: (0xFF,0xf9,0xf0,0xf3), card: (0xFF,0xfd,0xf6,0xf8),
        card_hover: (0xFF,0xf5,0xe8,0xec), stroke: (0xFF,0xd4,0xb3,0xbf), stroke_soft: (0xFF,0xe6,0xcc,0xd4),
        copper: (0xFF,0xc2,0x57,0x7f), copper_deep: (0xFF,0xa8,0x44,0x6a), copper_light: (0xFF,0xa8,0x44,0x6a),
        text: (0xFF,0x3a,0x25,0x30), text_dim: (0xFF,0x8a,0x63,0x73), text_faint: (0xFF,0xab,0x8a,0x98),
        error: (0xFF,0xc2,0x54,0x3c), bg_grad_1: (0xFF,0xfa,0xf0,0xf3), bg_grad_2: (0xFF,0xf7,0xed,0xf0),
        bg_grad_3: (0xFF,0xf2,0xe2,0xe8), side_grad_1: (0xFF,0xfd,0xf6,0xf8), side_grad_2: (0xFF,0xf9,0xf0,0xf3),
        menu_bg: (0xFF,0xf0,0xdd,0xe4), menu_border: (0xFF,0xe0,0xc2,0xcc), hover_bg: (0xFF,0xec,0xd4,0xdd),
        chip_bg: (0xFF,0xf6,0xe4,0xea), chip_hover: (0xFF,0xee,0xd5,0xde), code_bg: (0xFF,0xfd,0xf8,0xfa),
        row_bg: (0xFF,0xf6,0xe8,0xed), row_hover: (0xFF,0xf0,0xdd,0xe5), row_active: (0xFF,0xf5,0xdf,0xe7),
        input_grad_1: (0xFF,0xf7,0xee,0xf1), input_grad_2: (0xFF,0xf2,0xe7,0xeb), badge_bg: (0xaa,0xd8,0xaa,0xbc),
        del_hover_bg: (0xFF,0xec,0xc0,0xc8), btn_grad_1: (0xFF,0xd4,0x70,0x9a), btn_grad_2: (0xFF,0xb0,0x4a,0x74),
        btn_grad_hover_1: (0xFF,0xe0,0x80,0xaa), btn_grad_hover_2: (0xFF,0xc0,0x5a,0x84),
        user_grad_1: (0xFF,0xb0,0x4a,0x74), user_grad_2: (0xFF,0x9c,0x3f,0x64), user_border: (0xFF,0xc2,0x57,0x7f),
        user_text: (0xFF,0xff,0xf2,0xf6), logo_grad_1: (0xFF,0xc2,0x57,0x7f), logo_grad_2: (0xFF,0x9c,0x3f,0x64),
        welcome_grad_1: (0xFF,0xc2,0x57,0x7f), welcome_grad_2: (0xFF,0xb0,0x4a,0x74), welcome_grad_3: (0xFF,0x9c,0x3f,0x64),
        copper_btn_text: (0xFF,0xff,0xf8,0xfa), mode_grad_1: (0xFF,0xf6,0xe4,0xea), mode_grad_2: (0xFF,0xee,0xd6,0xde),
        mode_border: (0xFF,0xdc,0xc0,0xcb), code_keyword: (0xFF,0xc2,0x57,0x7f), code_string: (0xFF,0x5c,0x7a,0x3f),
        code_number: (0xFF,0x8a,0x63,0x20),
        glow: (0x52,0xc2,0x57,0x7f), glow_soft: (0x1a,0xc2,0x57,0x7f),
        glow_ring: (0x38,0xc2,0x57,0x7f), glow_ring_0: (0x00,0xc2,0x57,0x7f)
    }
}

fn apply_theme(ui: &AppWindow, theme_id: i32) {
    let th = ui.global::<Theme>();
    let p = match theme_id {
        1 => theme_pearl_light(),
        2 => theme_sakura(),
        3 => theme_sakura_light(),
        _ => theme_pearl(),
    };
    apply_palette(&th, &p);
}


// ---------- Подсветка синтаксиса кода ----------

fn code_keyword(w: &str) -> bool {
    matches!(
        w,
        "fn" | "let" | "mut" | "pub" | "use" | "mod" | "struct" | "enum" | "impl" | "trait"
            | "const" | "static" | "match" | "if" | "else" | "for" | "while" | "loop" | "return"
            | "break" | "continue" | "def" | "class" | "lambda" | "import" | "from" | "as"
            | "pass" | "with" | "try" | "except" | "finally" | "raise" | "yield" | "async"
            | "await" | "function" | "var" | "new" | "extends" | "implements" | "package"
            | "interface" | "type" | "export" | "default" | "true" | "false" | "True" | "False"
            | "None" | "null" | "nil" | "void" | "int" | "float" | "double" | "bool" | "string"
            | "str" | "print" | "echo" | "end" | "do" | "then" | "elif" | "elseif" | "switch"
            | "case" | "in" | "of" | "not" | "and" | "or" | "is" | "self" | "this" | "super"
            | "public" | "private" | "protected" | "virtual" | "override" | "namespace"
            | "using" | "template" | "typedef" | "unsafe" | "move" | "where" | "val" | "fun"
            | "func" | "when" | "select" | "insert" | "update" | "delete"
    )
}

fn highlight_line(
    line: &str,
    hash_cmt: bool,
    dash_cmt: bool,
    angle_cmt: bool,
) -> Vec<CodeSpan> {
    let t = line.trim_start();
    let comment_line = (hash_cmt && t.starts_with('#'))
        || (dash_cmt && t.starts_with("--"))
        || (!hash_cmt && !dash_cmt && !angle_cmt && t.starts_with("//"))
        || (angle_cmt && t.starts_with("<!--"));
    if comment_line {
        return vec![CodeSpan {
            text: line.into(),
            kind: 3,
        }];
    }
    let chars: Vec<char> = line.chars().collect();
    let mut spans: Vec<CodeSpan> = Vec::new();
    let mut buf = String::new();
    let mut i = 0;
    let mut in_str: Option<char> = None;
    macro_rules! flush {
        ($kind:expr) => {
            if !buf.is_empty() {
                spans.push(CodeSpan {
                    text: buf.clone().into(),
                    kind: $kind,
                });
                buf.clear();
            }
        };
    }
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = in_str {
            buf.push(c);
            if c == q {
                in_str = None;
                flush!(2);
            }
            i += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            flush!(0);
            in_str = Some(c);
            buf.push(c);
            i += 1;
            continue;
        }
        if (hash_cmt && c == '#')
            || (dash_cmt && c == '-' && chars.get(i + 1) == Some(&'-'))
            || (!hash_cmt && c == '/' && chars.get(i + 1) == Some(&'/'))
        {
            flush!(0);
            let rest: String = chars[i..].iter().collect();
            spans.push(CodeSpan {
                text: rest.into(),
                kind: 3,
            });
            return spans;
        }
        if c.is_alphanumeric() || c == '_' {
            flush!(0);
            let mut j = i;
            while j < chars.len() && (chars[j].is_alphanumeric() || chars[j] == '_') {
                buf.push(chars[j]);
                j += 1;
            }
            let w = buf.clone();
            let kind = if code_keyword(&w) {
                1
            } else if !w.is_empty()
                && w.contains(|ch: char| ch.is_ascii_digit())
                && w.chars().all(|ch| ch.is_ascii_digit() || ch == '.')
            {
                4
            } else {
                0
            };
            flush!(kind);
            i = j;
            continue;
        }
        buf.push(c);
        i += 1;
    }
    flush!(if in_str.is_some() { 2 } else { 0 });
    spans
}

fn highlight_code(code: &str, lang: &str) -> Vec<CodeLine> {
    let l = lang.trim().to_ascii_lowercase();
    let hash_cmt = matches!(
        l.as_str(),
        "python" | "py" | "python3" | "sh" | "bash" | "shell" | "zsh" | "ruby" | "rb" | "yaml"
            | "yml" | "toml" | "ini" | "cfg" | "conf" | "powershell" | "ps1" | "perl" | "pl"
            | "r" | "cmake"
    );
    let dash_cmt = l == "sql";
    let angle_cmt = matches!(
        l.as_str(),
        "html" | "htm" | "xml" | "svg" | "vue" | "svelte" | "md" | "markdown"
    );
    let mut out: Vec<CodeLine> = Vec::new();
    for line in code.split('\n') {
        let spans = highlight_line(line, hash_cmt, dash_cmt, angle_cmt);
        let kind = if spans.len() == 1 { spans[0].kind } else { 0 };
        let text: String = spans.iter().map(|s| s.text.as_str()).collect();
        out.push(CodeLine { text: text.into(), kind });
    }
    out
}

fn empty_code_lines() -> ModelRc<CodeLine> {
    ModelRc::from(Rc::new(VecModel::from(Vec::<CodeLine>::new())))
}

fn user_msg_blocks(text: &str, files: &[AttachedFile]) -> ModelRc<Block> {
    let mut blocks: Vec<Block> = files
        .iter()
        .map(|f| Block {
            kind: 4,
            text: f.name.clone().into(),
            lang: "".into(),
            filename: f.meta.clone().into(),
            code_lines: empty_code_lines(),
        })
        .collect();
    if !text.trim().is_empty() {
        blocks.push(Block {
            kind: 0,
            text: text.into(),
            lang: "".into(),
            filename: "".into(),
            code_lines: empty_code_lines(),
        });
    }
    ModelRc::from(Rc::new(VecModel::from(blocks)))
}

static APP_UI: std::sync::OnceLock<slint::Weak<AppWindow>> = std::sync::OnceLock::new();
static APP_SETTINGS: std::sync::OnceLock<Arc<Mutex<AppSettings>>> = std::sync::OnceLock::new();

fn toggle_voice_recording(
    ui: &AppWindow,
    ui_weak: &slint::Weak<AppWindow>,
    models: &VecModel<ModelInfo>,
    settings: &Arc<Mutex<AppSettings>>,
) {
    let mut guard = voice_state().lock().unwrap();
    if let Some(rec) = guard.take() {
        rec.stop.store(true, Ordering::Relaxed);
        drop(rec.stream);
        return;
    }
    let selected = ui.get_selected_model().to_string();
    let Some(m) = models.iter().find(|m| m.name.as_str() == selected) else {
        ui.set_status(
            trs("Модель не подключена — добавьте её в настройках", "No model connected — add one in Settings").into(),
        );
        return;
    };
    let cfg = ModelCfg::from_info(&m);
    let endpoint = normalize_audio_endpoint(&cfg.url);
    let key = cfg.key.clone();
    let stt_model = settings.lock().unwrap().voice_model.clone();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let wav_path = std::env::temp_dir().join(format!("vireon_voice_{ts}.wav"));
    let _ = std::fs::remove_file(&wav_path);
    match start_voice_recording() {
        Ok((stream, samples, rate, channels)) => {
            let stop = Arc::new(AtomicBool::new(false));
            *guard = Some(VoiceRec {
                stream,
                stop: stop.clone(),
            });
            drop(guard);
            ui.set_voice_recording(true);
            ui.set_status(
                trs(
                    "🎙 Запись голоса… Нажмите на микрофон ещё раз для остановки",
                    "🎙 Recording… Tap the mic again to stop",
                )
                .into(),
            );
            let ui_weak_v = ui_weak.clone();
            thread::spawn(move || {
                let mut timed_out = true;
                for _ in 0..240 {
                    thread::sleep(Duration::from_millis(500));
                    if stop.load(Ordering::Relaxed) {
                        timed_out = false;
                        break;
                    }
                }
                if timed_out {
                    if let Some(rec) = voice_state().lock().unwrap().take() {
                        rec.stop.store(true, Ordering::Relaxed);
                        drop(rec.stream);
                    }
                }
                let raw = samples.lock().unwrap().clone();
                let mono = mono_resample(&raw, channels, rate);
                let recognized: Result<String, String> = if mono.len() < 1600 {
                    Err(trs(
                        "Запись слишком короткая — скажите чуть больше",
                        "Recording is too short — say a bit more",
                    )
                    .to_string())
                } else {
                    let _ = write_wav(&wav_path, &mono, 16000);
                    let ui_weak_s = ui_weak_v.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak_s.upgrade() {
                            ui.set_status(
                                trs("Распознавание голоса…", "Transcribing voice…").into(),
                            );
                        }
                    });
                    match ensure_whisper_model(&mut |msg| {
                        let ui_weak_p = ui_weak_v.clone();
                        let _ = slint::invoke_from_event_loop(move || {
                            if let Some(ui) = ui_weak_p.upgrade() {
                                ui.set_status(msg.into());
                            }
                        });
                    })
                    .and_then(|model_path| transcribe_local(&model_path, &mono))
                    {
                        Ok(text) => Ok(text),
                        Err(local_err) => {
                            match request_transcription(&endpoint, &key, &stt_model, &wav_path)
                            {
                                Ok(text) => Ok(text),
                                Err(api_err) => {
                                    Err(format!("{local_err} · API: {api_err}"))
                                }
                            }
                        }
                    }
                };
                let _ = std::fs::remove_file(&wav_path);
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = ui_weak_v.upgrade() {
                        ui.set_voice_recording(false);
                        match recognized {
                            Ok(text) => {
                                if text.trim().is_empty() {
                                    ui.set_status(
                                        trs(
                                            "Речь не распознана — попробуйте ещё раз",
                                            "No speech recognized — try again",
                                        )
                                        .into(),
                                    );
                                } else {
                                    let draft = ui.get_draft_text().to_string();
                                    if draft.trim().is_empty() {
                                        ui.set_draft_text("".into());
                                        ui.set_status(
                                            trs(
                                                "Голос распознан — отправляю…",
                                                "Voice recognized — sending…",
                                            )
                                            .into(),
                                        );
                                        ui.invoke_send_message(text.into());
                                    } else {
                                        let mut draft = draft;
                                        draft.push_str("\n\n");
                                        draft.push_str(&text);
                                        ui.set_draft_text(draft.into());
                                        ui.set_status(
                                            trs(
                                                "Голос распознан — текст добавлен в поле ввода",
                                                "Voice recognized — text appended to the input",
                                            )
                                            .into(),
                                        );
                                    }
                                }
                            }
                            Err(e) => {
                                ui.set_status(
                                    trf("Ошибка распознавания: {}", "Transcription error: {}", &[&e]).into(),
                                );
                            }
                        }
                    }
                });
            });
        }
        Err(e) => {
            ui.set_status(
                trf(
                    "Не удалось начать запись: {}",
                    "Cannot start recording: {}",
                    &[&e],
                )
                .into(),
            );
        }
    }
}

fn ui_toggle_voice() {
    let _ = slint::invoke_from_event_loop(|| {
        let (Some(ui_weak), Some(settings)) = (APP_UI.get(), APP_SETTINGS.get()) else {
            return;
        };
        if let Some(ui) = ui_weak.upgrade() {
            let model_rc = ui.get_connected_models();
            let Some(models) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>() else {
                return;
            };
            toggle_voice_recording(&ui, ui_weak, models, settings);
        }
    });
}

fn ui_show_window() {
    let Some(ui_weak) = APP_UI.get() else { return };
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(ui) = ui_weak.upgrade() {
            let _ = ui.show();
        }
    });
}

fn tray_icon_pixmap() -> Vec<u8> {
    let mut data = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32i32 {
        for x in 0..32i32 {
            let dx = x - 16;
            let dy = y - 16;
            if dx * dx + dy * dy <= 13 * 13 {
                data.extend_from_slice(&[255, 216, 130, 83]);
            } else {
                data.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    data
}

struct AssistantTray;

impl ksni::Tray for AssistantTray {
    fn id(&self) -> String {
        "vireon-assistant".to_string()
    }
    fn title(&self) -> String {
        "Vireon Assistant".to_string()
    }
    fn icon_name(&self) -> String {
        String::new()
    }
    fn icon_pixmap(&self) -> Vec<ksni::Icon> {
        vec![ksni::Icon {
            width: 32,
            height: 32,
            data: tray_icon_pixmap(),
        }]
    }
    fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
        use ksni::menu::*;
        vec![
            StandardItem {
                label: trs("Показать окно", "Show window"),
                activate: Box::new(|_| {
                    ui_show_window();
                }),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: trs("Запись голоса (F1)", "Voice recording (F1)"),
                activate: Box::new(|_| {
                    ui_toggle_voice();
                }),
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            StandardItem {
                label: trs("Выход", "Quit"),
                activate: Box::new(|_| {
                    std::process::exit(0);
                }),
                ..Default::default()
            }
            .into(),
        ]
    }
}

fn spawn_tray() {
    ksni::TrayService::new(AssistantTray).spawn();
}

fn spawn_f1_hotkey() {
    thread::spawn(|| {
        use global_hotkey::hotkey::{Code, HotKey};
        use global_hotkey::{GlobalHotKeyManager, HotKeyState};
        let Ok(manager) = GlobalHotKeyManager::new() else { return };
        let hotkey = HotKey::new(None, Code::F1);
        if manager.register(hotkey).is_err() {
            return;
        }
        let receiver = global_hotkey::GlobalHotKeyEvent::receiver();
        loop {
            let Ok(event) = receiver.recv() else { break };
            if event.state() == HotKeyState::Pressed {
                ui_toggle_voice();
            }
        }
    });
}

fn main() -> Result<(), slint::PlatformError> {
    let ui = AppWindow::new()?;

    let models = Rc::new(VecModel::<ModelInfo>::default());
    ui.set_connected_models(ModelRc::from(models.clone()));
    let chat = Rc::new(VecModel::<ChatMsg>::default());
    ui.set_chat_history(ModelRc::from(chat.clone()));

    let mut loaded_sessions = load_sessions().0;
    loaded_sessions.truncate(1);
    if let Some(s) = loaded_sessions.first_mut() {
        if s.messages.len() > 10 {
            let start = s.messages.len() - 10;
            s.messages.drain(..start);
        }
    }
    let sessions = Arc::new(Mutex::new(if loaded_sessions.is_empty() {
        vec![ChatSession {
            title: String::new(),
            messages: Vec::new(),
        }]
    } else {
        loaded_sessions
    }));
    let active = Rc::new(std::cell::Cell::new(0usize));
    {
        let cur = sessions.lock().unwrap()[0].clone();
        load_chat_into_ui(&ui, &cur);
    }

    let app_settings = Arc::new(Mutex::new(load_settings()));
    {
        let s = app_settings.lock().unwrap().clone();
        LANG_EN.store(s.lang_en, std::sync::atomic::Ordering::SeqCst);
        apply_theme(&ui, s.theme_id);
        ui.global::<L10n>().set_en(s.lang_en);
        ui.set_theme_id(s.theme_id);
        ui.set_lang_en(s.lang_en);
        ui.set_opt_auto_scroll(s.auto_scroll);
        ui.set_opt_open_last(s.open_last_chat);
        ui.set_gen_temperature_text(format!("{}", s.gen_temperature).into());
        ui.set_gen_streaming(s.gen_streaming);
        ui.set_gen_hashing(s.gen_hashing);
        set_gen_options(s.gen_temperature, s.gen_hashing);
        ui.set_sys_prompt_default(s.sys_default.text.clone().into());
        ui.set_sys_prompt_default_on(s.sys_default.enabled);
        for m in &s.models {
            models.push(ModelInfo {
                name: m.name.clone().into(),
                id: m.id.clone().into(),
                power: m.power.clone().into(),
                url: m.url.clone().into(),
                key: m.key.clone().into(),
                keys: ModelRc::from(Rc::new(VecModel::from(
                    m.keys.iter().map(|k| k.clone().into()).collect::<Vec<slint::SharedString>>(),
                ))),
                key_index: m.key_index as i32,
                manual: m.manual,
                local: is_local_url(&m.url),
                prompt_set: s
                    .model_prompts
                    .get(&m.name)
                    .map(|p| p.enabled && !p.text.trim().is_empty())
                    .unwrap_or(false),
            });
        }
        if let Some(first) = models.iter().next() {
            ui.set_selected_model(first.name.clone());
        }
        ui.set_voice_model(s.voice_model.clone().into());
        refresh_phrases_ui(&ui, &s);
        refresh_tts_ui(&ui, &s);
    }
    if !ui.get_opt_open_last() {
        let mut st = sessions.lock().unwrap();
        if let Some(s) = st.first_mut() {
            s.title = String::new();
            s.messages.clear();
        }
        load_chat_into_ui(
            &ui,
            &ChatSession {
                title: String::new(),
                messages: Vec::new(),
            },
        );
        save_sessions(&st, 0);
    }

    let _ = APP_UI.set(ui.as_weak());
    let _ = APP_SETTINGS.set(app_settings.clone());
    {
        let ui_weak_tray = ui.as_weak();
        ui.window().on_close_requested(move || {
            if let Some(ui) = ui_weak_tray.upgrade() {
                let _ = ui.hide();
            }
            slint::CloseRequestResponse::KeepWindowShown
        });
    }
    spawn_tray();
    spawn_f1_hotkey();

    ui.on_pick_attach_file(move || {
        let Some(path) = ask_open_file_path() else {
            return "".into();
        };
        const MAX_ATTACH: u64 = 200 * 1024;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) > MAX_ATTACH {
            return trf(
                "\n\n[Файл «{}» слишком большой — максимум 200 КБ]",
                "\n\n[File \"{}\" is too large — 200 KB max]",
                &[&name],
            )
            .into();
        }
        match std::fs::read_to_string(&path) {
            Ok(content) => trf(
                "\n\n[Файл: {}]\n{}",
                "\n\n[File: {}]\n{}",
                &[&name, &content],
            )
            .into(),
            Err(_) => trs("\n\n[Не удалось прочитать файл]", "\n\n[Could not read the file]").into(),
        }
    });
    let ui_weak = ui.as_weak();
    let models_add = models.clone();
    let settings_add = app_settings.clone();
    ui.on_add_model(move |name, id, url, key, power| {
        let ui = ui_weak.upgrade().unwrap();
        let name = name.trim().to_string();
        let mut mid = id.trim().to_string();
        let url = url.trim().to_string();
        if name.is_empty() || url.is_empty() {
            ui.set_settings_error(trs("Заполните название и адрес", "Fill in the name and address").into());
            return;
        }
        if mid.is_empty() {
            mid = name.clone();
        }
        if models_add.iter().any(|m| m.name.as_str() == name) {
            ui.set_settings_error(trs("Модель с таким названием уже подключена", "A model with this name is already connected").into());
            return;
        }
        if models_add.iter().any(|m| m.id.as_str() == mid) {
            ui.set_settings_error(trs("Модель с таким ID уже подключена", "A model with this ID is already connected").into());
            return;
        }
        ui.set_settings_error("".into());
        models_add.push(ModelInfo {
            name: name.clone().into(),
            id: mid.into(),
            power,
            url: url.clone().into(),
            key: key.trim().to_string().into(),
            keys: ModelRc::from(Rc::new(VecModel::from(vec![key.trim().to_string().into()]))),
            key_index: 0,
            manual: true,
            local: is_local_url(&url),
            prompt_set: false,
        });
        ui.set_selected_model(name.into());
        {
            let mut st = settings_add.lock().unwrap();
            sync_models_settings(&models_add, &mut st);
            save_settings(&st);
        }
    });

    let models_power = models.clone();
    let settings_power = app_settings.clone();
    ui.on_set_model_power(move |index, power| {
        let model_rc = ModelRc::from(models_power.clone());
        let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>()
        else {
            return;
        };
        if index < 0 {
            return;
        }
        let index = index as usize;
        if index >= vec_model.row_count() {
            return;
        }
        let mut row = vec_model.row_data(index).unwrap();
        row.power = power;
        vec_model.set_row_data(index, row);
        {
            let mut st = settings_power.lock().unwrap();
            sync_models_settings(&models_power, &mut st);
            save_settings(&st);
        }
    });

    let ui_weak = ui.as_weak();
    let models_remove = models.clone();
    let settings_remove = app_settings.clone();
    ui.on_remove_model(move |index| {
        let ui = ui_weak.upgrade().unwrap();
        let model_rc = ModelRc::from(models_remove.clone());
        let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>()
        else {
            return;
        };
        if index < 0 {
            return;
        }
        let index = index as usize;
        if index >= vec_model.row_count() {
            return;
        }
        let removed = vec_model.remove(index);
        {
            let mut s = settings_remove.lock().unwrap();
            s.model_prompts.remove(removed.name.as_str());
        }
        if ui.get_selected_model() == removed.name {
            let next = vec_model
                .iter()
                .next()
                .map(|m| m.name)
                .unwrap_or_default();
            ui.set_selected_model(next);
        }
    });

    let ui_weak = ui.as_weak();
    let models_edit = models.clone();
    ui.on_edit_model(move |index| {
        let ui = ui_weak.upgrade().unwrap();
        let model_rc = ModelRc::from(models_edit.clone());
        let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>()
        else {
            return;
        };
        if index < 0 {
            return;
        }
        let Some(row) = vec_model.row_data(index as usize) else {
            return;
        };
        ui.set_model_edit_index(index);
        ui.set_model_edit_name(row.name.clone());
        ui.set_model_edit_id(row.id.clone());
        ui.set_model_edit_url(row.url.clone());
        ui.set_model_edit_active(row.key_index);
        let keys: Vec<slint::SharedString> = row.keys.iter().map(|k| k.clone()).collect();
        ui.set_model_edit_keys(ModelRc::from(Rc::new(VecModel::from(keys))));
        ui.set_model_edit_error("".into());
        ui.set_model_edit_open(true);
    });

    let ui_weak = ui.as_weak();
    let models_save = models.clone();
    let settings_save = app_settings.clone();
    ui.on_save_model_edit(move |index, name, id, url| {
        let ui = ui_weak.upgrade().unwrap();
        let model_rc = ModelRc::from(models_save.clone());
        let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>()
        else {
            return;
        };
        if index < 0 || index as usize >= vec_model.row_count() {
            return;
        }
        let index = index as usize;
        let name = name.trim().to_string();
        let mut mid = id.trim().to_string();
        let url = url.trim().to_string();
        if name.is_empty() || url.is_empty() {
            ui.set_model_edit_error(
                trs("Заполните название и адрес", "Fill in the name and address").into(),
            );
            return;
        }
        if mid.is_empty() {
            mid = name.clone();
        }
        let mut row = vec_model.row_data(index).unwrap();
        let old_name = row.name.to_string();
        let old_id = row.id.to_string();
        if name != old_name && vec_model.iter().any(|m| m.name.as_str() == name) {
            ui.set_model_edit_error(
                trs("Модель с таким названием уже подключена", "A model with this name is already connected").into(),
            );
            return;
        }
        if mid != old_id && vec_model.iter().any(|m| m.id.as_str() == mid) {
            ui.set_model_edit_error(
                trs("Модель с таким ID уже подключена", "A model with this ID is already connected").into(),
            );
            return;
        }
        row.name = name.clone().into();
        row.id = mid.into();
        row.url = url.clone().into();
        row.local = is_local_url(&url);
        vec_model.set_row_data(index, row);
        if name != old_name {
            if ui.get_selected_model() == old_name {
                ui.set_selected_model(name.clone().into());
            }
            let mut st = settings_save.lock().unwrap();
            if let Some(p) = st.model_prompts.remove(old_name.as_str()) {
                st.model_prompts.insert(name.clone(), p);
            }
            drop(st);
        }
        {
            let mut st = settings_save.lock().unwrap();
            sync_models_settings(&models_save, &mut st);
            save_settings(&st);
        }
        ui.set_model_edit_error("".into());
        ui.set_model_edit_open(false);
    });

    let ui_weak = ui.as_weak();
    let models_keyadd = models.clone();
    let settings_keyadd = app_settings.clone();
    ui.on_add_model_key(move |index| {
        let ui = ui_weak.upgrade().unwrap();
        let model_rc = ModelRc::from(models_keyadd.clone());
        let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>()
        else {
            return;
        };
        if index < 0 || index as usize >= vec_model.row_count() {
            return;
        }
        let index = index as usize;
        let mut row = vec_model.row_data(index).unwrap();
        let mut keys: Vec<slint::SharedString> = row.keys.iter().map(|k| k.clone()).collect();
        keys.push("".into());
        row.keys = ModelRc::from(Rc::new(VecModel::from(keys.clone())));
        vec_model.set_row_data(index, row);
        ui.set_model_edit_keys(ModelRc::from(Rc::new(VecModel::from(keys))));
        let mut st = settings_keyadd.lock().unwrap();
        sync_models_settings(&models_keyadd, &mut st);
        save_settings(&st);
    });

    let ui_weak = ui.as_weak();
    let models_keyrm = models.clone();
    let settings_keyrm = app_settings.clone();
    ui.on_remove_model_key(move |index, key_idx| {
        let ui = ui_weak.upgrade().unwrap();
        let model_rc = ModelRc::from(models_keyrm.clone());
        let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>()
        else {
            return;
        };
        if index < 0 || key_idx < 0 {
            return;
        }
        let index = index as usize;
        let key_idx = key_idx as usize;
        if index >= vec_model.row_count() {
            return;
        }
        let mut row = vec_model.row_data(index).unwrap();
        let mut keys: Vec<slint::SharedString> = row.keys.iter().map(|k| k.clone()).collect();
        if key_idx >= keys.len() {
            return;
        }
        keys.remove(key_idx);
        let active = (row.key_index.max(0) as usize).min(keys.len().saturating_sub(1));
        row.key_index = active as i32;
        row.key = keys.get(active).cloned().unwrap_or_default();
        row.keys = ModelRc::from(Rc::new(VecModel::from(keys.clone())));
        vec_model.set_row_data(index, row);
        ui.set_model_edit_keys(ModelRc::from(Rc::new(VecModel::from(keys))));
        ui.set_model_edit_active(active as i32);
        let mut st = settings_keyrm.lock().unwrap();
        sync_models_settings(&models_keyrm, &mut st);
        save_settings(&st);
    });

    let models_keychg = models.clone();
    let settings_keychg = app_settings.clone();
    ui.on_change_model_key(move |index, key_idx, text| {
        let model_rc = ModelRc::from(models_keychg.clone());
        let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>()
        else {
            return;
        };
        if index < 0 || key_idx < 0 {
            return;
        }
        let index = index as usize;
        let key_idx = key_idx as usize;
        if index >= vec_model.row_count() {
            return;
        }
        let mut row = vec_model.row_data(index).unwrap();
        let mut keys: Vec<slint::SharedString> = row.keys.iter().map(|k| k.clone()).collect();
        if key_idx >= keys.len() {
            return;
        }
        keys[key_idx] = text.trim().into();
        if key_idx == row.key_index.max(0) as usize {
            row.key = keys[key_idx].clone();
        }
        row.keys = ModelRc::from(Rc::new(VecModel::from(keys)));
        vec_model.set_row_data(index, row);
        let mut st = settings_keychg.lock().unwrap();
        sync_models_settings(&models_keychg, &mut st);
        save_settings(&st);
    });

    let ui_weak = ui.as_weak();
    ui.on_download_file(move |filename, code| {
        let ui = ui_weak.upgrade().unwrap();
        let fname = sanitize_filename(&filename);
        if fname.is_empty() {
            ui.set_status(trs("Не удалось определить имя файла", "Could not determine the file name").into());
            return;
        }
        match ask_save_path(&fname) {
            Some(path) => match std::fs::write(&path, code.as_str()) {
                Ok(_) => ui.set_status(
                    trf("Файл сохранён: {}", "File saved: {}", &[&path.display().to_string()]).into(),
                ),
                Err(e) => ui.set_status(trf("Ошибка сохранения: {}", "Save error: {}", &[&e.to_string()]).into()),
            },
            None => ui.set_status(trs("Сохранение отменено", "Save cancelled").into()),
        }
    });

    let ui_weak = ui.as_weak();
    ui.on_attach_file(move || {
        let ui = ui_weak.upgrade().unwrap();
        let paths = ask_open_paths();
        if paths.is_empty() {
            ui.set_status(trs("Выбор файла отменён", "File selection cancelled").into());
            return;
        }
        let mut added = 0usize;
        for path in paths {
            let meta = match std::fs::metadata(&path) {
                Ok(m) => m,
                Err(e) => {
                    ui.set_status(
                        trf(
                            "Не удалось прочитать файл: {}",
                            "Cannot read file: {}",
                            &[&e.to_string()],
                        )
                        .into(),
                    );
                    continue;
                }
            };
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let ext = path
                .extension()
                .map(|e| e.to_string_lossy().to_string())
                .unwrap_or_default();
            let size_str = human_size(meta.len());
            if let Some(mime) = is_image_ext(&ext) {
                if meta.len() > 20 * 1024 * 1024 {
                    ui.set_status(
                        trf(
                            "Изображение {} слишком большое (максимум 20 МБ)",
                            "Image {} is too large (max 20 MB)",
                            &[&name],
                        )
                        .into(),
                    );
                    continue;
                }
                match std::fs::read(&path) {
                    Ok(data) => {
                        let kind = mime.split('/').nth(1).unwrap_or(mime);
                        attachments().lock().unwrap().push(AttachedFile {
                            name: name.clone(),
                            meta: format!("{}, {}", kind, size_str),
                            text: None,
                            mime: Some(mime.to_string()),
                            data,
                        });
                        added += 1;
                    }
                    Err(e) => {
                        ui.set_status(
                            trf(
                                "Не удалось прочитать файл: {}",
                                "Cannot read file: {}",
                                &[&e.to_string()],
                            )
                            .into(),
                        );
                    }
                }
            } else {
                if meta.len() > 10 * 1024 * 1024 {
                    ui.set_status(
                        trf(
                            "Файл {} слишком большой (максимум 10 МБ)",
                            "File {} is too large (max 10 MB)",
                            &[&name],
                        )
                        .into(),
                    );
                    continue;
                }
                match std::fs::read_to_string(&path) {
                    Ok(content) => {
                        let text = format!("[Файл: {name}]\n```{ext}\n{content}\n```");
                        attachments().lock().unwrap().push(AttachedFile {
                            name: name.clone(),
                            meta: size_str.clone(),
                            text: Some(text),
                            mime: None,
                            data: Vec::new(),
                        });
                        added += 1;
                    }
                    Err(_) => {
                        attachments().lock().unwrap().push(AttachedFile {
                            name: name.clone(),
                            meta: trf("бинарный, {}", "binary, {}", &[&size_str])
                                .to_string(),
                            text: Some(format!(
                                "[Файл: {name} — бинарный, {size_str}, содержимое не вставлено]"
                            )),
                            mime: None,
                            data: Vec::new(),
                        });
                        added += 1;
                    }
                }
            }
        }
        refresh_attachments(&ui);
        if added > 0 {
            ui.set_status(
                trf(
                    "Вложений добавлено: {}",
                    "Attachments added: {}",
                    &[&added],
                )
                .into(),
            );
        }
    });

    let ui_weak = ui.as_weak();
    ui.on_remove_attachment(move |index| {
        let ui = ui_weak.upgrade().unwrap();
        let idx = index as usize;
        let mut files = attachments().lock().unwrap();
        if idx < files.len() {
            files.remove(idx);
        }
        drop(files);
        refresh_attachments(&ui);
    });

    let ui_weak = ui.as_weak();
    let models_voice = models.clone();
    let settings_voice = app_settings.clone();
    ui.on_toggle_voice(move || {
        let ui = ui_weak.upgrade().unwrap();
        toggle_voice_recording(&ui, &ui_weak, models_voice.as_ref(), &settings_voice);
    });

    let ui_weak = ui.as_weak();
    let models_refresh = models.clone();
    let settings_refresh = app_settings.clone();
    ui.on_refresh_models(move |url_in, key_in| {
        let ui = ui_weak.upgrade().unwrap();
        let mut url = url_in.trim().to_string();
        let mut key = key_in.trim().to_string();
        if url.is_empty() {
            for m in models_refresh.iter() {
                if !m.url.is_empty() {
                    url = m.url.to_string();
                    key = m.key.to_string();
                    break;
                }
            }
        }
        ui.set_settings_error("".into());
        if url.is_empty() {
            ui.set_settings_status(
                trs(
                    "Ищу локальные серверы (Ollama :11434, LM Studio :1234)...",
                    "Looking for local servers (Ollama :11434, LM Studio :1234)...",
                )
                .into(),
            );
        } else {
            ui.set_settings_status(trs("Загрузка списка моделей...", "Loading model list...").into());
        }
        let ui_weak2 = ui_weak.clone();
        let url_c = url.clone();
        let key_c = key.clone();
        let settings_models = settings_refresh.clone();
        thread::spawn(move || {
            let mut url = url_c;
            let mut key = key_c;
            if url.is_empty() {
                for cand in [
                    "http://127.0.0.1:11434",
                    "http://127.0.0.1:1234",
                    "http://127.0.0.1:8080",
                    "http://127.0.0.1:8000",
                ] {
                    if let Ok(list) = fetch_models(cand, "") {
                        if !list.is_empty() {
                            url = cand.to_string();
                            key = String::new();
                            break;
                        }
                    }
                }
                if url.is_empty() {
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak2.upgrade() {
                            ui.set_settings_status("".into());
                            ui.set_settings_error(
                                trs(
                                    "Локальные серверы не найдены — укажите адрес вручную",
                                    "No local servers found — specify the address manually",
                                )
                                .into(),
                            );
                        }
                    });
                    return;
                }
            }
            let result = fetch_models(&url, &key);
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(ui) = ui_weak2.upgrade() {
                    match result {
                        Ok(list) => {
                            let model_rc = ui.get_connected_models();
                            let Some(vec_model) =
                                model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>()
                            else {
                                return;
                            };
                            let manual: Vec<ModelInfo> =
                                vec_model.iter().filter(|m| m.manual).collect();
                            let mut rows = manual.clone();
                            for id in &list {
                                if rows.iter().any(|m| m.id.as_str() == id.as_str()) {
                                    continue;
                                }
                                rows.push(ModelInfo {
                                    name: id.clone().into(),
                                    id: id.clone().into(),
                                    power: "Средняя".into(),
                                    url: url.clone().into(),
                                    key: key.clone().into(),
                                    keys: ModelRc::from(Rc::new(VecModel::from(vec![key.clone().into()]))),
                                    key_index: 0,
                                    manual: false,
                                    local: is_local_url(&url),
                                    prompt_set: settings_models
                                        .lock()
                                        .unwrap()
                                        .model_prompts
                                        .get(id.as_str())
                                        .map(|p| p.enabled && !p.text.trim().is_empty())
                                        .unwrap_or(false),
                                });
                            }
                            let added = rows.len() - manual.len();
                            vec_model.set_vec(rows);
                            {
                                let mut st = settings_models.lock().unwrap();
                                sync_models_settings(&vec_model, &mut st);
                                save_settings(&st);
                            }
                            ui.set_settings_status(
                                trf(
                                    "Найдено моделей: {} (всего: {})",
                                    "Found {} models (total: {})",
                                    &[&added.to_string(), &vec_model.row_count().to_string()],
                                )
                                .into(),
                            );
                            if ui.get_selected_model().is_empty() {
                                if let Some(first) = vec_model.iter().next() {
                                    ui.set_selected_model(first.name.clone());
                                }
                            }
                        }
                        Err(e) => {
                            ui.set_settings_status("".into());
                            ui.set_settings_error(trf("Ошибка: {}", "Error: {}", &[&e]).into());
                        }
                    }
                }
            });
        });
    });

    let ui_weak = ui.as_weak();
    let models_send = models.clone();
    let chat_send = chat.clone();
    let sessions_send = sessions.clone();
    let active_send = active.clone();
    let settings_send = app_settings.clone();
    ui.on_send_message(move |text| {
        let ui = ui_weak.upgrade().unwrap();
        let text = text.trim().to_string();
        if text.is_empty() {
            return;
        }
        maybe_play_phrase(&text, &settings_send.lock().unwrap());
        let selected = ui.get_selected_model().to_string();
        let cfg = models_send
            .iter()
            .find(|m| m.name.as_str() == selected)
            .map(|m| ModelCfg::from_info(&m));
        let Some(cfg) = cfg else {
            ui.set_status(trs("Модель не подключена — добавьте её в настройках", "No model connected — add one in Settings").into());
            return;
        };
        let send_idx = active_send.get();
        if send_idx >= sessions_send.lock().unwrap().len() {
            return;
        }
        let files: Vec<AttachedFile> = std::mem::take(&mut *attachments().lock().unwrap());
        refresh_attachments(&ui);
        let mut display = text.clone();
        if !files.is_empty() {
            let marks = files
                .iter()
                .map(|f| format!("[📎 {} ({})]", f.name, f.meta))
                .collect::<Vec<_>>()
                .join("\n");
            display.push_str("\n\n");
            display.push_str(&marks);
        }
        let file_texts: Vec<String> = files.iter().filter_map(|f| f.text.clone()).collect();
        let images: Vec<(String, String)> = files
            .iter()
            .filter(|f| f.mime.is_some())
            .map(|f| (f.mime.clone().unwrap(), base64_encode(&f.data)))
            .collect();
        {
            let mut store = sessions_send.lock().unwrap();
            if store[send_idx].title.is_empty() {
                store[send_idx].title = chat_title_from(&text);
            }
            store[send_idx].messages.push(("user".into(), display.clone()));
        }
        chat_send.push(ChatMsg {
            role: "user".into(),
            blocks: user_msg_blocks(&text, &files),
        });
        save_sessions(&sessions_send.lock().unwrap(), send_idx);
        ui.set_generating(true);
        ui.set_status(trf("Отправка запроса к {}...", "Sending request to {}...", &[&cfg.name]).into());
        diag_log(&format!(
            "отправка: модель «{}», url={}, стриминг={}",
            cfg.name,
            cfg.url,
            settings_send.lock().unwrap().gen_streaming
        ));
        start_gen_status_timer(ui_weak.clone());
        diag_log("таймер статуса запущен");
        let snapshot = sessions_send.lock().unwrap()[send_idx].messages.clone();
        let sys_prompt = merge_system_prompts(&[
            system_prompt_for(&settings_send.lock().unwrap(), &cfg.name),
            phrases_prompt(&settings_send.lock().unwrap()),
        ]);
        let mut msgs = with_system_prompt(&snapshot, sys_prompt.as_deref());
        diag_log(&format!("промпт готов: {} сообщений в запросе", msgs.len()));
        let ui_weak2 = ui_weak.clone();
        {
            let ui_weak_s = ui_weak.clone();
            slint::Timer::single_shot(Duration::from_millis(50), move || {
                if let Some(ui) = ui_weak_s.upgrade() {
                    if ui.get_opt_auto_scroll() {
                        scroll_chat_to_bottom(&ui);
                    }
                }
            });
        }
        let sessions_answer = sessions_send.clone();
        let use_streaming = settings_send.lock().unwrap().gen_streaming;
        let stream_rendered = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ui_weak_keys = ui_weak2.clone();
        let settings_keys = settings_send.clone();
        let settings_answer = settings_send.clone();
        diag_log("создаю поток запроса");
        thread::spawn(move || {
            diag_log("запрос к LLM запущен");
            let model_name = cfg.name.clone();
            let mut on_switch = |idx: usize, key: String| {
                persist_active_key(&ui_weak_keys, &settings_keys, &model_name, idx, &key);
            };
            inject_attachments(&mut msgs, &file_texts);
            let acc = Arc::new(std::sync::Mutex::new(String::new()));
            let tts_stream_stop = if use_streaming {
                Some(tts_stream_begin(acc.clone(), settings_answer.clone()))
            } else {
                None
            };
            let result = if use_streaming {
                match request_chat_stream_keys(
                    &cfg,
                    &msgs,
                    &images,
                    &acc,
                    send_idx,
                    &ui_weak2,
                    &stream_rendered,
                    &mut on_switch,
                ) {
                    Ok(answer) => Ok(answer),
                    Err(e) => {
                        let partial = acc.lock().unwrap().clone();
                        if partial.trim().is_empty() {
                            Err(e)
                        } else {
                            Ok(partial)
                        }
                    }
                }
            } else {
                request_chat_keys(&cfg, &msgs, &images, &mut on_switch)
            };
            if let Some(stop) = &tts_stream_stop {
                *stop.lock().unwrap() = true;
            }
            match &result {
                Ok(a) => diag_log(&format!("ответ получен ({} символов)", a.chars().count())),
                Err(e) => diag_log(&format!("ошибка запроса: {e}")),
            }
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(ui) = ui_weak2.upgrade() {
                    ui.set_generating(false);
                    match result {
                        Ok(answer) => {
                            let cleared = {
                                let mut store = sessions_answer.lock().unwrap();
                                if send_idx < store.len() {
                                    store[send_idx]
                                        .messages
                                        .push(("assistant".into(), answer.clone()));
                                    if store[send_idx].messages.len() >= 10 {
                                        store[send_idx].messages.clear();
                                        store[send_idx].title = String::new();
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            };
                            let active_now = 0usize;
                            let already_streamed =
                                use_streaming && stream_rendered.load(std::sync::atomic::Ordering::SeqCst);
                            if active_now == send_idx && !already_streamed {
                                let model = ui.get_chat_history();
                                if let Some(vm) = model.as_any().downcast_ref::<VecModel<ChatMsg>>() {
                                    if cleared {
                                        vm.set_vec(Vec::new());
                                    } else {
                                        vm.push(ChatMsg {
                                            role: "assistant".into(),
                                            blocks: parse_markdown(&answer),
                                        });
                                    }
                                }
                            } else if cleared {
                                let model = ui.get_chat_history();
                                if let Some(vm) = model.as_any().downcast_ref::<VecModel<ChatMsg>>() {
                                    vm.set_vec(Vec::new());
                                }
                            }
                            save_sessions(&sessions_answer.lock().unwrap(), active_now);
                            ui.set_status("".into());
                            if !use_streaming {
                                let answer_tts = answer.clone();
                                let settings_tts = settings_answer.clone();
                                thread::spawn(move || {
                                    let s = settings_tts.lock().unwrap().clone();
                                    tts_enqueue(answer_tts.trim().to_string(), &s, false);
                                });
                            }
                        }
                        Err(e) => {
                            ui.set_status(trf("Ошибка: {}", "Error: {}", &[&e]).into());
                        }
                    }
                    let ui_weak_s = ui_weak2.clone();
                    slint::Timer::single_shot(Duration::from_millis(50), move || {
                        if let Some(ui) = ui_weak_s.upgrade() {
                            if ui.get_opt_auto_scroll() {
                                scroll_chat_to_bottom(&ui);
                            }
                        }
                    });
                }
            });
        });
    });

    let ui_weak = ui.as_weak();
    let settings_theme = app_settings.clone();
    ui.on_theme_changed(move |id| {
        let ui = ui_weak.upgrade().unwrap();
        apply_theme(&ui, id);
        ui.set_theme_id(id);
        let mut s = settings_theme.lock().unwrap();
        s.theme_id = id;
        save_settings(&s);
    });

    let ui_weak = ui.as_weak();
    let settings_lang = app_settings.clone();
    ui.on_lang_changed(move |en| {
        let ui = ui_weak.upgrade().unwrap();
        LANG_EN.store(en, std::sync::atomic::Ordering::SeqCst);
        ui.global::<L10n>().set_en(en);
        ui.set_lang_en(en);
        let mut s = settings_lang.lock().unwrap();
        s.lang_en = en;
        save_settings(&s);
    });

    let ui_weak = ui.as_weak();
    let settings_opts = app_settings.clone();
    ui.on_opts_changed(move || {
        let ui = ui_weak.upgrade().unwrap();
        let mut s = settings_opts.lock().unwrap();
        s.auto_scroll = ui.get_opt_auto_scroll();
        s.open_last_chat = ui.get_opt_open_last();
        save_settings(&s);
    });

    let ui_weak = ui.as_weak();
    let settings_chatgen = app_settings.clone();
    ui.on_chatgen_changed(move || {
        let ui = ui_weak.upgrade().unwrap();
        let text = ui.get_gen_temperature_text().trim().replace(',', ".");
        let mut s = settings_chatgen.lock().unwrap();
        if let Ok(v) = text.parse::<f32>() {
            let v = v.clamp(0.0, 2.0);
            s.gen_temperature = v;
            ui.set_gen_temperature_text(format!("{v}").into());
        }
        s.gen_streaming = ui.get_gen_streaming();
        s.gen_hashing = ui.get_gen_hashing();
        set_gen_options(s.gen_temperature, s.gen_hashing);
        save_settings(&s);
    });

    let settings_voice = app_settings.clone();
    ui.on_voice_changed(move |model| {
        let mut s = settings_voice.lock().unwrap();
        s.voice_model = model.trim().to_string();
        if s.voice_model.is_empty() {
            s.voice_model = "whisper-1".to_string();
        }
        save_settings(&s);
    });

    let settings_phr = app_settings.clone();
    let ui_phr = ui.as_weak();
    ui.on_phrases_changed(move || {
        let Some(ui) = ui_phr.upgrade() else {
            return;
        };
        let mut s = settings_phr.lock().unwrap();
        s.phrases_enabled = ui.get_phrases_enabled();
        save_settings(&s);
    });

    let settings_cnt = app_settings.clone();
    let ui_cnt = ui.as_weak();
    ui.on_greet_count_changed(move |text| {
        let Some(ui) = ui_cnt.upgrade() else {
            return;
        };
        let mut s = settings_cnt.lock().unwrap();
        let n = text
            .trim()
            .parse::<usize>()
            .unwrap_or(s.phrases_greeting_count)
            .clamp(1, 5);
        s.phrases_greeting_count = n;
        ui.set_phrases_count_text(format!("{n}").into());
        save_settings(&s);
        refresh_phrases_ui(&ui, &s);
    });

    let settings_gtext = app_settings.clone();
    ui.on_greeting_changed(move |idx, text| {
        let i = idx.clamp(0, 4) as usize;
        let mut s = settings_gtext.lock().unwrap();
        while s.phrases_greetings.len() < 5 {
            s.phrases_greetings.push(String::new());
        }
        s.phrases_greetings[i] = text.trim().to_string();
        save_settings(&s);
    });

    let settings_atext = app_settings.clone();
    ui.on_ack_changed(move |text| {
        let mut s = settings_atext.lock().unwrap();
        s.phrases_ack = text.trim().to_string();
        save_settings(&s);
    });

    let settings_tts = app_settings.clone();
    let ui_tts = ui.as_weak();
    ui.on_tts_changed(move || {
        let Some(ui) = ui_tts.upgrade() else {
            return;
        };
        let mut s = settings_tts.lock().unwrap();
        s.tts_enabled = ui.get_tts_enabled();
        let src = ui.get_tts_source().to_string();
        s.tts_source = match src.as_str() {
            "api" => "api".to_string(),
            "comfy" => "comfy".to_string(),
            _ => "local".to_string(),
        };
        s.tts_url = ui.get_tts_url_text().trim().to_string();
        s.tts_key = ui.get_tts_key_text().trim().to_string();
        s.tts_model = ui.get_tts_model_text().trim().to_string();
        s.tts_voice = ui.get_tts_voice_text().trim().to_string();
        save_settings(&s);
    });

    let ui_ttst = ui.as_weak();
    let settings_ttst = app_settings.clone();
    ui.on_tts_test(move || {
        let Some(ui) = ui_ttst.upgrade() else {
            return;
        };
        let mut s = settings_ttst.lock().unwrap().clone();
        let src = ui.get_tts_source().to_string();
        s.tts_source = match src.as_str() {
            "api" => "api".to_string(),
            "comfy" => "comfy".to_string(),
            _ => "local".to_string(),
        };
        s.tts_url = ui.get_tts_url_text().trim().to_string();
        s.tts_key = ui.get_tts_key_text().trim().to_string();
        s.tts_model = ui.get_tts_model_text().trim().to_string();
        s.tts_voice = ui.get_tts_voice_text().trim().to_string();
        s.tts_enabled = true;
        if s.tts_source == "comfy" && !s.tts_model.contains("0.6") {
            s.tts_model = "1.7B".to_string();
        }
        if s.tts_url.trim().is_empty() {
            ui.set_tts_status(
                trs(
                    "Укажите адрес сервера озвучки (ComfyUI: http://127.0.0.1:8188)",
                    "Set the TTS server address (ComfyUI: http://127.0.0.1:8188)",
                )
                .into(),
            );
            return;
        }
        ui.set_tts_busy(true);
        ui.set_tts_status(
            trs(
                "Тест озвучки: отправляю «Все работает!»…",
                "TTS test: sending “Все работает!”…",
            )
            .into(),
        );
        let ui_test = ui_ttst.clone();
        thread::spawn(move || {
            let ok = tts_synthesize("Все работает!", &s).map(|p| {
                play_audio_file_blocking(&p.to_string_lossy());
                let _ = std::fs::remove_file(&p);
            });
            tts_set_busy(&ui_test, false);
            tts_set_status(
                &ui_test,
                if ok.is_some() {
                    trs(
                        "✓ Тест пройден — озвучка работает",
                        "✓ TTS test passed — voice works",
                    )
                } else {
                    trs(
                        "✗ Тест не удался — проверьте режим, адрес и что сервер/ComfyUI запущен (ноды AILab QwenTTS установлены)",
                        "✗ TTS test failed — check mode, URL, that the server/ComfyUI is running (AILab QwenTTS nodes installed)",
                    )
                }
                .into(),
            );
        });
    });

    let ui_ttsi = ui.as_weak();
    ui.on_tts_install(move || {
        let Some(base) = tts_install_dir() else {
            if let Some(ui) = ui_ttsi.upgrade() {
                ui.set_tts_status(
                    trs("Не найдена домашняя папка", "Home directory not found").into(),
                );
            }
            return;
        };
        if let Some(ui) = ui_ttsi.upgrade() {
            ui.set_tts_busy(true);
            ui.set_tts_progress(0.0);
        }
        tts_set_status(
            &ui_ttsi,
            trs(
                "Установка: клонирую репозиторий сервера...",
                "Installing: cloning the server repository...",
            ),
        );
        let ui_install = ui_ttsi.clone();
        thread::spawn(move || {
            let repo = base.join("qwen3-tts-server");
            if !repo.exists() {
                std::fs::create_dir_all(&base).ok();
                let cloned = Command::new("git")
                    .args([
                        "clone",
                        "--depth",
                        "1",
                        "https://github.com/AEON-7/qwen3-tts-server",
                    ])
                    .arg(&repo)
                    .status();
                if !cloned.map(|s| s.success()).unwrap_or(false) {
                    tts_set_busy(&ui_install, false);
                    tts_set_status(
                        &ui_install,
                        trs(
                            "Ошибка: git clone не удался (проверьте, что git установлен)",
                            "Error: git clone failed (check that git is installed)",
                        ),
                    );
                    return;
                }
            } else {
                tts_set_status(
                    &ui_install,
                    trs(
                        "Сервер уже скачан — обновляю пакеты и модели...",
                        "Server already downloaded — updating packages and models...",
                    ),
                );
            }
            let _ = tts_repair_models(&repo, &ui_install);
            tts_set_status(
                &ui_install,
                trs(
                    "Установка: скачиваю Python-пакеты и модели (~8.5 ГБ, только первый раз)...",
                    "Installing: downloading Python packages and models (~8.5 GB, first time only)...",
                ),
            );
            if !run_install_sh(&repo, &ui_install) {
                return;
            }
            let env_file = repo.join("deploy/tts.env");
            if !env_file.exists() {
                let _ = std::fs::copy(repo.join("deploy/tts.env.rtx5090"), &env_file);
            }
            if let Ok(content) = std::fs::read_to_string(&env_file) {
                if !content
                    .lines()
                    .any(|l| l.trim_start().starts_with("QWEN_TTS_LANGUAGE"))
                {
                    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(&env_file) {
                        use std::io::Write as _;
                        let _ = f.write_all(b"\nQWEN_TTS_LANGUAGE=Russian\n");
                    }
                }
            }
            let _ = std::fs::create_dir_all(base.join("voice-references"));
            sync_voice_references(&base.join("voice-references"));
            let _ = ui_install.upgrade_in_event_loop(|u| {
                u.set_tts_progress(1.0);
                u.set_tts_busy(false);
            });
            tts_set_status(
                &ui_install,
                trs(
                    "Установка завершена. Референсы голоса кладите в папку voice-references, затем нажмите «Запустить сервер».",
                    "Install finished. Put voice references into the voice-references folder, then press \"Start server\".",
                ),
            );
        });
    });

    let app_settings_launch = app_settings.clone();
    let ui_ttsl = ui.as_weak();
    ui.on_tts_launch(move || {
        let Some(base) = tts_install_dir() else {
            if let Some(ui) = ui_ttsl.upgrade() {
                ui.set_tts_status(
                    trs("Не найдена домашняя папка", "Home directory not found").into(),
                );
            }
            return;
        };
        let repo = base.join("qwen3-tts-server");
        if !repo.exists() {
            if let Some(ui) = ui_ttsl.upgrade() {
                ui.set_tts_status(
                    trs(
                        "Сначала нажмите «Установить Qwen-TTS»",
                        "Press \"Install Qwen-TTS\" first",
                    )
                    .into(),
                );
            }
            return;
        }
        if let Some(ui) = ui_ttsl.upgrade() {
            ui.set_tts_busy(true);
            ui.set_tts_progress(0.0);
        }
        let _ = std::fs::create_dir_all(base.join("voice-references"));
        sync_voice_references(&base.join("voice-references"));
        tts_set_status(
            &ui_ttsl,
            trs(
                "Запускаю сервер озвучки (первый старт — несколько минут, ждите)...",
                "Starting the TTS server (first start takes a few minutes, please wait)...",
            ),
        );
        let settings_launch = app_settings_launch.clone();
        let ui_launch = ui_ttsl.clone();
        let voices_dir = base.join("voice-references");
        thread::spawn(move || {
            let env_file = repo.join("deploy/tts.env");
            upsert_env_var(
                &env_file,
                "PYTORCH_CUDA_ALLOC_CONF",
                "expandable_segments:True",
            );
            upsert_env_var(&env_file, "QWEN_TTS_COMPILE", "none");
            upsert_env_var(&env_file, "QWEN_TTS_MAX_SEQ_LEN", "1024");
            if let Some(dir_str) = voices_dir.to_str() {
                upsert_env_var(&env_file, "QWEN_TTS_VOICES_DIR", dir_str);
            }
            if let Some(d) = find_model_dir(&repo.join("models"), "VoiceDesign") {
                upsert_env_var(
                    &env_file,
                    "QWEN_TTS_DESIGN_MODEL",
                    &format!("models/{d}"),
                );
            }
            if let Some(d) = find_model_dir(&repo.join("models"), "Base") {
                upsert_env_var(
                    &env_file,
                    "QWEN_TTS_CLONE_MODEL",
                    &format!("models/{d}"),
                );
            }
            let _ = tts_repair_models(&repo, &ui_launch);
            if find_model_dir(&repo.join("models"), "VoiceDesign").is_none()
                || find_model_dir(&repo.join("models"), "Base").is_none()
            {
                tts_set_status(
                    &ui_launch,
                    trs(
                        "Модели не докачаны — запускаю установку (только недостающее)...",
                        "Models are incomplete — running installation (only what is missing)...",
                    ),
                );
                if !run_install_sh(&repo, &ui_launch) {
                    return;
                }
                if let Some(d) = find_model_dir(&repo.join("models"), "VoiceDesign") {
                    upsert_env_var(
                        &env_file,
                        "QWEN_TTS_DESIGN_MODEL",
                        &format!("models/{d}"),
                    );
                }
                if let Some(d) = find_model_dir(&repo.join("models"), "Base") {
                    upsert_env_var(
                        &env_file,
                        "QWEN_TTS_CLONE_MODEL",
                        &format!("models/{d}"),
                    );
                }
            }
            let log_path = repo.join("tts-server.log");
            let log = std::fs::File::create(&log_path);
            let mut cmd = Command::new("bash");
            cmd.arg("deploy/run-tts.sh").current_dir(&repo);
            match log {
                Ok(f) => {
                    if let Ok(err_f) = f.try_clone() {
                        cmd.stderr(std::process::Stdio::from(err_f));
                    }
                    cmd.stdout(std::process::Stdio::from(f));
                }
                Err(_) => {
                    cmd.stdout(std::process::Stdio::null());
                    cmd.stderr(std::process::Stdio::null());
                }
            }
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(_) => {
                    tts_set_busy(&ui_launch, false);
                    tts_set_status(
                        &ui_launch,
                        trs(
                            "Не удалось запустить run-tts.sh — смотрите tts-server.log",
                            "Failed to start run-tts.sh — see tts-server.log",
                        ),
                    );
                    return;
                }
            };
            let mut ready = false;
            let mut exited = false;
            for attempt in 0..120 {
                thread::sleep(Duration::from_secs(3));
                if let Ok(Some(_)) = child.try_wait() {
                    exited = true;
                    break;
                }
                tts_set_progress(&ui_launch, (attempt + 1) as f32 / 120.0);
                if let Ok(resp) = ureq::get("http://127.0.0.1:8002/health")
                    .timeout(Duration::from_secs(2))
                    .call()
                {
                    if resp.status() == 200 {
                        ready = true;
                        break;
                    }
                }
            }
            if !ready {
                tts_set_busy(&ui_launch, false);
                tts_set_progress(&ui_launch, 0.0);
                let tail = log_tail(&log_path, 5, 300);
                let msg = if exited {
                    trs(
                        "Сервер завершился с ошибкой. Лог: {tail}",
                        "Server exited with an error. Log: {tail}",
                    )
                } else {
                    trs(
                        "Сервер не ответил за 6 минут. Лог: {tail}",
                        "Server did not answer within 6 minutes. Log: {tail}",
                    )
                };
                let msg = msg.replace("{tail}", &tail);
                tts_set_status(&ui_launch, msg);
                return;
            }
            let voice = first_voice_name(&voices_dir).or_else(|| first_voice_name(&repo.join("voices")));
            {
                let mut s = settings_launch.lock().unwrap();
                s.tts_enabled = true;
                s.tts_source = "local".to_string();
                s.tts_url = "http://127.0.0.1:8002".to_string();
                s.tts_model = "qwen3-tts-clone".to_string();
                if let Some(v) = &voice {
                    s.tts_voice = v.clone();
                }
                save_settings(&s);
            }
            {
                let warm = settings_launch.lock().unwrap().clone();
                thread::spawn(move || tts_warm_up(&warm));
            }
            let _ = ui_launch.upgrade_in_event_loop(move |u| {
                u.set_tts_progress(1.0);
                u.set_tts_busy(false);
                u.set_tts_enabled(true);
                u.set_tts_source("local".into());
                u.set_tts_url_text("http://127.0.0.1:8002".into());
                u.set_tts_model_text("qwen3-tts-clone".into());
                if let Some(v) = voice {
                    u.set_tts_voice_text(v.into());
                }
                u.set_tts_status(
                    trs(
                        "Сервер запущен и подключён. Референс голоса — имя.wav + имя.txt в папке voice-references, затем снова «Запустить сервер».",
                        "Server started and connected. Voice reference: name.wav + name.txt in the voice-references folder, then press \"Start server\" again.",
                    )
                    .into(),
                );
            });
        });
    });

    let settings_def = app_settings.clone();
    ui.on_save_default_prompt(move |text, enabled| {
        let mut s = settings_def.lock().unwrap();
        s.sys_default = PromptEntry {
            enabled,
            text: text.to_string(),
        };
        save_settings(&s);
    });

    let ui_weak = ui.as_weak();
    let settings_sel = app_settings.clone();
    ui.on_select_prompt_model(move |name| {
        let ui = ui_weak.upgrade().unwrap();
        ui.set_prompt_model_name(name.clone());
        let s = settings_sel.lock().unwrap();
        match s.model_prompts.get(name.as_str()) {
            Some(p) => {
                ui.set_prompt_model_text(p.text.clone().into());
                ui.set_prompt_model_on(p.enabled);
            }
            None => {
                ui.set_prompt_model_text("".into());
                ui.set_prompt_model_on(false);
            }
        }
    });

    let models_prompt = models.clone();
    let settings_mp = app_settings.clone();
    ui.on_save_model_prompt(move |name, text, enabled| {
        let name = name.to_string();
        {
            let mut s = settings_mp.lock().unwrap();
            s.model_prompts.insert(
                name.clone(),
                PromptEntry {
                    enabled,
                    text: text.to_string(),
                },
            );
            save_settings(&s);
        }
        let model_rc = ModelRc::from(models_prompt.clone());
        if let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelInfo>>() {
            for i in 0..vec_model.row_count() {
                let mut row = vec_model.row_data(i).unwrap();
                if row.name == name {
                    row.prompt_set = enabled;
                    vec_model.set_row_data(i, row);
                    break;
                }
            }
        }
    });

    ui.run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_request_body_includes_temperature() {
        set_gen_options(0.5, false);
        let cfg = ModelCfg {
            name: "m".into(),
            id: "m-id".into(),
            url: "http://x".into(),
            key: String::new(),
            keys: Vec::new(),
            key_idx: 0,
        };
        let body = chat_request_body(&cfg, &[("user".to_string(), "hi".to_string())], false, &[]);
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["stream"], false);
        set_gen_options(0.0, false);
        let body = chat_request_body(&cfg, &[("user".to_string(), "hi".to_string())], false, &[]);
        assert!(body.get("temperature").is_none());
        set_gen_options(0.7, false);
    }

    #[test]
    fn cache_key_is_stable_and_sensitive() {
        let cfg = ModelCfg {
            name: "m".into(),
            id: "m".into(),
            url: "u".into(),
            key: String::new(),
            keys: Vec::new(),
            key_idx: 0,
        };
        let msgs = vec![("user".to_string(), "hello".to_string())];
        assert_eq!(cache_key(&cfg, &msgs, 0.7), cache_key(&cfg, &msgs, 0.7));
        assert_ne!(cache_key(&cfg, &msgs, 0.7), cache_key(&cfg, &msgs, 0.8));
        let other = ModelCfg {
            name: "m2".into(),
            id: "m2".into(),
            url: "u".into(),
            key: String::new(),
            keys: Vec::new(),
            key_idx: 0,
        };
        assert_ne!(cache_key(&cfg, &msgs, 0.7), cache_key(&other, &msgs, 0.7));
    }

    #[test]
    fn parse_markdown_keeps_text_around_code() {
        let md = "Объяснение перед кодом.\n\n```python main.py\nprint('hi')\n```\n\nТекст после кода.\n";
        let model = parse_markdown(md);
        let vm = model.as_any().downcast_ref::<VecModel<Block>>().unwrap();
        assert!(vm.row_count() >= 3);
        assert_eq!(vm.row_data(0).unwrap().kind, 0);
        assert!(vm.row_data(0).unwrap().text.contains("Объяснение перед кодом"));
        assert_eq!(vm.row_data(1).unwrap().kind, 1);
        assert_eq!(vm.row_data(vm.row_count() - 1).unwrap().kind, 0);
        assert!(vm.row_data(vm.row_count() - 1).unwrap().text.contains("Текст после кода"));
    }

    #[test]
    fn parse_markdown_default_filename_for_code() {
        let md = "```python\nprint('hi')\n```\n";
        let model = parse_markdown(md);
        let vm = model.as_any().downcast_ref::<VecModel<Block>>().unwrap();
        assert_eq!(vm.row_count(), 1);
        assert_eq!(vm.row_data(0).unwrap().filename, "code.py");
    }


    #[test]
    fn settings_models_roundtrip() {
        let mut s = AppSettings::default();
        s.models.push(StoredModel {
            name: "gpt-test".into(),
            id: "gpt-4o-mini".into(),
            url: "https://api.example.com/v1".into(),
            key: "sk-2".into(),
            keys: vec!["sk-1".into(), "sk-2".into()],
            key_index: 1,
            power: "Средняя".into(),
            manual: true,
        });
        s.models.push(StoredModel {
            name: "auto-model".into(),
            id: "auto-model".into(),
            url: "https://api.example.com/v1".into(),
            key: String::new(),
            keys: Vec::new(),
            key_index: 0,
            power: "Лёгкая".into(),
            manual: false,
        });
        let doc = serde_json::json!({
            "theme_id": s.theme_id,
            "lang_en": s.lang_en,
            "auto_scroll": s.auto_scroll,
            "open_last_chat": s.open_last_chat,
            "sys_default": { "enabled": false, "text": "" },
            "model_prompts": serde_json::Map::<String, serde_json::Value>::new(),
            "models": s
                .models
                .iter()
                .map(|m| serde_json::json!({
                    "name": m.name,
                    "id": m.id,
                    "url": m.url,
                    "key": m.key,
                    "keys": m.keys,
                    "key_index": m.key_index,
                    "power": m.power,
                    "manual": m.manual,
                }))
                .collect::<Vec<serde_json::Value>>(),
        });
        let doc: serde_json::Value = serde_json::from_str(&doc.to_string()).unwrap();
        let arr = doc.get("models").and_then(|m| m.as_array()).unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0].get("name").and_then(|v| v.as_str()), Some("gpt-test"));
        assert_eq!(arr[1].get("power").and_then(|v| v.as_str()), Some("Лёгкая"));
        assert_eq!(arr[1].get("manual").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(
            arr[0].get("keys").and_then(|v| v.as_array()).map(|a| a.len()),
            Some(2)
        );
        assert_eq!(arr[0].get("key_index").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(
            arr[0].get("id").and_then(|v| v.as_str()),
            Some("gpt-4o-mini")
        );
    }

    #[test]
    fn model_cfg_uses_active_key() {
        let keys = ModelRc::from(Rc::new(VecModel::from(vec![
            slint::SharedString::from("k1"),
            slint::SharedString::from("k2"),
        ])));
        let info = ModelInfo {
            name: "m".into(),
            id: "m-id".into(),
            power: "".into(),
            url: "u".into(),
            key: "k1".into(),
            keys,
            key_index: 1,
            manual: true,
            local: false,
            prompt_set: false,
        };
        let cfg = ModelCfg::from_info(&info);
        assert_eq!(cfg.key, "k2");
        assert_eq!(cfg.key_idx, 1);
        assert_eq!(cfg.id, "m-id");
        assert_eq!(rotate_step(2, 1), 0);
        assert_eq!(rotate_step(2, 0), 1);

        let keys = ModelRc::from(Rc::new(VecModel::from(vec![slint::SharedString::from("k1")])));
        let info = ModelInfo {
            name: "m".into(),
            id: "".into(),
            power: "".into(),
            url: "u".into(),
            key: "k1".into(),
            keys,
            key_index: 7,
            manual: true,
            local: false,
            prompt_set: false,
        };
        let cfg = ModelCfg::from_info(&info);
        assert_eq!(cfg.key, "k1");
        assert_eq!(cfg.key_idx, 0);

        let info = ModelInfo {
            name: "m".into(),
            id: "".into(),
            power: "".into(),
            url: "u".into(),
            key: "legacy".into(),
            keys: ModelRc::default(),
            key_index: 0,
            manual: true,
            local: false,
            prompt_set: false,
        };
        let cfg = ModelCfg::from_info(&info);
        assert_eq!(cfg.key, "legacy");
        assert!(cfg.keys.is_empty());
        assert_eq!(cfg.id, "m");
    }

    #[test]
    fn is_local_url_detects_local_hosts() {
        assert!(is_local_url("http://localhost:11434/v1"));
        assert!(is_local_url("http://127.0.0.1:8080"));
        assert!(is_local_url("http://192.168.1.5:1234"));
        assert!(is_local_url("http://10.0.0.2"));
        assert!(is_local_url("http://ollama"));
        assert!(!is_local_url("https://api.openai.com/v1"));
        assert!(!is_local_url("https://openrouter.ai/api/v1"));
    }

    #[test]
    fn highlight_code_kinds() {
        let lines = highlight_code("print(1)  # счётчик", "python");
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "print(1)  # счётчик");
        assert_eq!(lines[0].kind, 0);
        let lines = highlight_code("# комментарий", "python");
        assert_eq!(lines[0].text, "# комментарий");
        assert_eq!(lines[0].kind, 3);
        let lines = highlight_code("let s = \"ok\";", "rust");
        assert_eq!(lines[0].text, "let s = \"ok\";");
        assert_eq!(lines[0].kind, 0);
    }
}
