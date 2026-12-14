mod ffi;
mod voices;

use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use bytes::Bytes;
use ffi::{BreezeEngine, HaloBreezeMetrics};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    env,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
use tokenizers::Tokenizer;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::CorsLayer;
use voices::{load_voices, SavedVoice};

const MODEL_ID: &str = "breeze-tts-2";
const DEFAULT_INSTRUCT: &str = "Speak clearly and naturally.";

fn encode_wav_s16le(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

struct BreezePipeline {
    engine: BreezeEngine,
    tokenizer: Tokenizer,
    profile: String,
}

#[derive(Clone, Debug)]
struct SynthParams {
    text: String,
    instruction: Option<String>,
    saved_voice: Option<SavedVoice>,
    cfg_scale: f32,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    repetition_penalty: f32,
    seed: u64,
    max_new_tokens: i32,
    chunk_frames: i32,
}

impl BreezePipeline {
    fn load(model_dir: &Path) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load {}: {e}", tok_path.display()))?;
        let engine = BreezeEngine::load(model_dir)?;
        let profile = engine.profile();
        Ok(Self {
            engine,
            tokenizer,
            profile,
        })
    }

    fn tokenize_seg(&self, text: &str) -> Result<Vec<i32>, String> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| format!("tokenizer error: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    fn build_segments(
        &self,
        params: &SynthParams,
    ) -> Result<(Vec<i32>, Vec<i32>, Option<Vec<i32>>, Option<Vec<i32>>), String> {
        let ins = params
            .instruction
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let pos_main = match ins {
            Some(i) => format!("[S0]<ins_bos>{i}<ins_eos>{}", params.text),
            None => format!("[S0]{}", params.text),
        };
        let neg_main = format!("[S0]{}", params.text);

        if let Some(sv) = &params.saved_voice {
            let ref_seg = self.tokenize_seg(&format!("[S0]{}", sv.ref_text))?;
            let main_seg = self.tokenize_seg(&pos_main)?;
            let mut pos_ids = Vec::with_capacity(ref_seg.len() + main_seg.len());
            pos_ids.extend_from_slice(&ref_seg);
            pos_ids.extend_from_slice(&main_seg);
            let pos_lens = vec![ref_seg.len() as i32, main_seg.len() as i32];

            if (params.cfg_scale - 1.0).abs() > 1e-4 && ins.is_some() {
                let neg_seg = self.tokenize_seg(&neg_main)?;
                let mut neg_ids = Vec::with_capacity(ref_seg.len() + neg_seg.len());
                neg_ids.extend_from_slice(&ref_seg);
                neg_ids.extend_from_slice(&neg_seg);
                let neg_lens = vec![ref_seg.len() as i32, neg_seg.len() as i32];
                Ok((pos_ids, pos_lens, Some(neg_ids), Some(neg_lens)))
            } else {
                Ok((pos_ids, pos_lens, None, None))
            }
        } else {
            let main_seg = self.tokenize_seg(&pos_main)?;
            let pos_lens = vec![main_seg.len() as i32];
            if (params.cfg_scale - 1.0).abs() > 1e-4 && ins.is_some() {
                let neg_seg = self.tokenize_seg(&neg_main)?;
                let neg_lens = vec![neg_seg.len() as i32];
                Ok((main_seg, pos_lens, Some(neg_seg), Some(neg_lens)))
            } else {
                Ok((main_seg, pos_lens, None, None))
            }
        }
    }

    fn synthesize_wav(&mut self, params: &SynthParams) -> Result<(Vec<u8>, HaloBreezeMetrics), String> {
        let (pos_ids, pos_lens, neg_ids, neg_lens) = self.build_segments(params)?;
        let (ref_codes, ref_frames) = match &params.saved_voice {
            Some(sv) => (Some(sv.codes.as_slice()), sv.frames),
            None => (None, 0),
        };
        let mut all_pcm: Vec<i16> = Vec::new();
        let metrics = self.engine.generate(
            &pos_ids,
            &pos_lens,
            neg_ids.as_deref(),
            neg_lens.as_deref(),
            ref_codes,
            ref_frames,
            params.cfg_scale,
            params.temperature,
            params.top_k,
            params.top_p,
            params.repetition_penalty,
            params.seed,
            params.max_new_tokens,
            params.chunk_frames,
            |chunk, _is_final| {
                all_pcm.extend_from_slice(chunk);
                true
            },
        )?;
        Ok((encode_wav_s16le(&all_pcm, 24000), metrics))
    }

    fn synthesize_stream(
        &mut self,
        params: &SynthParams,
        tx: mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Result<HaloBreezeMetrics, String> {
        let (pos_ids, pos_lens, neg_ids, neg_lens) = self.build_segments(params)?;
        let (ref_codes, ref_frames) = match &params.saved_voice {
            Some(sv) => (Some(sv.codes.as_slice()), sv.frames),
            None => (None, 0),
        };
        self.engine.generate(
            &pos_ids,
            &pos_lens,
            neg_ids.as_deref(),
            neg_lens.as_deref(),
            ref_codes,
            ref_frames,
            params.cfg_scale,
            params.temperature,
            params.top_k,
            params.top_p,
            params.repetition_penalty,
            params.seed,
            params.max_new_tokens,
            params.chunk_frames,
            |chunk, _is_final| {
                if chunk.is_empty() {
                    return true;
                }
                let mut raw = Vec::with_capacity(chunk.len() * 2);
                for &s in chunk {
                    raw.extend_from_slice(&s.to_le_bytes());
                }
                tx.blocking_send(Ok(Bytes::from(raw))).is_ok()
            },
        )
    }
}

// ── HTTP Server (audio-breeze-tts compatibility + streaming) ──────────────

enum WorkerJob {
    Wav {
        params: SynthParams,
        reply: oneshot::Sender<Result<(Vec<u8>, HaloBreezeMetrics), String>>,
    },
    Stream {
        params: SynthParams,
        tx: mpsc::Sender<Result<Bytes, std::io::Error>>,
    },
}

struct AppState {
    tx: mpsc::Sender<WorkerJob>,
    voices: HashMap<String, SavedVoice>,
    bearer_token: Option<String>,
    profile: String,
    inflight: Mutex<usize>,
    max_inflight: usize,
}

fn check_auth(headers: &HeaderMap, expected: &Option<String>) -> bool {
    let Some(token) = expected else { return true };
    let Some(val) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let Some(provided) = val.strip_prefix("Bearer ").or_else(|| val.strip_prefix("bearer ")) else {
        return false;
    };
    // Constant-time compare
    let a = provided.trim().as_bytes();
    let b = token.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[derive(Deserialize)]
struct SpeechBody {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    saved_voice: Option<String>,
    #[serde(default)]
    voice_id: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    voice_design: Option<String>,
    #[serde(default)]
    voice_description: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    cfg_scale: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
}

fn parse_speech_request(
    body: SpeechBody,
    voices: &HashMap<String, SavedVoice>,
    force_stream: bool,
) -> Result<(SynthParams, bool), (StatusCode, serde_json::Value)> {
    let err = |st: StatusCode, msg: &str| (st, serde_json::json!({ "detail": msg }));
    let model = body.model.as_deref().unwrap_or(MODEL_ID);
    if !matches!(model, "breeze-tts-2" | "refm4-breeze-mixed" | "breeze-design") {
        return Err(err(StatusCode::UNPROCESSABLE_ENTITY, "unsupported speech model"));
    }
    let text = body.input.or(body.text).unwrap_or_default();
    if text.trim().is_empty() {
        let st = if model == MODEL_ID { StatusCode::UNPROCESSABLE_ENTITY } else { StatusCode::BAD_REQUEST };
        return Err(err(st, "input text is required"));
    }
    let fmt = body.response_format.as_deref().unwrap_or(if force_stream { "pcm" } else { "wav" });
    let is_stream = force_stream || body.stream.unwrap_or(false) || fmt == "pcm";
    if !is_stream && fmt != "wav" {
        return Err(err(StatusCode::UNPROCESSABLE_ENTITY, "only wav or pcm response_format is supported"));
    }

    let mut saved_voice: Option<SavedVoice> = None;
    let mut instruction: Option<String> = None;
    let mut default_cfg = 1.0f32;

    if model == "breeze-design" {
        let ins = body.instructions.as_deref().unwrap_or("").trim();
        if ins.is_empty() {
            return Err(err(StatusCode::BAD_REQUEST, "instructions (voice description) are required"));
        }
        instruction = Some(ins.to_string());
        default_cfg = 3.0;
    } else if model == "refm4-breeze-mixed" {
        let vname = body.voice.as_deref().unwrap_or("Robert");
        let Some(sv) = voices.get(vname) else {
            return Err(err(StatusCode::NOT_FOUND, "unknown voice ID"));
        };
        saved_voice = Some(sv.clone());
        instruction = Some(
            body.instructions
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_INSTRUCT)
                .to_string(),
        );
    } else {
        // breeze-tts-2
        let mode = body.mode.as_deref();
        if mode == Some("design") || body.voice_design.is_some() || body.voice_description.is_some() {
            let desc = body.voice_description.or(body.voice_design).unwrap_or_default();
            if desc.trim().is_empty() {
                return Err(err(StatusCode::UNPROCESSABLE_ENTITY, "voice_design is required"));
            }
            instruction = Some(desc.trim().to_string());
            default_cfg = 3.0;
        } else {
            let vname = body.voice_id.or(body.saved_voice).or(body.voice);
            if let Some(vn) = vname {
                let Some(sv) = voices.get(&vn) else {
                    return Err(err(StatusCode::UNPROCESSABLE_ENTITY, "unknown saved Breeze voice"));
                };
                saved_voice = Some(sv.clone());
                instruction = Some(DEFAULT_INSTRUCT.to_string());
            } else {
                instruction = Some(DEFAULT_INSTRUCT.to_string());
            }
        }
    }

    Ok((
        SynthParams {
            text,
            instruction,
            saved_voice,
            cfg_scale: body.cfg_scale.unwrap_or(default_cfg),
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.1,
            seed: body.seed.unwrap_or(123),
            max_new_tokens: 750,
            chunk_frames: if is_stream { 4 } else { 25 },
        },
        is_stream,
    ))
}

async fn health_live() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "live" }))
}

async fn health_ready(State(st): State<Arc<AppState>>, headers: HeaderMap) -> impl IntoResponse {
    if !check_auth(&headers, &st.bearer_token) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({ "detail": "bearer authentication required" }))).into_response();
    }
    Json(serde_json::json!({
        "status": "ready",
        "engine": "breeze2-halo",
        "profile": st.profile,
        "generation": { MODEL_ID: "resident" }
    }))
    .into_response()
}

async fn list_models(State(st): State<Arc<AppState>>, headers: HeaderMap) -> impl IntoResponse {
    if !check_auth(&headers, &st.bearer_token) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({ "detail": "bearer authentication required" }))).into_response();
    }
    Json(serde_json::json!({
        "data": [{ "id": MODEL_ID, "kind": "generation", "state": "resident" }]
    }))
    .into_response()
}

async fn list_voices(State(st): State<Arc<AppState>>, headers: HeaderMap) -> impl IntoResponse {
    if !check_auth(&headers, &st.bearer_token) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({ "detail": "bearer authentication required" }))).into_response();
    }
    let mut names: Vec<&String> = st.voices.keys().collect();
    names.sort();
    let data: Vec<_> = names.into_iter().map(|n| serde_json::json!({ "name": n })).collect();
    Json(serde_json::json!({ "data": data })).into_response()
}

async fn handle_speech(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<SpeechBody>,
) -> impl IntoResponse {
    speech_common(st, headers, body, false).await
}

async fn handle_speech_stream(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<SpeechBody>,
) -> impl IntoResponse {
    speech_common(st, headers, body, true).await
}

async fn speech_common(
    st: Arc<AppState>,
    headers: HeaderMap,
    body: SpeechBody,
    force_stream: bool,
) -> axum::response::Response {
    if !check_auth(&headers, &st.bearer_token) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({ "detail": "bearer authentication required" }))).into_response();
    }
    let (params, is_stream) = match parse_speech_request(body, &st.voices, force_stream) {
        Ok(v) => v,
        Err((code, j)) => return (code, Json(j)).into_response(),
    };
    {
        let mut inf = st.inflight.lock().unwrap();
        if *inf >= st.max_inflight {
            return (StatusCode::TOO_MANY_REQUESTS, Json(serde_json::json!({ "detail": "queue is full" }))).into_response();
        }
        *inf += 1;
    }

    if is_stream {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
        if st.tx.send(WorkerJob::Stream { params, tx }).await.is_err() {
            *st.inflight.lock().unwrap() -= 1;
            return (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({ "detail": "worker unavailable" }))).into_response();
        }
        let body_stream = Body::from_stream(ReceiverStream::new(rx));
        return (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "audio/pcm"),
                (header::CACHE_CONTROL, "no-store"),
                (header::HeaderName::from_static("x-sample-rate"), "24000"),
                (header::HeaderName::from_static("x-sample-format"), "s16le"),
            ],
            body_stream,
        )
            .into_response();
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if st.tx.send(WorkerJob::Wav { params, reply: reply_tx }).await.is_err() {
        *st.inflight.lock().unwrap() -= 1;
        return (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({ "detail": "worker unavailable" }))).into_response();
    }
    match reply_rx.await {
        Ok(Ok((wav, _metrics))) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "audio/wav"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            wav,
        )
            .into_response(),
        Ok(Err(e)) => (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({ "detail": e }))).into_response(),
        Err(_) => (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({ "detail": "worker dropped" }))).into_response(),
    }
}

#[derive(Serialize)]
struct CliOut {
    profile: String,
    audio_s: f64,
    speed_x: f64,
    rtf: f64,
    metrics: HaloBreezeMetrics,
}

fn run_cli(args: &[String], model_dir: PathBuf, voice_dir: PathBuf) -> Result<(), String> {
    let mut text = "Good evening. All systems on the library host are nominal.".to_string();
    let mut instruction = Some(DEFAULT_INSTRUCT.to_string());
    let mut voice_name: Option<String> = None;
    let mut cfg_scale = 1.0f32;
    let mut seed = 123u64;
    let mut out_path = PathBuf::from("/tmp/breeze_out.wav");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--text" if i + 1 < args.len() => { text = args[i + 1].clone(); i += 2; }
            "--instruction" if i + 1 < args.len() => { instruction = Some(args[i + 1].clone()); i += 2; }
            "--voice" if i + 1 < args.len() => { voice_name = Some(args[i + 1].clone()); i += 2; }
            "--cfg-scale" if i + 1 < args.len() => { cfg_scale = args[i + 1].parse().unwrap_or(1.0); i += 2; }
            "--seed" if i + 1 < args.len() => { seed = args[i + 1].parse().unwrap_or(123); i += 2; }
            "--out" if i + 1 < args.len() => { out_path = PathBuf::from(&args[i + 1]); i += 2; }
            _ => { i += 1; }
        }
    }

    let voices = load_voices(&voice_dir);
    let saved_voice = match voice_name {
        Some(vn) => Some(voices.get(&vn).cloned().ok_or_else(|| format!("unknown voice: {vn}"))?),
        None => None,
    };

    let mut pipe = BreezePipeline::load(&model_dir)?;
    let params = SynthParams {
        text,
        instruction,
        saved_voice,
        cfg_scale,
        temperature: 0.9,
        top_k: 50,
        top_p: 1.0,
        repetition_penalty: 1.1,
        seed,
        max_new_tokens: 750,
        chunk_frames: 25,
    };
    let (wav, metrics) = pipe.synthesize_wav(&params)?;
    std::fs::write(&out_path, &wav).map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
    let audio_s = (metrics.num_frames as f64) * 0.08;
    let wall_s = metrics.total_ms / 1000.0;
    let out = CliOut {
        profile: pipe.profile.clone(),
        audio_s,
        speed_x: if wall_s > 0.0 { audio_s / wall_s } else { 0.0 },
        rtf: if audio_s > 0.0 { wall_s / audio_s } else { 0.0 },
        metrics,
    };
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string()))
        .init();

    let model_dir = PathBuf::from(env::var("HALO_MODEL_DIR").unwrap_or_else(|_| "/models".to_string()));
    let voice_dir = PathBuf::from(env::var("HALO_VOICE_DIR").unwrap_or_else(|_| "/voices".to_string()));
    let args: Vec<String> = env::args().skip(1).collect();

    if args.iter().any(|a| a == "--cli") {
        if let Err(e) = run_cli(&args, model_dir, voice_dir) {
            eprintln!("CLI error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let bearer_token = env::var("AUDIO_API_BEARER_TOKEN_FILE")
        .ok()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let voices = load_voices(&voice_dir);
    let mut pipeline = BreezePipeline::load(&model_dir).expect("failed to load breeze2-halo pipeline");
    let profile = pipeline.profile.clone();

    let (tx, mut rx) = mpsc::channel::<WorkerJob>(16);
    let state = Arc::new(AppState {
        tx,
        voices,
        bearer_token,
        profile,
        inflight: Mutex::new(0),
        max_inflight: 8,
    });

    // Dedicated GPU worker thread (strictly serialized GPU execution)
    let ws = state.clone();
    std::thread::spawn(move || {
        while let Some(job) = rx.blocking_recv() {
            match job {
                WorkerJob::Wav { params, reply } => {
                    let res = pipeline.synthesize_wav(&params);
                    if let Ok((_, ref m)) = res {
                        let dur = (m.num_frames as f64) * 0.08;
                        tracing::info!(
                            "wav done: audio={:.2}s wall={:.2}s speed={:.2}x ttfa={:.0}ms (te={:.0} pf={:.0} bb={:.0} dd={:.0} cod={:.0})",
                            dur, m.total_ms / 1000.0, dur / (m.total_ms / 1000.0).max(1e-6),
                            m.ttfa_ms, m.text_enc_ms, m.prefill_ms, m.backbone_ms, m.depth_ms, m.codec_ms
                        );
                    }
                    let _ = reply.send(res);
                }
                WorkerJob::Stream { params, tx } => {
                    if let Ok(m) = pipeline.synthesize_stream(&params, tx) {
                        let dur = (m.num_frames as f64) * 0.08;
                        tracing::info!(
                            "stream done: audio={:.2}s wall={:.2}s speed={:.2}x ttfa={:.0}ms",
                            dur, m.total_ms / 1000.0, dur / (m.total_ms / 1000.0).max(1e-6), m.ttfa_ms
                        );
                    }
                }
            }
            *ws.inflight.lock().unwrap() -= 1;
        }
    });

    let port: u16 = env::var("HALO_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(8000);
    let app = Router::new()
        .route("/health", get(health_live))
        .route("/health/live", get(health_live))
        .route("/health/ready", get(health_ready))
        .route("/v1/models", get(list_models))
        .route("/v1/audio/voices", get(list_voices))
        .route("/v1/audio/speech", post(handle_speech))
        .route("/v1/audio/speech/stream", post(handle_speech_stream))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await.expect("bind failed");
    tracing::info!("breeze2-halo listening on 0.0.0.0:{port}");
    axum::serve(listener, app).await.expect("server error");
}
