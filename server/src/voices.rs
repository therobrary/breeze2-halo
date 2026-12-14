use base64::Engine as _;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct SavedVoice {
    pub id: String,
    pub ref_text: String,
    pub frames: i32,
    pub codes: Vec<i16>,  // [frames * 16] row-major (frame-major)
}

#[derive(Deserialize)]
struct ManifestFile {
    #[serde(default)]
    profiles: Vec<ManifestEntry>,
}

#[derive(Deserialize)]
struct ManifestEntry {
    id: String,
    #[serde(default)]
    original_filename: Option<String>,
}

#[derive(Deserialize)]
struct VoiceJson {
    id: String,
    ref_text: String,
    frames: usize,
    codebooks: usize,
    codes: String,
}

fn decode_voice_codes(b64: &str, frames: usize, codebooks: usize) -> Result<Vec<i16>, String> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| format!("invalid base64 codes: {e}"))?;
    let expected_i16 = frames * codebooks * 2;
    let expected_i32 = frames * codebooks * 4;
    if raw.len() == expected_i16 {
        let mut out = Vec::with_capacity(frames * codebooks);
        for chunk in raw.chunks_exact(2) {
            out.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(out)
    } else if raw.len() == expected_i32 {
        let mut out = Vec::with_capacity(frames * codebooks);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i16);
        }
        Ok(out)
    } else {
        Err(format!(
            "unexpected codes byte len={} (expected {} for i16 or {} for i32)",
            raw.len(),
            expected_i16,
            expected_i32
        ))
    }
}

pub fn load_voices(voice_dir: &Path) -> HashMap<String, SavedVoice> {
    let mut map = HashMap::new();
    if !voice_dir.is_dir() {
        return map;
    }

    let manifest_path = voice_dir.join("migration-manifest.json");
    let mut filenames: Vec<String> = Vec::new();
    if manifest_path.is_file() {
        if let Ok(txt) = std::fs::read_to_string(&manifest_path) {
            if let Ok(m) = serde_json::from_str::<ManifestFile>(&txt) {
                for p in m.profiles {
                    let fname = p.original_filename.unwrap_or_else(|| format!("{}.voice.json", p.id));
                    filenames.push(fname);
                }
            }
        }
    }
    if filenames.is_empty() {
        if let Ok(rd) = std::fs::read_dir(voice_dir) {
            for entry in rd.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if name.ends_with(".voice.json") {
                        filenames.push(name.to_string());
                    }
                }
            }
        }
    }

    for fname in filenames {
        let path = voice_dir.join(&fname);
        let Ok(txt) = std::fs::read_to_string(&path) else { continue };
        let Ok(vj) = serde_json::from_str::<VoiceJson>(&txt) else { continue };
        if vj.codebooks != 16 || vj.frames == 0 {
            continue;
        }
        match decode_voice_codes(&vj.codes, vj.frames, vj.codebooks) {
            Ok(codes) => {
                tracing::info!("loaded saved voice '{}' ({} frames)", vj.id, vj.frames);
                map.insert(
                    vj.id.clone(),
                    SavedVoice {
                        id: vj.id,
                        ref_text: vj.ref_text,
                        frames: vj.frames as i32,
                        codes,
                    },
                );
            }
            Err(e) => tracing::warn!("skipping voice {}: {}", fname, e),
        }
    }
    map
}
