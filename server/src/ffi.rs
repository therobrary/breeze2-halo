use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

#[repr(C)]
pub struct HaloBreezeEngine {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct HaloBreezeMetrics {
    pub text_enc_ms: f64,
    pub prefill_ms: f64,
    pub backbone_ms: f64,
    pub depth_ms: f64,
    pub codec_ms: f64,
    pub ttfa_ms: f64,
    pub total_ms: f64,
    pub num_frames: i32,
    pub sample_rate: i32,
}

pub type HaloBreezeChunkCb = extern "C" fn(
    pcm: *const i16,
    num_samples: i32,
    is_final: i32,
    user_data: *mut c_void,
) -> c_int;

extern "C" {
    fn halo_breeze_load(model_dir: *const c_char) -> *mut HaloBreezeEngine;
    fn halo_breeze_free(engine: *mut HaloBreezeEngine);
    fn halo_breeze_profile(engine: *const HaloBreezeEngine) -> *const c_char;
    fn halo_breeze_generate(
        engine: *mut HaloBreezeEngine,
        pos_text_ids: *const i32,
        pos_text_seg_lens: *const i32,
        pos_num_text_segs: i32,
        neg_text_ids: *const i32,
        neg_text_seg_lens: *const i32,
        neg_num_text_segs: i32,
        ref_codes: *const i16,
        ref_frames: i32,
        cfg_scale: f32,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
        max_new_tokens: i32,
        chunk_frames: i32,
        chunk_cb: Option<HaloBreezeChunkCb>,
        user_data: *mut c_void,
        out_metrics: *mut HaloBreezeMetrics,
    ) -> c_int;
}

pub struct BreezeEngine {
    ptr: *mut HaloBreezeEngine,
}

unsafe impl Send for BreezeEngine {}

impl Drop for BreezeEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_breeze_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl BreezeEngine {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let cdir = CString::new(model_dir.to_string_lossy().as_bytes())
            .map_err(|_| "invalid model_dir".to_string())?;
        let ptr = unsafe { halo_breeze_load(cdir.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("halo_breeze_load failed for {}", model_dir.display()));
        }
        Ok(Self { ptr })
    }

    pub fn profile(&self) -> String {
        let p = unsafe { halo_breeze_profile(self.ptr) };
        if p.is_null() {
            "unknown".to_string()
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate<F>(
        &mut self,
        pos_text_ids: &[i32],
        pos_seg_lens: &[i32],
        neg_text_ids: Option<&[i32]>,
        neg_seg_lens: Option<&[i32]>,
        ref_codes: Option<&[i16]>,
        ref_frames: i32,
        cfg_scale: f32,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
        max_new_tokens: i32,
        chunk_frames: i32,
        mut on_chunk: F,
    ) -> Result<HaloBreezeMetrics, String>
    where
        F: FnMut(&[i16], bool) -> bool,
    {
        struct CbCtx<'a, F: FnMut(&[i16], bool) -> bool> {
            f: &'a mut F,
        }
        extern "C" fn trampoline<F: FnMut(&[i16], bool) -> bool>(
            pcm: *const i16,
            num_samples: i32,
            is_final: i32,
            user_data: *mut c_void,
        ) -> c_int {
            let ctx = unsafe { &mut *(user_data as *mut CbCtx<'_, F>) };
            let slice = if pcm.is_null() || num_samples <= 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(pcm, num_samples as usize) }
            };
            if (ctx.f)(slice, is_final != 0) { 0 } else { 1 }
        }

        let mut ctx = CbCtx { f: &mut on_chunk };
        let mut metrics = HaloBreezeMetrics::default();
        let (neg_ids_ptr, neg_lens_ptr, neg_num_segs) = match (neg_text_ids, neg_seg_lens) {
            (Some(ids), Some(lens)) if !ids.is_empty() && !lens.is_empty() => {
                (ids.as_ptr(), lens.as_ptr(), lens.len() as i32)
            }
            _ => (std::ptr::null(), std::ptr::null(), 0),
        };
        let (ref_ptr, ref_f) = match ref_codes {
            Some(c) if ref_frames > 0 && c.len() >= (ref_frames as usize) * 16 => (c.as_ptr(), ref_frames),
            _ => (std::ptr::null(), 0),
        };

        let rc = unsafe {
            halo_breeze_generate(
                self.ptr,
                pos_text_ids.as_ptr(),
                pos_seg_lens.as_ptr(),
                pos_seg_lens.len() as i32,
                neg_ids_ptr,
                neg_lens_ptr,
                neg_num_segs,
                ref_ptr,
                ref_f,
                cfg_scale,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                seed,
                max_new_tokens,
                chunk_frames,
                Some(trampoline::<F>),
                (&mut ctx as *mut CbCtx<'_, F>) as *mut c_void,
                &mut metrics,
            )
        };
        if rc != 0 {
            return Err(format!("halo_breeze_generate failed with code {rc}"));
        }
        Ok(metrics)
    }
}
