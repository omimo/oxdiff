use anyhow::{Context, Result};
use ndarray::{s, Array2, Array3, Array4, ArrayD, Axis};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use std::path::Path;

use ort::ep::ExecutionProviderDispatch;

use crate::models::{TextEncoder, UNet, VaeDecoder};
use crate::schedulers::unipc::{
    PredictionType, SchedulerConfig, SolverType, TimestepSpacing, UniPCScheduler,
};
use crate::tokenizer::BpeTokenizer;

// tokenize() is called with CLIP_SEQ_LEN-1 so it produces exactly CLIP_SEQ_LEN tokens
// after padding: 1 SOT + 75 content + 1 EOT = 77.
const CLIP_SEQ_LEN: usize = 77;

// Matches sdpipe.py's hardcoded UniPC config.
fn default_scheduler() -> UniPCScheduler {
    UniPCScheduler::new(SchedulerConfig {
        beta_start: 0.0001,
        beta_end: 0.02,
        num_train_timesteps: 1000,
        prediction_type: PredictionType::Epsilon,
        timestep_spacing: TimestepSpacing::Linspace,
        steps_offset: 0,
        solver_order: 2,
        lower_order_final: true,
        predict_x0: true,
        solver_type: SolverType::Bh2,
        ..SchedulerConfig::default()
    })
}

/// Parameters for a single inference call.
pub struct RunConfig {
    /// Number of denoising steps.
    pub num_steps: usize,
    /// Classifier-free guidance scale.
    pub guidance_scale: f32,
    /// Output image height (must be divisible by 8).
    pub height: usize,
    /// Output image width (must be divisible by 8).
    pub width: usize,
    /// Optional RNG seed for reproducible outputs.
    pub seed: Option<u64>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            num_steps: 20,
            guidance_scale: 7.5,
            height: 512,
            width: 512,
            seed: None,
        }
    }
}

pub struct SD15Pipeline {
    tokenizer: BpeTokenizer,
    text_encoder: TextEncoder,
    unet: UNet,
    vae_decoder: VaeDecoder,
    scheduler: UniPCScheduler,
}

impl SD15Pipeline {
    /// Load from a diffusers-style checkpoint directory, with execution providers (tried in order, CPU fallback).
    pub fn from_checkpoint_with_eps(checkpoint: impl AsRef<Path>, eps: &[ExecutionProviderDispatch]) -> Result<Self> {
        let ck = checkpoint.as_ref();
        let tokenizer =
            BpeTokenizer::from_file(ck.join("tokenizer/merges.txt")).context("tokenizer")?;
        let text_encoder =
            TextEncoder::from_file(ck.join("text_encoder/model.onnx"), Some(eps))
                .context("text_encoder")?;
        let unet =
            UNet::from_file(ck.join("unet/model.onnx"), Some(eps)).context("unet")?;
        let vae_decoder =
            VaeDecoder::from_file(ck.join("vae_decoder/model.onnx"), Some(eps))
                .context("vae_decoder")?;
        Ok(Self {
            tokenizer,
            text_encoder,
            unet,
            vae_decoder,
            scheduler: default_scheduler(),
        })
    }

    fn encode_text(&mut self, text: &str) -> Result<Array3<f32>> {
        let tokens: Vec<i32> = self
            .tokenizer
            .tokenize(text, CLIP_SEQ_LEN - 1, true)
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let n = tokens.len();
        let input_ids = Array2::from_shape_vec((1, n), tokens).context("token shape")?;
        self.text_encoder.run(&input_ids)
    }

    /// Run the full text-to-image pipeline.
    ///
    /// Returns `Array4<u8>` with shape `[1, H, W, 3]` (NHWC, RGB).
    pub fn run(&mut self, prompt: &str, cfg: &RunConfig) -> Result<Array4<u8>> {
        anyhow::ensure!(
            cfg.height % 8 == 0 && cfg.width % 8 == 0,
            "height and width must be divisible by 8"
        );

        // 1. Encode text prompt + unconditional empty string
        let text_emb = self.encode_text(prompt)?;
        let uncond_emb = self.encode_text("")?;
        // [2, 77, 768] — uncond first, matches Python convention
        let embeddings: ArrayD<f32> =
            ndarray::concatenate(Axis(0), &[uncond_emb.view(), text_emb.view()])?.into_dyn();

        // 2. Initialise scheduler and sample noise
        self.scheduler.set_timesteps(cfg.num_steps);
        let timesteps: Vec<i64> = self.scheduler.timesteps.to_vec();
        let h = cfg.height / 8;
        let w = cfg.width / 8;

        let mut rng: StdRng = match cfg.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_entropy(),
        };
        let noise: Vec<f32> = (0..4 * h * w).map(|_| rng.sample(StandardNormal)).collect();
        let mut latents: ArrayD<f32> = Array4::from_shape_vec((1, 4, h, w), noise)
            .context("latents shape")?
            .into_dyn();
        latents *= self.scheduler.init_noise_sigma();

        // 3. Denoising loop
        for &t in &timesteps {
            // Classifier-free guidance requires batching the same latent twice
            let latent_in = ndarray::concatenate(Axis(0), &[latents.view(), latents.view()])?;

            let pred = self.unet.call(latent_in, t, embeddings.clone())?;

            // CFG: blend uncond and text predictions
            let noise_pred = {
                let uncond = pred.slice(s![0..1, .., .., ..]).to_owned();
                let text = pred.slice(s![1..2, .., .., ..]).to_owned();
                &uncond + cfg.guidance_scale * (&text - &uncond)
            };

            latents = self.scheduler.step(&noise_pred.into_dyn(), t, &latents);
        }

        // 4. Decode latents with VAE
        let latents_4d = latents
            .into_dimensionality::<ndarray::Ix4>()
            .context("latents 4d")?;
        let decoded = self.vae_decoder.run(latents_4d * (1.0 / 0.18215_f32))?;

        // Rescale from [-1,1] to [0,1], convert NCHW → NHWC u8.
        // permuted_axes produces a non-C-contiguous view; as_standard_layout
        // forces a contiguous copy so the pixel bytes are in the correct order.
        let pixels = decoded.mapv(|x| x.mul_add(0.5, 0.5).clamp(0.0, 1.0));
        let nhwc = pixels.permuted_axes([0, 2, 3, 1]);
        let nhwc = nhwc.as_standard_layout();
        Ok(nhwc.mapv(|x| (x * 255.0).round() as u8))
    }
}
