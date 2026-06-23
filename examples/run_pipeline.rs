use anyhow::{bail, Result};
use image::{ImageBuffer, Rgb};
use ort::ep::{CoreML, CUDA, DirectML, CPU};
use ort::ep::ExecutionProviderDispatch;
use oxdiff::pipelines::{RunConfig, SD15Pipeline};
use std::{env, path::PathBuf};

const DEFAULT_CHECKPOINT: &str = concat!(
    "Olive/examples/",
    "stable_diffusion/models/unoptimized/sd-legacy/stable-diffusion-v1-5"
);

fn main() -> Result<()> {
    let mut checkpoint = PathBuf::from(DEFAULT_CHECKPOINT);
    let mut prompt = "a red apple on a wooden table".to_string();
    let mut seed   = Some(43u64);
    let mut steps  = 10usize;
    let mut width  = 512usize;
    let mut height = 512usize;
    let mut out    = "output_rust.png".to_string();
    let mut ep     = "cpu".to_string();

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint" => { checkpoint = PathBuf::from(&args[i + 1]); i += 2; }
            "--prompt"     => { prompt = args[i + 1].clone(); i += 2; }
            "--seed"       => { seed = Some(args[i + 1].parse()?); i += 2; }
            "--steps"      => { steps = args[i + 1].parse()?; i += 2; }
            "--width"      => { width = args[i + 1].parse()?; i += 2; }
            "--height"     => { height = args[i + 1].parse()?; i += 2; }
            "--out"        => { out = args[i + 1].clone(); i += 2; }
            "--ep"         => { ep = args[i + 1].to_lowercase(); i += 2; }
            flag           => bail!("unknown flag: {flag}"),
        }
    }

    let eps: Vec<ExecutionProviderDispatch> = match ep.as_str() {
        "cpu"      => vec![CPU::default().build()],
        "cuda"     => vec![CUDA::default().build()],
        "coreml"   => vec![CoreML::default().build()],
        "directml" => vec![DirectML::default().build()],
        other      => bail!("unknown --ep '{other}'; choose: cpu, cuda, coreml, directml"),
    };

    println!("Checkpoint : {}", checkpoint.display());
    println!("Prompt     : {prompt:?}");
    println!("Seed       : {seed:?}");
    println!("Steps      : {steps}  size={width}x{height}");
    println!("EP         : {ep}");

    println!("Loading the pipeline...");
    let mut pipe = SD15Pipeline::from_checkpoint_with_eps(&checkpoint, &eps)?;
    println!("Pipeline loaded!");

    let cfg = RunConfig { num_steps: steps, height, width, seed, ..RunConfig::default() };
    let image = pipe.run(&prompt, &cfg)?;

    // image shape: [1, H, W, 3]  NHWC u8
    let (h, w) = (image.shape()[1], image.shape()[2]);
    let (flat, _offset) = image.into_raw_vec_and_offset();
    let img: ImageBuffer<Rgb<u8>, _> = ImageBuffer::from_raw(w as u32, h as u32, flat)
        .expect("image buffer size mismatch");
    img.save(&out)?;
    println!("Saved → {out}");

    Ok(())
}
