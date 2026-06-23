use anyhow::{bail, Result};
use ort::value::TensorElementType;
use oxdiff::models::OnnxModel;
use std::{collections::HashMap, env, path::PathBuf};

const DEFAULT_CHECKPOINT: &str = concat!(
    "Olive/examples/",
    "stable_diffusion/models/unoptimized/sd-legacy/stable-diffusion-v1-5"
);

const SUB_MODELS: &[(&str, &str)] = &[
    ("text_encoder", "text_encoder/model.onnx"),
    ("unet",         "unet/model.onnx"),
    ("vae_decoder",  "vae_decoder/model.onnx"),
    ("vae_encoder",  "vae_encoder/model.onnx"),
];

fn shape_str(dims: &[i64]) -> String {
    let parts: Vec<String> = dims
        .iter()
        .map(|&d| if d < 0 { "?".to_string() } else { d.to_string() })
        .collect();
    format!("[{}]", parts.join(", "))
}

fn print_tensors(
    names: &[String],
    dtypes: &HashMap<String, TensorElementType>,
    shapes: &HashMap<&str, Vec<i64>>,
) {
    let name_w = names.iter().map(|n| n.len()).max().unwrap_or(0).max(4);
    println!("    {:<name_w$}  dtype   shape", "name", name_w = name_w);
    println!("    {:-<name_w$}  ------  -----", "", name_w = name_w);
    for name in names {
        let dtype = dtypes
            .get(name.as_str())
            .map(|t| format!("{t:?}"))
            .unwrap_or_else(|| "?".to_string());
        let shape = shapes
            .get(name.as_str())
            .map(|s| shape_str(s))
            .unwrap_or_else(|| "?".to_string());
        println!("    {:<name_w$}  {:<6}  {}", name, dtype, shape, name_w = name_w);
    }
}

fn inspect(label: &str, path: &PathBuf) -> Result<()> {
    print!("{label}  ({}) ... ", path.display());
    if !path.exists() {
        println!("NOT FOUND");
        return Ok(());
    }

    let model = OnnxModel::from_file(path, None)?;
    println!("ok");

    println!("  inputs:");
    print_tensors(&model.input_names(), &model.input_dtypes(), &model.input_shapes());

    println!("  outputs:");
    print_tensors(&model.output_names(), &model.output_dtypes(), &model.output_shapes());

    println!();
    Ok(())
}

fn main() -> Result<()> {
    let mut checkpoint = PathBuf::from(DEFAULT_CHECKPOINT);

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint" => { checkpoint = PathBuf::from(&args[i + 1]); i += 2; }
            flag           => bail!("unknown flag: {flag}"),
        }
    }

    println!("Checkpoint: {}\n", checkpoint.display());

    for (label, rel) in SUB_MODELS {
        inspect(label, &checkpoint.join(rel))?;
    }

    Ok(())
}
