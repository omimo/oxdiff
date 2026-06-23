use anyhow::{Context, Result};
use ndarray::Array4;
use ort::ep::ExecutionProviderDispatch;
use std::path::Path;

use super::helpers::OnnxModel;

pub struct VaeDecoder {
    model: OnnxModel,
}

impl VaeDecoder {
    pub fn from_file(path: impl AsRef<Path>, eps: Option<&[ExecutionProviderDispatch]>) -> Result<Self> {
        Ok(Self { model: OnnxModel::from_file(path, eps)? })
    }

    /// `latent_sample`: \[batch, 4, h, w\] → `sample`: \[batch, 3, H, W\]
    pub fn run(&mut self, latent: Array4<f32>) -> Result<Array4<f32>> {
        let out = self.model.call(
            vec![("latent_sample", latent.into_dyn().into())],
            &["sample"],
        )?;
        out.into_iter().next().unwrap()
            .into_dimensionality()
            .context("sample shape")
    }
}

pub struct VaeEncoder {
    model: OnnxModel,
}

impl VaeEncoder {
    pub fn from_file(path: impl AsRef<Path>, eps: Option<&[ExecutionProviderDispatch]>) -> Result<Self> {
        Ok(Self { model: OnnxModel::from_file(path, eps)? })
    }

    /// `sample`: \[batch, 3, H, W\] → `latent_sample`: \[batch, 4, h, w\]
    pub fn run(&mut self, image: Array4<f32>) -> Result<Array4<f32>> {
        let out = self.model.call(
            vec![("sample", image.into_dyn().into())],
            &["latent_sample"],
        )?;
        out.into_iter().next().unwrap()
            .into_dimensionality()
            .context("latent_sample shape")
    }
}
