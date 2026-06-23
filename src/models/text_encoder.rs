use anyhow::{Context, Result};
use ndarray::{Array2, Array3};
use ort::ep::ExecutionProviderDispatch;
use std::path::Path;

use super::helpers::OnnxModel;

pub struct TextEncoder {
    model: OnnxModel,
}

impl TextEncoder {
    pub fn from_file(path: impl AsRef<Path>, eps: Option<&[ExecutionProviderDispatch]>) -> Result<Self> {
        Ok(Self { model: OnnxModel::from_file(path, eps)? })
    }

    pub fn run(&mut self, input_ids: &Array2<i32>) -> Result<Array3<f32>> {
        let ids = input_ids.mapv(|x| x as i64).into_dyn();
        let out = self.model.call(
            vec![("input_ids", ids.into())],
            &["last_hidden_state"],
        )?;
        out.into_iter().next().unwrap()
            .into_dimensionality()
            .context("last_hidden_state shape")
    }
}
