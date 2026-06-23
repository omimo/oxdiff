use anyhow::Result;
use ndarray::{ArrayD, IxDyn};
use ort::ep::ExecutionProviderDispatch;
use std::path::Path;

use super::helpers::OnnxModel;

pub struct UNet {
    model: OnnxModel,
    // Optimum exports take a scalar timestep; Olive exports take shape [1].
    // Detected once at load time to avoid rebuilding input_shapes() every step.
    rank0_timestep: bool,
}

impl UNet {
    pub fn from_file(path: impl AsRef<Path>, eps: Option<&[ExecutionProviderDispatch]>) -> Result<Self> {
        let model = OnnxModel::from_file(path, eps)?;
        let rank0_timestep = model
            .input_shapes()
            .get("timestep")
            .map(|s| s.is_empty())
            .unwrap_or(false);
        Ok(Self { model, rank0_timestep })
    }

    pub fn call(
        &mut self,
        latents: ArrayD<f32>,
        timestep: i64,
        text_embeddings: ArrayD<f32>,
    ) -> Result<ArrayD<f32>> {
        let ts: ArrayD<i64> = if self.rank0_timestep {
            ArrayD::from_shape_vec(IxDyn(&[]), vec![timestep])?
        } else {
            ArrayD::from_shape_vec(IxDyn(&[1]), vec![timestep])?
        };

        let out = self.model.call(
            vec![
                ("sample", latents.into()),
                ("timestep", ts.into()),
                ("encoder_hidden_states", text_embeddings.into()),
            ],
            &["out_sample"],
        )?;
        Ok(out.into_iter().next().unwrap())
    }
}
