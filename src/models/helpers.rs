use anyhow::{Context, Result, anyhow};
use ndarray::{IxDyn, ArrayD};
use ort::{
    ep::ExecutionProviderDispatch,
    session::Session,
    value::{Value, Tensor, TensorElementType, ValueType},
};
use std::{collections::HashMap, path::Path};

#[derive(Debug, Clone)]
pub enum InputTensor {
    F32(ArrayD<f32>),
    I64(ArrayD<i64>),
}

impl From<ArrayD<f32>> for InputTensor {
    fn from(a: ArrayD<f32>) -> Self {
        InputTensor::F32(a)
    }
}
impl From<ArrayD<i64>> for InputTensor {
    fn from(a: ArrayD<i64>) -> Self {
        InputTensor::I64(a)
    }
}

/// Cast a caller tensor to the dtype the graph wants, producing an
/// ort Value. f16 uses the `half` crate's f16.
fn cast_to_value(tensor: InputTensor, target: TensorElementType) -> Result<Value> {
    let v: Value = match (tensor, target) {
        (InputTensor::F32(a), TensorElementType::Float32) => Tensor::from_array(a)?.into(),
        (InputTensor::F32(a), TensorElementType::Float16) => {
            Tensor::from_array(a.mapv(half::f16::from_f32))?.into()
        }
        (InputTensor::F32(a), TensorElementType::Int64) => {
            Tensor::from_array(a.mapv(|x| x as i64))?.into()
        }
        (InputTensor::F32(a), TensorElementType::Int32) => {
            Tensor::from_array(a.mapv(|x| x as i32))?.into()
        }
        (InputTensor::I64(a), TensorElementType::Int64) => Tensor::from_array(a)?.into(),
        (InputTensor::I64(a), TensorElementType::Int32) => {
            Tensor::from_array(a.mapv(|x| x as i32))?.into()
        }
        (InputTensor::I64(a), TensorElementType::Float32) => {
            Tensor::from_array(a.mapv(|x| x as f32))?.into()
        }
        (t, d) => return Err(anyhow!("unsupported cast {t:?} -> {d:?}")),
    };
    Ok(v)
}

pub struct OnnxModel {
    session: Session,
}

impl OnnxModel {
    /// Build a session from a checkpoint file on disk.
    pub fn from_file(path: impl AsRef<Path>, eps: Option<&[ExecutionProviderDispatch]>) -> Result<Self> {
        let mut builder = Session::builder()?;

        builder = if let Some(eps) = eps {
            builder.with_execution_providers(eps)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("register execution providers")?
        } else { builder };

        
        let session = builder.commit_from_file(path).context("load ONNX model")?;

        Ok(Self { session })
    }

    pub fn input_names(&self) -> Vec<String> {
        self.session.inputs().iter().map(|i| i.name().to_string()).collect()
    }

    pub fn output_names(&self) -> Vec<String> {
        self.session.outputs().iter().map(|o| o.name().to_string()).collect()
    }

    pub fn input_shapes(&self) -> HashMap<&str, Vec<i64>> {
        self.session
            .inputs()
            .iter()
            .filter_map(|i| {
                i.dtype()
                    .tensor_shape()
                    .map(|dims| (i.name(), dims.to_vec()))
            })
            .collect()
    }

    pub fn output_shapes(&self) -> HashMap<&str, Vec<i64>> {
        self.session
            .outputs()
            .iter()
            .filter_map(|o| {
                o.dtype()
                    .tensor_shape()
                    .map(|dims| (o.name(), dims.to_vec()))
            })
            .collect()
    }

    pub fn output_dtypes(&self) -> HashMap<String, TensorElementType> {
        self.session
            .outputs()
            .iter()
            .filter_map(|o| match o.dtype() {
                ValueType::Tensor { ty, .. } => Some((o.name().to_string(), *ty)),
                _ => None,
            })
            .collect()
    }

    pub fn input_dtypes(&self) -> HashMap<String, TensorElementType> {
        self.session
            .inputs()
            .iter()
            .filter_map(|i| match i.dtype() {
                ValueType::Tensor { ty, .. } => Some((i.name().to_string(), *ty)),
                _ => None,
            })
            .collect()
    }

    /// Generic forward call. Casts each named input to the graph's declared
    /// dtype, runs, and pulls the requested outputs back as f32 arrays.
    pub fn call(
        &mut self,
        inputs: Vec<(&str, InputTensor)>,
        output_names: &[&str],
    ) -> Result<Vec<ArrayD<f32>>> {
        let dtypes = self.input_dtypes();

        // Build ort Values, casting to each input's declared dtype.
        let mut feeds: Vec<(String, Value)> = Vec::with_capacity(inputs.len());
        for (name, tensor) in inputs {
            let target = *dtypes
                .get(name)
                .ok_or_else(|| anyhow!("unknown input '{name}'"))?;
            feeds.push((name.to_string(), cast_to_value(tensor, target)?));
        }

        let outputs = self.session.run(feeds)?;

        // Extract outputs by name, cast as f32.
        let mut results = Vec::with_capacity(output_names.len());
        for &name in output_names {
            let val = outputs
                .get(name)
                .ok_or_else(|| anyhow!("missing output '{name}'"))?;
            let (shape, data) = val.try_extract_tensor::<f32>()?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            results.push(ArrayD::from_shape_vec(IxDyn(&dims), data.to_vec())?);
        }
        Ok(results)
    }
}
