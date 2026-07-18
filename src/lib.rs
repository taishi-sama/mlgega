use std::{io, process::exit, sync::Arc};

use burn::{
    config::Config,
    module::Module,
    optim::decay::WeightDecayConfig,
    tensor::{Device, DeviceConfig},
};

use crate::{
    dataset::DbPediaDataset,
    model::{TextGenerationModel, TextGenerationModelConfig},
    tokenizer::{Gpt2Tokenizer, Tokenizer},
    training::ExperimentConfig,
};
use burn::tensor::Element;
pub mod batcher;
pub mod dataset;
pub mod model;
pub mod tokenizer;
pub mod training;
