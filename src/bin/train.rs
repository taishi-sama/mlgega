use std::{io, process::exit, sync::Arc};

use burn::{
    config::Config, module::Module, optim::decay::WeightDecayConfig, tensor::{Device, DeviceConfig, DeviceIndex},
};

use mlgega::{
    dataset::DbPediaDataset, model::{TextGenerationModel, TextGenerationModelConfig}, tokenizer::{Gpt2Tokenizer, Tokenizer}, training::{self, ExperimentConfig},
};
use burn::tensor::Element;


fn main() {
    let transformer_config = burn::nn::transformer::TransformerEncoderConfig::new(384, 1536, 12, 6);

    let mut device: Device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    // let mut device = Device::cuda(DeviceIndex::Default);
    let config = ExperimentConfig::new(
        transformer_config.with_norm_first(true),
        burn::optim::AdamConfig::new().with_weight_decay(Some(WeightDecayConfig::new(1.0e-6))),
    );

    device
        .configure(DeviceConfig::default().float_dtype(f32::dtype()))
        .unwrap();

    training::train::<DbPediaDataset>(
        device,
        DbPediaDataset::train(),
        DbPediaDataset::test(),
        config,
        "../text-generation",
    );
}
