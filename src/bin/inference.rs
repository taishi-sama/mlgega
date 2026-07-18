use std::{io, process::exit, sync::Arc};

use burn::{
    config::Config, module::Module, optim::decay::WeightDecayConfig, tensor::{Device, DeviceConfig, DeviceIndex},
};

use burn::tensor::Element;
use mlgega::{model::TextGenerationModelConfig, tokenizer::{Gpt2Tokenizer, Tokenizer}};


fn main() {
    let transformer_config = burn::nn::transformer::TransformerEncoderConfig::new(384, 1536, 12, 6);

    let mut device: Device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    // let mut device = Device::cuda(DeviceIndex::Default);
    device.configure(DeviceConfig::default().float_dtype(burn::tensor::f16::dtype()))
        .unwrap();
    let tokenizer = Arc::new(Gpt2Tokenizer::default());
    let model_config = TextGenerationModelConfig::new(
        transformer_config,
        tokenizer.vocab_size(),
        tokenizer.pad_token(),
        512,
    );
    let model = model_config
        .init(&device)
        .load_file("../text-generation/model.bpk");
    let mut s = "Rock is the third studio album by French nu metal band ".to_owned();
    // while true {
    //     let inf = model.forward_inference(tokenizer.clone(), &s);
    //     s += &inf;
    //     println!("{}", s);
    //     let mut t = "".to_owned();
    //     io::stdin().read_line(&mut t).unwrap();
    // }
    let result =  model.generate(tokenizer, &s, 10);

    println!("{}", result)
    // let config = ExperimentConfig::new(
    //     transformer_config.with_norm_first(true),
    //     burn::optim::AdamConfig::new().with_weight_decay(Some(WeightDecayConfig::new(1.0e-6))),
    // );

    // device
    //     .configure(DeviceConfig::default().float_dtype(f32::dtype()))
    //     .unwrap();

    // training::train::<DbPediaDataset>(
    //     device,
    //     DbPediaDataset::train(),
    //     DbPediaDataset::test(),
    //     config,
    //     "/home/taishi-sama/Desktop/projects/text-generation",
    // );
}
