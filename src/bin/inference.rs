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
    let s = "Rock is the third studio album by French nu metal band ".to_owned();
    let result =  model.generate(tokenizer.clone(), &s, 250);
    println!("{}", result);
    loop {
        let mut t = String::new();
        io::stdin().read_line(&mut t).unwrap();
        t = t.trim_end_matches(&['\n', '\r']).to_owned();
        let result =  model.generate(tokenizer.clone(), &t, 250);
        println!("{result}")
    }
}
