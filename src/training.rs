use crate::{
    Gpt2Tokenizer, Tokenizer, batcher::TextGenerationBatcher, dataset::TextGenerationItem, model::TextGenerationModelConfig,
};
use burn::{
    data::{
        dataloader::DataLoaderBuilder,
        dataset::{Dataset, transform::SamplerDataset},
    }, lr_scheduler::{LrSchedulerRecord, noam::NoamLrSchedulerConfig}, nn::transformer::TransformerEncoderConfig, optim::{AdamConfig, OptimizerRecord}, prelude::*, store::ModuleRecord, train::{
        Learner, SupervisedTraining, metric::{AccuracyMetric, CpuMemory, CudaMetric, LearningRateMetric, LossMetric, PerplexityMetric},
    },
};
use std::{fs, sync::Arc};

#[derive(Config, Debug)]
pub struct ExperimentConfig {
    transformer: TransformerEncoderConfig,
    optimizer: AdamConfig,
    #[config(default = 512)]
    max_seq_length: usize,
    #[config(default = 6)]
    batch_size: usize,
    #[config(default = 50)]
    num_epochs: usize,
}

pub fn train<D: Dataset<TextGenerationItem> + 'static>(
    device: Device,
    dataset_train: D,
    dataset_test: D,
    config: ExperimentConfig,
    artifact_dir: &str,
) {
    let tokenizer = Arc::new(Gpt2Tokenizer::default());
    let batcher = TextGenerationBatcher::new(tokenizer.clone(), config.max_seq_length);
    let device = device.autodiff();

    let model = TextGenerationModelConfig::new(
        config.transformer.clone(),
        tokenizer.vocab_size(),
        tokenizer.pad_token(),
        config.max_seq_length,
    )
    .init(&device);

    let dataloader_train = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        .num_workers(16)
        .build(SamplerDataset::new(dataset_train, 10_000));

    let dataloader_test = DataLoaderBuilder::new(batcher)
        .batch_size(config.batch_size)
        .num_workers(4)
        .build(SamplerDataset::new(dataset_test, 1000));

    let accum = 6; // Effective batch size = 6 * 6 = 32.
    let optim = config.optimizer.init();
    let lr_scheduler = NoamLrSchedulerConfig::new(1.0)
        .with_warmup_steps(6000)
        .with_model_size(config.transformer.d_model)
        .init()
        .unwrap();

    let training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_test)
        .metric_train(CudaMetric::new())
        .metric_valid(CudaMetric::new())
        .metric_train(CpuMemory::new())
        .metric_valid(CpuMemory::new())
        .metric_train_numeric(AccuracyMetric::new().with_pad_token(tokenizer.pad_token()))
        .metric_valid_numeric(AccuracyMetric::new().with_pad_token(tokenizer.pad_token()))
        .metric_train_numeric(PerplexityMetric::new().with_pad_token(tokenizer.pad_token()))
        .metric_valid_numeric(PerplexityMetric::new().with_pad_token(tokenizer.pad_token()))
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .metric_train_numeric(LearningRateMetric::new())
        .with_default_checkpointers()
        .grads_accumulation(accum)
        .num_epochs(config.num_epochs)
        .summary();
    let mut learner = Learner::new(model, optim, lr_scheduler);
    if fs::exists(format!("{artifact_dir}/model.bpk")).unwrap_or(false) {
        println!("Existing model found!");
        learner.load_model(ModuleRecord::load(format!("{artifact_dir}/model.bpk")).unwrap());
        println!("Model loaded successfully!");
    }
    if fs::exists(format!("{artifact_dir}/scheduler.bpk")).unwrap_or(false) {
        println!("Existing scheduler found!");
        learner.load_scheduler(LrSchedulerRecord::load(format!("{artifact_dir}/scheduler.bpk")).unwrap());
        println!("Scheduler loaded successfully!");
    }
    if fs::exists(format!("{artifact_dir}/optim.bpk")).unwrap_or(false) {
        println!("Existing optim found!");
        learner.load_optim(OptimizerRecord::load(format!("{artifact_dir}/optim.bpk")).unwrap());
        println!("Optim loaded successfully!");
    }
    let result = training.launch(learner);

    config.save(format!("{artifact_dir}/config.json")).unwrap();

    result
        .model
        .into_record()
        .save(format!("{artifact_dir}/model"))
        .unwrap();
}
