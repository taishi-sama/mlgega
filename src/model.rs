use std::sync::Arc;

use burn::{
    nn::{
        Embedding, EmbeddingConfig, Linear, LinearConfig,
        attention::{generate_autoregressive_mask, generate_padding_mask},
        loss::CrossEntropyLossConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    }, prelude::*, tensor::{BoolStore::Native, DType::Bool}, train::{ClassificationOutput, InferenceStep, TrainOutput, TrainStep},
};
use log::{error, warn};

use crate::{batcher::TrainingTextGenerationBatch, tokenizer::Tokenizer};

use rand::{Rng, random};

/// Applies a repetition penalty to the raw logits.
/// A penalty of 1.0 means no penalty. 1.2 is a strong penalty.
pub fn apply_repetition_penalty(
    logits: &mut [f32], 
    generated_tokens: &[usize], 
    penalty: f32
) {
    if penalty <= 1.0 {
        return;
    }

    for &token_id in generated_tokens {
        let logit = logits[token_id];
        
        // If the logit is positive, divide to shrink it toward zero.
        // If the logit is negative, multiply to push it further negative.
        logits[token_id] = if logit > 0.0 {
            logit / penalty
        } else {
            logit * penalty
        };
    }
}

fn sample_logits(logits: &[f32], temperature: f32, top_k: usize) -> usize {
    // 1. Pair each logit with its original vocabulary index
    let mut logits_with_indices: Vec<(usize, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .collect();

    // 2. Apply Temperature Scaling
    // T > 1.0 makes distribution flatter (more random)
    // T < 1.0 makes distribution sharper (more deterministic)
    if temperature != 1.0 {
        for (_, val) in logits_with_indices.iter_mut() {
            *val /= temperature;
        }
    }

    // 3. Top-K Filtering: Sort descending and keep only the top K tokens
    logits_with_indices.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let safe_top_k = top_k.min(logits_with_indices.len());
    logits_with_indices.truncate(safe_top_k);

    // 4. Softmax (with numerical stability trick)
    let max_logit = logits_with_indices[0].1;
    let mut exp_sum = 0.0;
    let mut probs = Vec::with_capacity(safe_top_k);
    
    for (_, val) in logits_with_indices.iter() {
        let exp_val = (*val - max_logit).exp();
        exp_sum += exp_val;
        probs.push(exp_val);
    }
    
    // Normalize into a probability distribution that sums to 1.0
    for p in probs.iter_mut() {
        *p /= exp_sum;
    }

    // 5. Multinomial Sampling
    let r: f32 = random(); // Random float between 0.0 and 1.0
    let mut cumulative = 0.0;
    
    for (i, p) in probs.iter().enumerate() {
        cumulative += p;
        if r <= cumulative {
            return logits_with_indices[i].0;
        }
    }
    
    // Fallback in case of floating point rounding errors
    logits_with_indices.last().unwrap().0
}

#[derive(Config, Debug)]
pub struct TextGenerationModelConfig {
    transformer: TransformerEncoderConfig,
    vocab_size: usize,
    pad_token: usize,
    max_seq_length: usize,
}

#[derive(Module, Debug)]
pub struct TextGenerationModel {
    transformer: TransformerEncoder,
    embedding_token: Embedding,
    embedding_pos: Embedding,
    output: Linear,
    vocab_size: usize,
    pad_token: usize,
    max_seq_length: usize,
}

impl TextGenerationModelConfig {
    pub fn init(&self, device: &Device) -> TextGenerationModel {
        let output = LinearConfig::new(self.transformer.d_model, self.vocab_size).init(device);
        let transformer = self.transformer.init(device);
        let embedding_token =
            EmbeddingConfig::new(self.vocab_size, self.transformer.d_model).init(device);
        
        let embedding_pos =
            EmbeddingConfig::new(self.max_seq_length, self.transformer.d_model).init(device);

        TextGenerationModel {
            transformer,
            embedding_token,
            embedding_pos,
            output,
            vocab_size: self.vocab_size,
            pad_token: self.pad_token,
            max_seq_length: self.max_seq_length,
        }
    }
}

impl TextGenerationModel {
    pub fn generate(&self, tokenizer: Arc<dyn Tokenizer>, prompt: &str, max_new_tokens: usize) -> String {
        let device = &self.devices()[0];
        
        let mut tokens_list = tokenizer.encode(prompt, true); 
        
        let eos_token = tokenizer.end_token(); 
        if Some(&eos_token) == tokens_list.last() {
            tokens_list.pop();
        }
        
        // Define generation hyperparameters
        let temperature = 0.4;          // Bumped slightly to work well with penalty
        let top_k = 40;                 // Only sample from top 40 words
        let repetition_penalty = 1.05;  // 1.10 to 1.20 works best for this model size
        
        for _ in 0..max_new_tokens {
            let seq_length = tokens_list.len();
            let tokens_tensor = Tensor::<1, Int>::from_ints(tokens_list.as_slice(), device)
                .reshape([1, seq_length]);

            let index_positions = Tensor::arange(0..seq_length as i64, device)
                .reshape([1, seq_length]);

            let embedding_positions = self.embedding_pos.forward(index_positions);
            let embedding_tokens = self.embedding_token.forward(tokens_tensor);
            
            let embedding = (embedding_positions + embedding_tokens) / 2; 

            let mask_attn = generate_autoregressive_mask(1, seq_length, device);
            
            let encoded = self.transformer.forward(
                TransformerEncoderInput::new(embedding)
                    .mask_attn(mask_attn)
            );

            let output = self.output.forward(encoded);
            
            // 1. Slice to get just the last token's logits: Shape [1, 1, Vocab]
            let last_token_logits = output.slice([0..1, (seq_length - 1)..seq_length]);
            
            // 2. Flatten the tensor so we can extract it to CPU: Shape [Vocab]
            let logits_flat = last_token_logits.flatten::<1>(0, 2);
            
            // 3. Extract the raw f32 data into a mutable Vec
            let logits_data = logits_flat.into_data();
            let logits_slice = logits_data.as_slice::<f32>().expect("Failed to cast logits to f32");
            let mut logits_vec = logits_slice.to_vec();
            
            // 4. Apply Repetition Penalty to tokens already in context
            apply_repetition_penalty(&mut logits_vec, &tokens_list, repetition_penalty);
            
            // 5. Sample!
            let next_token_id = sample_logits(&logits_vec, temperature, top_k);
            
            tokens_list.push(next_token_id);
            
            if next_token_id == eos_token { 
                break; 
            }
        }

        tokenizer.decode(&tokens_list)
    }
}

impl TextGenerationModel {
    pub fn forward_training(&self, item: TrainingTextGenerationBatch) -> ClassificationOutput {
        let [batch_size, seq_length] = item.tokens_inputs.dims();
        let device = &self.devices()[0];

        let inputs = item.tokens_inputs.clone().to_device(device);
        let targets = item.targets.to_device(device);
        let mask_pad = item.mask_pad.to_device(device);

        let index_positions = Tensor::arange(0..seq_length as i64, device)
            .reshape([1, seq_length])
            .repeat_dim(0, batch_size);

        let embedding_positions = self.embedding_pos.forward(index_positions);
        let embedding_tokens = self.embedding_token.forward(inputs);
        let embedding = (embedding_positions.clone() + embedding_tokens.clone()) / 2;

        let mask_attn = generate_autoregressive_mask(batch_size, seq_length, device);
        let encoded = self.transformer.forward(
            TransformerEncoderInput::new(embedding)
                .mask_pad(mask_pad)
                .mask_attn(mask_attn.clone()),
        );

        let output = self.output.forward(encoded.clone());
        let output_flatten = output.clone().reshape([batch_size * seq_length, self.vocab_size]);
        let targets_flatten = targets.reshape([batch_size * seq_length]);
        // warn!("{output_flatten}");
        // warn!("{targets_flatten}");

        let loss = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![self.pad_token]))
            .init(&output_flatten.device());
        let loss = loss.forward(output_flatten.clone(), targets_flatten.clone());
        let debug = loss.clone().is_finite().all();
        if !debug.to_data().convert_dtype(Bool(Native)).as_slice::<bool>().unwrap()[0] {
            let item = item.tokens_inputs;
            error!("NaN poisoning detected!");
            error!("Inputs: {item}");
            error!("embedding_positions: {embedding_positions}");
            error!("embedding_tokens: {embedding_tokens}");
            error!("mask_attn: {mask_attn}");
            error!("encoded: {encoded}");
            error!("Output: {output}")
        }
        ClassificationOutput {
            loss,
            output: output_flatten,
            targets: targets_flatten,
        }
    }
}

impl TrainStep for TextGenerationModel {
    type Input = TrainingTextGenerationBatch;
    type Output = ClassificationOutput;

    fn step(&self, item: TrainingTextGenerationBatch) -> TrainOutput<ClassificationOutput> {
        let item = self.forward_training(item);
        let grads = item.loss.backward();

        TrainOutput::new(self, grads, item)
    }
}

impl InferenceStep for TextGenerationModel {
    type Input = TrainingTextGenerationBatch;
    type Output = ClassificationOutput;

    fn step(&self, item: TrainingTextGenerationBatch) -> ClassificationOutput {
        self.forward_training(item)
    }
}
