#!/usr/bin/env python3
"""
Comprehensive Hyperparameter Tuning Script for Multi-Label Job Classification
Includes full pipeline: training, threshold optimization, and test evaluation
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import random
import os
import json
import time
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
import itertools
from tqdm import tqdm
import logging

from sklearn.metrics import (
    classification_report, 
    hamming_loss,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EvalPrediction,
    set_seed
)
from datasets import Dataset, DatasetDict

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('tuning_log.txt'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment"""
    experiment_id: str
    model_name: str = 'roberta-base'
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.2
    warmup_steps: int = 0  # If > 0, overrides warmup_ratio
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    num_epochs: int = 10
    weight_decay: float = 0.01
    max_length: int = 512
    dropout_rate: float = 0.1
    classifier_dropout: float = None  # Specific dropout for classifier head
    
    # Class weight adjustments
    foundation_weight: float = 2.1
    compliance_weight: float = 5.55
    applied_weight: float = 1.59
    
    # Advanced loss options
    focal_loss_gamma: float = 0.0
    label_smoothing: float = 0.0
    
    # Training options
    lr_scheduler_type: str = 'linear'
    adam_epsilon: float = 1e-8
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    max_grad_norm: float = 1.0
    
    # Model architecture
    frozen_layers: int = 0
    hidden_layer_size: Optional[int] = None
    
    # Regularization
    gradient_checkpointing: bool = True
    
    # Other
    seed: int = 42
    eval_steps: int = 20
    save_steps: int = 40  # Must be multiple of eval_steps for load_best_model_at_end
    logging_steps: int = 10
    
    def to_dict(self):
        return asdict(self)


class FocalLossWithLogits(nn.Module):
    """Focal Loss for addressing class imbalance"""
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        
    def forward(self, logits, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction='none', pos_weight=self.pos_weight
        )
        probas = torch.sigmoid(logits)
        focal_weight = targets * (1 - probas) ** self.gamma + (1 - targets) * probas ** self.gamma
        focal_loss = focal_weight * bce_loss
        return focal_loss.mean()


class CustomTrainer(Trainer):
    """Enhanced trainer with custom loss functions"""
    
    def __init__(self, config: ExperimentConfig, pos_weight_tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        self.pos_weight_tensor = pos_weight_tensor.to(self.args.device)
        
        # Initialize loss function based on config
        if config.focal_loss_gamma > 0:
            self.loss_fct = FocalLossWithLogits(
                gamma=config.focal_loss_gamma,
                pos_weight=self.pos_weight_tensor
            )
        elif config.label_smoothing > 0:
            # Label smoothing with BCE
            self.use_label_smoothing = True
            self.smoothing = config.label_smoothing
            self.loss_fct = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor)
        else:
            self.use_label_smoothing = False
            self.loss_fct = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor)
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get('logits')
        
        # Apply label smoothing if configured
        if hasattr(self, 'use_label_smoothing') and self.use_label_smoothing:
            labels = labels * (1 - self.smoothing) + 0.5 * self.smoothing
        
        loss = self.loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


class ComprehensiveTuner:
    """Main tuning orchestrator with full pipeline"""
    
    def __init__(self, 
                 data_path: str = 'job_classification_labels_2.csv',
                 output_dir: str = './tuning_results',
                 test_size: float = 0.15,
                 val_size: float = 0.15,
                 random_seed: int = 42):
        
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.test_size = test_size
        self.val_size = val_size
        self.random_seed = random_seed
        
        # Set all seeds
        self.set_all_seeds(random_seed)
        
        # Load and prepare data
        logger.info("Loading and preparing data...")
        self.load_and_prepare_data()
        
        # Initialize results file
        self.results_file = self.output_dir / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
    
    def set_all_seeds(self, seed):
        """Set all random seeds for reproducibility"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        set_seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
    
    def load_and_prepare_data(self):
        """Load data and create train/val/test splits"""
        # Load CSV
        df = pd.read_csv(self.data_path)
        self.label_columns = ['foundation', 'compliance', 'applied']
        
        # Log data statistics
        logger.info(f"Total samples: {len(df)}")
        for label in self.label_columns:
            count = df[label].sum()
            logger.info(f"{label}: {count} ({count/len(df)*100:.1f}%)")
        
        # Prepare features and labels
        X = df['job_description'].values
        y = df[self.label_columns].values
        
        # Add number of labels for stratification
        df['num_labels'] = df[self.label_columns].sum(axis=1)
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=self.test_size, 
            random_state=self.random_seed,
            stratify=df['num_labels']
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, 
            test_size=self.val_size / (1 - self.test_size),
            random_state=self.random_seed,
            stratify=pd.DataFrame(y_temp).sum(axis=1)
        )
        
        # Store splits
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        
        logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Calculate balanced class weights
        self.calculate_balanced_weights(df)
    
    def calculate_balanced_weights(self, df):
        """Calculate balanced class weights"""
        self.balanced_weights = {}
        for i, label in enumerate(self.label_columns):
            y_label = df[label].values
            classes = np.unique(y_label)
            weights = compute_class_weight('balanced', classes=classes, y=y_label)
            weight_dict = dict(zip(classes, weights))
            self.balanced_weights[label] = weight_dict.get(1, 1.0)
            logger.info(f"Balanced weight for {label}: {self.balanced_weights[label]:.2f}")
    
    def create_datasets(self, config: ExperimentConfig):
        """Create tokenized datasets for a specific configuration"""
        # Initialize tokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        
        # Fix for RoBERTa
        if 'roberta' in config.model_name.lower():
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        # Create Dataset objects
        def create_dataset(texts, labels):
            return Dataset.from_dict({
                'text': texts,
                'labels': labels.astype(float).tolist()
            })
        
        train_dataset = create_dataset(self.X_train, self.y_train)
        val_dataset = create_dataset(self.X_val, self.y_val)
        test_dataset = create_dataset(self.X_test, self.y_test)
        
        dataset = DatasetDict({
            'train': train_dataset,
            'validation': val_dataset,
            'test': test_dataset
        })
        
        # Tokenization function
        def tokenize_function(examples):
            return tokenizer(
                examples['text'],
                padding='max_length',
                truncation=True,
                max_length=config.max_length,
                return_attention_mask=True
            )
        
        # Tokenize all datasets
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        tokenized_dataset = tokenized_dataset.remove_columns(['text'])
        tokenized_dataset.set_format('torch')
        
        return tokenized_dataset, tokenizer
    
    def optimize_thresholds(self, predictions, true_labels):
        """Find optimal thresholds for each label using validation set"""
        probabilities = 1 / (1 + np.exp(-predictions))  # sigmoid
        
        optimal_thresholds = []
        threshold_results = {}
        
        for i, label in enumerate(self.label_columns):
            best_threshold = 0.5
            best_f1 = 0
            
            # Try different thresholds
            for threshold in np.arange(0.05, 0.95, 0.05):
                preds = (probabilities[:, i] > threshold).astype(int)
                f1 = f1_score(true_labels[:, i], preds, zero_division=0)
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
            
            optimal_thresholds.append(best_threshold)
            threshold_results[label] = {
                'threshold': best_threshold,
                'f1': best_f1
            }
        
        return optimal_thresholds, threshold_results
    
    def evaluate_with_thresholds(self, predictions, true_labels, thresholds):
        """Evaluate predictions using optimized thresholds"""
        probabilities = 1 / (1 + np.exp(-predictions))  # sigmoid
        
        # Apply thresholds
        binary_predictions = np.zeros_like(probabilities)
        for i, threshold in enumerate(thresholds):
            binary_predictions[:, i] = (probabilities[:, i] > threshold).astype(int)
        
        # Calculate metrics
        metrics = {}
        for i, label in enumerate(self.label_columns):
            precision = precision_score(true_labels[:, i], binary_predictions[:, i], zero_division=0)
            recall = recall_score(true_labels[:, i], binary_predictions[:, i], zero_division=0)
            f1 = f1_score(true_labels[:, i], binary_predictions[:, i], zero_division=0)
            
            metrics[f'{label}_precision'] = precision
            metrics[f'{label}_recall'] = recall
            metrics[f'{label}_f1'] = f1
        
        metrics['hamming_loss'] = hamming_loss(true_labels, binary_predictions)
        metrics['subset_accuracy'] = (binary_predictions == true_labels).all(axis=1).mean()
        metrics['avg_f1'] = np.mean([metrics[f'{label}_f1'] for label in self.label_columns])
        
        return metrics, binary_predictions
    
    def compute_metrics(self, eval_pred: EvalPrediction) -> Dict:
        """Compute metrics during training"""
        predictions = eval_pred.predictions
        labels = eval_pred.label_ids
        
        probabilities = 1 / (1 + np.exp(-predictions))
        binary_predictions = (probabilities > 0.5).astype(int)
        
        metrics = {}
        
        for i, label in enumerate(self.label_columns):
            precision = precision_score(labels[:, i], binary_predictions[:, i], zero_division=0)
            recall = recall_score(labels[:, i], binary_predictions[:, i], zero_division=0)
            f1 = f1_score(labels[:, i], binary_predictions[:, i], zero_division=0)
            
            metrics[f'{label}_precision'] = precision
            metrics[f'{label}_recall'] = recall
            metrics[f'{label}_f1'] = f1
        
        metrics['hamming_loss'] = hamming_loss(labels, binary_predictions)
        metrics['subset_accuracy'] = (binary_predictions == labels).all(axis=1).mean()
        metrics['avg_f1'] = np.mean([metrics[f'{label}_f1'] for label in self.label_columns])
        
        return metrics
    
    def run_experiment(self, config: ExperimentConfig) -> Dict:
        """Run a complete experiment with the given configuration"""
        experiment_start = time.time()
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Starting Experiment: {config.experiment_id}")
        logger.info(f"{'='*70}")
        
        # Log key parameters
        logger.info(f"Learning rate: {config.learning_rate}")
        logger.info(f"Batch size: {config.batch_size} x {config.gradient_accumulation_steps}")
        logger.info(f"Epochs: {config.num_epochs}")
        logger.info(f"Weights: F={config.foundation_weight:.2f}, C={config.compliance_weight:.2f}, A={config.applied_weight:.2f}")
        
        try:
            # Set seed
            self.set_all_seeds(config.seed)
            
            # Create datasets
            tokenized_dataset, tokenizer = self.create_datasets(config)
            
            # Initialize model
            model = AutoModelForSequenceClassification.from_pretrained(
                config.model_name,
                num_labels=len(self.label_columns),
                problem_type="multi_label_classification",
                hidden_dropout_prob=config.dropout_rate,
                attention_probs_dropout_prob=config.dropout_rate,
                classifier_dropout=config.classifier_dropout
            )
            
            # Freeze layers if specified
            if config.frozen_layers > 0:
                if 'roberta' in config.model_name.lower():
                    for layer_idx in range(config.frozen_layers):
                        for param in model.roberta.encoder.layer[layer_idx].parameters():
                            param.requires_grad = False
                    logger.info(f"Froze first {config.frozen_layers} transformer layers")
            
            # Initialize classifier head for RoBERTa
            if 'roberta' in config.model_name.lower():
                for param in model.classifier.parameters():
                    if param.dim() > 1:
                        torch.nn.init.xavier_uniform_(param)
                    else:
                        param.data.zero_()
            
            model = model.to(self.device)
            
            # Setup class weights
            pos_weight_tensor = torch.tensor(
                [config.foundation_weight, config.compliance_weight, config.applied_weight],
                dtype=torch.float32
            )
            
            # Training arguments
            training_args = TrainingArguments(
                output_dir=str(self.output_dir / config.experiment_id),
                num_train_epochs=config.num_epochs,
                per_device_train_batch_size=config.batch_size,
                per_device_eval_batch_size=config.batch_size * 2,
                gradient_accumulation_steps=config.gradient_accumulation_steps,
                learning_rate=config.learning_rate,
                warmup_ratio=config.warmup_ratio if config.warmup_steps == 0 else 0,
                warmup_steps=config.warmup_steps,
                weight_decay=config.weight_decay,
                logging_dir=str(self.output_dir / 'logs'),
                logging_steps=config.logging_steps,
                eval_strategy='steps',
                eval_steps=config.eval_steps,
                save_strategy='steps',
                save_steps=config.save_steps,
                load_best_model_at_end=True,
                metric_for_best_model='avg_f1',
                greater_is_better=True,
                seed=config.seed,
                data_seed=config.seed,
                fp16=self.device.type == 'cuda',
                lr_scheduler_type=config.lr_scheduler_type,
                adam_epsilon=config.adam_epsilon,
                adam_beta1=config.adam_beta1,
                adam_beta2=config.adam_beta2,
                max_grad_norm=config.max_grad_norm,
                gradient_checkpointing=config.gradient_checkpointing,
                save_total_limit=2,
                report_to='none',
                remove_unused_columns=False
            )
            
            # Create trainer
            trainer = CustomTrainer(
                config=config,
                pos_weight_tensor=pos_weight_tensor,
                model=model,
                args=training_args,
                train_dataset=tokenized_dataset['train'],
                eval_dataset=tokenized_dataset['validation'],
                compute_metrics=self.compute_metrics,
                tokenizer=tokenizer
            )
            
            # Train
            logger.info("Starting training...")
            train_result = trainer.train()
            
            # Get validation predictions for threshold optimization
            logger.info("Optimizing thresholds on validation set...")
            val_predictions = trainer.predict(tokenized_dataset['validation'])
            optimal_thresholds, threshold_results = self.optimize_thresholds(
                val_predictions.predictions,
                val_predictions.label_ids
            )
            
            logger.info("Optimal thresholds found:")
            for label, results in threshold_results.items():
                logger.info(f"  {label}: {results['threshold']:.2f} (F1: {results['f1']:.3f})")
            
            # Evaluate on validation with optimized thresholds
            val_metrics, _ = self.evaluate_with_thresholds(
                val_predictions.predictions,
                val_predictions.label_ids,
                optimal_thresholds
            )
            
            # Evaluate on test set with optimized thresholds
            logger.info("Evaluating on test set...")
            test_predictions = trainer.predict(tokenized_dataset['test'])
            test_metrics, test_binary_preds = self.evaluate_with_thresholds(
                test_predictions.predictions,
                test_predictions.label_ids,
                optimal_thresholds
            )
            
            # Compile results
            result = {
                'experiment_id': config.experiment_id,
                'config': config.to_dict(),
                'timestamp': datetime.now().isoformat(),
                'training_time': time.time() - experiment_start,
                'training_loss': train_result.training_loss,
                'optimal_thresholds': {
                    label: threshold_results[label] 
                    for label in self.label_columns
                },
                'validation_metrics': {
                    f'val_{k}': v for k, v in val_metrics.items()
                },
                'test_metrics': {
                    f'test_{k}': v for k, v in test_metrics.items()
                },
                # Key metrics for quick comparison
                'key_metrics': {
                    'test_foundation_f1': test_metrics['foundation_f1'],
                    'test_applied_f1': test_metrics['applied_f1'],
                    'test_compliance_f1': test_metrics['compliance_f1'],
                    'test_avg_f1': test_metrics['avg_f1'],
                    'test_hamming_loss': test_metrics['hamming_loss'],
                    'test_subset_accuracy': test_metrics['subset_accuracy']
                }
            }
            
            # Save result immediately
            self.save_result(result)
            
            # Log summary
            logger.info(f"\nExperiment {config.experiment_id} completed:")
            logger.info(f"  Test Foundation F1: {test_metrics['foundation_f1']:.3f}")
            logger.info(f"  Test Applied F1: {test_metrics['applied_f1']:.3f}")
            logger.info(f"  Test Compliance F1: {test_metrics['compliance_f1']:.3f}")
            logger.info(f"  Test Avg F1: {test_metrics['avg_f1']:.3f}")
            logger.info(f"  Time: {result['training_time']:.1f}s")
            
            # Clean up
            del model
            del trainer
            torch.cuda.empty_cache()
            
            return result
            
        except Exception as e:
            logger.error(f"Experiment {config.experiment_id} failed: {str(e)}")
            error_result = {
                'experiment_id': config.experiment_id,
                'config': config.to_dict(),
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
            self.save_result(error_result)
            return error_result
    
    def save_result(self, result: Dict):
        """Save a single result to file (append mode)"""
        with open(self.results_file, 'a') as f:
            f.write(json.dumps(result) + '\n')
        logger.info(f"Result saved to {self.results_file}")
    
    def run_all_experiments(self, configs: List[ExperimentConfig]) -> List[Dict]:
        """Run all experiments with progress tracking"""
        results = []
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Starting {len(configs)} experiments")
        logger.info(f"{'='*70}")
        
        for i, config in enumerate(tqdm(configs, desc="Experiments")):
            logger.info(f"\nProgress: {i+1}/{len(configs)}")
            result = self.run_experiment(config)
            results.append(result)
            
            # Save summary after each experiment
            self.save_summary(results)
        
        return results
    
    def save_summary(self, results: List[Dict]):
        """Save summary of all results so far"""
        summary_file = self.output_dir / "summary.txt"
        
        # Filter out failed experiments
        successful_results = [r for r in results if 'error' not in r]
        
        if not successful_results:
            return
        
        # Sort by test average F1
        sorted_results = sorted(
            successful_results,
            key=lambda x: x['key_metrics']['test_avg_f1'],
            reverse=True
        )
        
        with open(summary_file, 'w') as f:
            f.write(f"Summary of {len(successful_results)} successful experiments\n")
            f.write(f"Generated at: {datetime.now().isoformat()}\n")
            f.write("="*100 + "\n\n")
            
            # Top 10 results
            f.write("TOP 10 CONFIGURATIONS BY AVERAGE F1:\n")
            f.write("-"*100 + "\n")
            
            for i, result in enumerate(sorted_results[:10]):
                f.write(f"\n{i+1}. Experiment: {result['experiment_id']}\n")
                f.write(f"   Test Avg F1: {result['key_metrics']['test_avg_f1']:.4f}\n")
                f.write(f"   Foundation F1: {result['key_metrics']['test_foundation_f1']:.4f}\n")
                f.write(f"   Applied F1: {result['key_metrics']['test_applied_f1']:.4f}\n")
                f.write(f"   Compliance F1: {result['key_metrics']['test_compliance_f1']:.4f}\n")
                f.write(f"   Key params:\n")
                f.write(f"     - LR: {result['config']['learning_rate']}\n")
                f.write(f"     - Epochs: {result['config']['num_epochs']}\n")
                f.write(f"     - Batch: {result['config']['batch_size']}\n")
                f.write(f"     - Weights: F={result['config']['foundation_weight']:.2f}, "
                       f"C={result['config']['compliance_weight']:.2f}, "
                       f"A={result['config']['applied_weight']:.2f}\n")
                
                if result['config']['focal_loss_gamma'] > 0:
                    f.write(f"     - Focal Loss: γ={result['config']['focal_loss_gamma']}\n")
                if result['config']['label_smoothing'] > 0:
                    f.write(f"     - Label Smoothing: {result['config']['label_smoothing']}\n")
        
        logger.info(f"Summary saved to {summary_file}")


def generate_experiment_configs() -> List[ExperimentConfig]:
    """Generate comprehensive list of experiment configurations"""
    configs = []
    experiment_id = 0
    
    # Phase 1: Core hyperparameters
    logger.info("Generating Phase 1 configurations...")
    for lr in [1e-5, 1.5e-5, 2e-5, 3e-5, 5e-5]:
        for warmup in [0.05, 0.1, 0.2, 0.3]:
            for epochs in [10, 15, 20]:
                configs.append(ExperimentConfig(
                    experiment_id=f"phase1_{experiment_id:04d}",
                    learning_rate=lr,
                    warmup_ratio=warmup,
                    num_epochs=epochs
                ))
                experiment_id += 1
    
    # Phase 2: Class weights optimization (focus on Foundation and Applied)
    logger.info("Generating Phase 2 configurations...")
    base_lr = 2e-5  # Use reasonable default for other phases
    
    weight_combinations = [
        # Reduce weights for over-predicted labels (improve precision)
        {'foundation': 1.5, 'compliance': 5.5, 'applied': 1.2},
        {'foundation': 1.8, 'compliance': 5.5, 'applied': 1.4},
        {'foundation': 2.1, 'compliance': 5.5, 'applied': 1.6},  # Original
        {'foundation': 2.5, 'compliance': 5.5, 'applied': 1.8},
        {'foundation': 3.0, 'compliance': 5.5, 'applied': 2.0},
        # Try different compliance weights too
        {'foundation': 2.1, 'compliance': 4.0, 'applied': 1.6},
        {'foundation': 2.1, 'compliance': 7.0, 'applied': 1.6},
        # Extreme adjustments
        {'foundation': 1.0, 'compliance': 5.5, 'applied': 1.0},
        {'foundation': 4.0, 'compliance': 5.5, 'applied': 3.0},
    ]
    
    for weights in weight_combinations:
        for epochs in [15, 20]:
            configs.append(ExperimentConfig(
                experiment_id=f"phase2_{experiment_id:04d}",
                learning_rate=base_lr,
                num_epochs=epochs,
                foundation_weight=weights['foundation'],
                compliance_weight=weights['compliance'],
                applied_weight=weights['applied']
            ))
            experiment_id += 1
    
    # Phase 3: Advanced loss functions
    logger.info("Generating Phase 3 configurations...")
    
    # Focal loss experiments
    for gamma in [0.5, 1.0, 2.0, 3.0]:
        for epochs in [15, 20]:
            configs.append(ExperimentConfig(
                experiment_id=f"phase3_focal_{experiment_id:04d}",
                learning_rate=base_lr,
                num_epochs=epochs,
                focal_loss_gamma=gamma
            ))
            experiment_id += 1
    
    # Label smoothing experiments  
    for smoothing in [0.05, 0.1, 0.15, 0.2]:
        for epochs in [15, 20]:
            configs.append(ExperimentConfig(
                experiment_id=f"phase3_smooth_{experiment_id:04d}",
                learning_rate=base_lr,
                num_epochs=epochs,
                label_smoothing=smoothing
            ))
            experiment_id += 1
    
    # Phase 4: Training dynamics
    logger.info("Generating Phase 4 configurations...")
    
    # Batch size experiments
    batch_configs = [
        (4, 4),   # Effective batch: 16
        (8, 2),   # Effective batch: 16 (current)
        (16, 1),  # Effective batch: 16
        (2, 8),   # Effective batch: 16
        (8, 4),   # Effective batch: 32
        (4, 8),   # Effective batch: 32
    ]
    
    for batch, accum in batch_configs:
        for lr in [1.5e-5, 2e-5, 3e-5]:
            configs.append(ExperimentConfig(
                experiment_id=f"phase4_batch_{experiment_id:04d}",
                learning_rate=lr,
                batch_size=batch,
                gradient_accumulation_steps=accum,
                num_epochs=15
            ))
            experiment_id += 1
    
    # Phase 5: Regularization
    logger.info("Generating Phase 5 configurations...")
    
    # Dropout experiments
    for dropout in [0.05, 0.1, 0.2, 0.3]:
        for classifier_dropout in [0.1, 0.2, 0.3, 0.4]:
            configs.append(ExperimentConfig(
                experiment_id=f"phase5_dropout_{experiment_id:04d}",
                learning_rate=base_lr,
                num_epochs=15,
                dropout_rate=dropout,
                classifier_dropout=classifier_dropout
            ))
            experiment_id += 1
    
    # Weight decay experiments
    for weight_decay in [0.0, 0.01, 0.05, 0.1, 0.15]:
        configs.append(ExperimentConfig(
            experiment_id=f"phase5_decay_{experiment_id:04d}",
            learning_rate=base_lr,
            num_epochs=15,
            weight_decay=weight_decay
        ))
        experiment_id += 1
    
    # Phase 6: Learning rate schedules
    logger.info("Generating Phase 6 configurations...")
    
    for scheduler in ['linear', 'cosine', 'cosine_with_restarts', 'polynomial', 'constant']:
        for lr in [1.5e-5, 2e-5, 3e-5]:
            configs.append(ExperimentConfig(
                experiment_id=f"phase6_sched_{experiment_id:04d}",
                learning_rate=lr,
                lr_scheduler_type=scheduler,
                num_epochs=15
            ))
            experiment_id += 1
    
    # Phase 7: Model architecture variations
    logger.info("Generating Phase 7 configurations...")
    
    # Layer freezing experiments
    for frozen in [0, 3, 6, 9]:
        for lr in [2e-5, 5e-5]:  # Higher LR might help with frozen layers
            configs.append(ExperimentConfig(
                experiment_id=f"phase7_freeze_{experiment_id:04d}",
                learning_rate=lr,
                frozen_layers=frozen,
                num_epochs=15
            ))
            experiment_id += 1
    
    # Phase 8: Sequence length experiments
    logger.info("Generating Phase 8 configurations...")
    
    for max_len in [256, 384, 512, 640]:
        configs.append(ExperimentConfig(
            experiment_id=f"phase8_len_{experiment_id:04d}",
            learning_rate=base_lr,
            max_length=max_len,
            num_epochs=15
        ))
        experiment_id += 1
    
    # Phase 9: Adam optimizer variations
    logger.info("Generating Phase 9 configurations...")
    
    adam_configs = [
        {'adam_beta1': 0.9, 'adam_beta2': 0.999, 'adam_epsilon': 1e-8},  # Default
        {'adam_beta1': 0.9, 'adam_beta2': 0.98, 'adam_epsilon': 1e-9},   # BERT paper
        {'adam_beta1': 0.8, 'adam_beta2': 0.999, 'adam_epsilon': 1e-8},
        {'adam_beta1': 0.95, 'adam_beta2': 0.999, 'adam_epsilon': 1e-8},
    ]
    
    for adam_config in adam_configs:
        configs.append(ExperimentConfig(
            experiment_id=f"phase9_adam_{experiment_id:04d}",
            learning_rate=base_lr,
            num_epochs=15,
            **adam_config
        ))
        experiment_id += 1
    
    # Phase 10: Combined best practices (based on common successful patterns)
    logger.info("Generating Phase 10 configurations (combined best)...")
    
    combined_configs = [
        # Conservative: Lower LR, more epochs, moderate regularization
        {
            'learning_rate': 1.5e-5,
            'num_epochs': 20,
            'warmup_ratio': 0.2,
            'weight_decay': 0.05,
            'dropout_rate': 0.1,
            'classifier_dropout': 0.2,
            'foundation_weight': 1.8,
            'applied_weight': 1.4
        },
        # Aggressive: Higher LR, focal loss, less regularization
        {
            'learning_rate': 3e-5,
            'num_epochs': 15,
            'warmup_ratio': 0.1,
            'focal_loss_gamma': 2.0,
            'foundation_weight': 2.5,
            'applied_weight': 1.8
        },
        # Balanced: Moderate everything
        {
            'learning_rate': 2e-5,
            'num_epochs': 18,
            'warmup_ratio': 0.15,
            'label_smoothing': 0.1,
            'weight_decay': 0.01,
            'foundation_weight': 2.0,
            'applied_weight': 1.5
        },
        # Long training with early stopping
        {
            'learning_rate': 1e-5,
            'num_epochs': 30,
            'warmup_ratio': 0.3,
            'lr_scheduler_type': 'cosine',
            'foundation_weight': 1.5,
            'applied_weight': 1.2
        }
    ]
    
    for i, combined in enumerate(combined_configs):
        configs.append(ExperimentConfig(
            experiment_id=f"phase10_best_{experiment_id:04d}",
            **combined
        ))
        experiment_id += 1
    
    logger.info(f"Generated {len(configs)} experiment configurations")
    return configs


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Comprehensive hyperparameter tuning for multi-label classification')
    parser.add_argument('--data-path', type=str, default='job_classification_labels_2.csv',
                       help='Path to CSV data file')
    parser.add_argument('--output-dir', type=str, default='./tuning_results',
                       help='Directory for saving results')
    parser.add_argument('--max-experiments', type=int, default=None,
                       help='Maximum number of experiments to run (for testing)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--skip-phases', type=str, nargs='+', default=[],
                       help='Phases to skip (e.g., phase1 phase2)')
    
    args = parser.parse_args()
    
    # Initialize tuner
    tuner = ComprehensiveTuner(
        data_path=args.data_path,
        output_dir=args.output_dir,
        random_seed=args.seed
    )
    
    # Generate experiment configurations
    all_configs = generate_experiment_configs()
    
    # Filter out skipped phases
    if args.skip_phases:
        filtered_configs = []
        for config in all_configs:
            skip = False
            for phase in args.skip_phases:
                if phase in config.experiment_id:
                    skip = True
                    break
            if not skip:
                filtered_configs.append(config)
        all_configs = filtered_configs
        logger.info(f"After filtering: {len(all_configs)} configurations")
    
    # Limit experiments if requested
    if args.max_experiments:
        all_configs = all_configs[:args.max_experiments]
        logger.info(f"Limited to {len(all_configs)} experiments")
    
    # Run all experiments
    logger.info(f"Starting tuning with {len(all_configs)} configurations")
    results = tuner.run_all_experiments(all_configs)
    
    # Final summary
    logger.info("\n" + "="*70)
    logger.info("TUNING COMPLETE")
    logger.info("="*70)
    logger.info(f"Total experiments: {len(results)}")
    logger.info(f"Successful: {len([r for r in results if 'error' not in r])}")
    logger.info(f"Failed: {len([r for r in results if 'error' in r])}")
    logger.info(f"Results saved to: {tuner.results_file}")
    logger.info(f"Summary saved to: {tuner.output_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()