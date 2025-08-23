"""
Hyperparameter Tuning Framework for Multi-Label Job Classification
Designed to improve F1 scores for Foundation and Applied labels
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
import itertools
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EvalPrediction,
    set_seed
)
from sklearn.metrics import f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment"""
    name: str
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.2
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    num_epochs: int = 10
    weight_decay: float = 0.01
    dropout_rate: float = 0.1
    max_length: int = 512
    class_weights: Dict[str, float] = None
    focal_loss_gamma: float = 0.0
    label_smoothing: float = 0.0
    frozen_layers: int = 0
    lr_scheduler_type: str = 'linear'
    early_stopping_patience: int = 5
    seed: int = 42


class FocalLossWithLogits(nn.Module):
    """Focal Loss for handling class imbalance"""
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


class LabelSmoothingBCEWithLogits(nn.Module):
    """BCE Loss with label smoothing for regularization"""
    def __init__(self, smoothing=0.1, pos_weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.pos_weight = pos_weight
        
    def forward(self, logits, targets):
        targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )


class ImprovedTrainer(Trainer):
    """Custom trainer with advanced loss functions and techniques"""
    
    def __init__(self, config: ExperimentConfig, pos_weight_tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        self.pos_weight_tensor = pos_weight_tensor
        
        # Select loss function based on config
        if config.focal_loss_gamma > 0:
            self.loss_fct = FocalLossWithLogits(
                gamma=config.focal_loss_gamma,
                pos_weight=pos_weight_tensor
            )
        elif config.label_smoothing > 0:
            self.loss_fct = LabelSmoothingBCEWithLogits(
                smoothing=config.label_smoothing,
                pos_weight=pos_weight_tensor
            )
        else:
            self.loss_fct = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get('logits')
        loss = self.loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


class HyperparameterTuner:
    """Main tuning orchestrator"""
    
    def __init__(self, 
                 tokenized_dataset,
                 label_columns: List[str],
                 base_model_name: str = 'roberta-base',
                 device: str = 'cuda',
                 output_dir: str = './tuning_results'):
        
        self.tokenized_dataset = tokenized_dataset
        self.label_columns = label_columns
        self.base_model_name = base_model_name
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = []
        
    def create_model_with_dropout(self, config: ExperimentConfig):
        """Create model with custom dropout in classifier head"""
        model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_name,
            num_labels=len(self.label_columns),
            problem_type="multi_label_classification",
            hidden_dropout_prob=config.dropout_rate,
            attention_probs_dropout_prob=config.dropout_rate
        )
        
        # Freeze layers if specified
        if config.frozen_layers > 0:
            if 'roberta' in self.base_model_name:
                for layer_idx in range(config.frozen_layers):
                    for param in model.roberta.encoder.layer[layer_idx].parameters():
                        param.requires_grad = False
        
        return model.to(self.device)
    
    def compute_metrics_detailed(self, eval_pred: EvalPrediction) -> Dict:
        """Enhanced metrics computation focusing on per-label F1"""
        predictions = eval_pred.predictions
        labels = eval_pred.label_ids
        
        # Convert to binary predictions
        probabilities = 1 / (1 + np.exp(-predictions))  # sigmoid
        binary_predictions = (probabilities > 0.5).astype(int)
        
        metrics = {}
        
        # Per-label metrics
        for i, label in enumerate(self.label_columns):
            precision = precision_score(labels[:, i], binary_predictions[:, i], zero_division=0)
            recall = recall_score(labels[:, i], binary_predictions[:, i], zero_division=0)
            f1 = f1_score(labels[:, i], binary_predictions[:, i], zero_division=0)
            
            metrics[f'{label}_precision'] = precision
            metrics[f'{label}_recall'] = recall
            metrics[f'{label}_f1'] = f1
        
        # Focus metrics for optimization
        metrics['foundation_applied_avg_f1'] = (
            metrics['foundation_f1'] + metrics['applied_f1']
        ) / 2
        
        metrics['avg_f1'] = np.mean([metrics[f'{label}_f1'] for label in self.label_columns])
        
        return metrics
    
    def run_experiment(self, config: ExperimentConfig) -> Dict:
        """Run a single experiment with given configuration"""
        print(f"\n{'='*60}")
        print(f"Running Experiment: {config.name}")
        print(f"{'='*60}")
        
        # Set seed for reproducibility
        set_seed(config.seed)
        
        # Create model
        model = self.create_model_with_dropout(config)
        
        # Calculate class weights
        if config.class_weights:
            pos_weight_tensor = torch.tensor(
                [config.class_weights.get(label, 1.0) for label in self.label_columns],
                dtype=torch.float32
            ).to(self.device)
        else:
            # Use default balanced weights
            pos_weight_tensor = torch.tensor([2.1, 5.55, 1.59], dtype=torch.float32).to(self.device)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir / config.name),
            num_train_epochs=config.num_epochs,
            per_device_train_batch_size=config.batch_size,
            per_device_eval_batch_size=config.batch_size * 2,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            warmup_ratio=config.warmup_ratio,
            weight_decay=config.weight_decay,
            logging_dir=str(self.output_dir / 'logs'),
            logging_steps=10,
            eval_strategy='steps',
            eval_steps=20,
            save_strategy='steps',
            save_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model='foundation_applied_avg_f1',  # Focus on target labels
            greater_is_better=True,
            seed=config.seed,
            fp16=self.device.type == 'cuda',
            lr_scheduler_type=config.lr_scheduler_type,
            save_total_limit=2,
            report_to='none'
        )
        
        # Create trainer
        trainer = ImprovedTrainer(
            config=config,
            pos_weight_tensor=pos_weight_tensor,
            model=model,
            args=training_args,
            train_dataset=self.tokenized_dataset['train'],
            eval_dataset=self.tokenized_dataset['validation'],
            compute_metrics=self.compute_metrics_detailed,
        )
        
        # Train
        train_result = trainer.train()
        
        # Evaluate on validation set
        eval_results = trainer.evaluate()
        
        # Store results
        result = {
            'config': config.__dict__,
            'train_loss': train_result.training_loss,
            'eval_metrics': eval_results,
            'foundation_f1': eval_results.get('eval_foundation_f1', 0),
            'applied_f1': eval_results.get('eval_applied_f1', 0),
            'compliance_f1': eval_results.get('eval_compliance_f1', 0),
            'avg_f1': eval_results.get('eval_avg_f1', 0),
            'target_avg_f1': eval_results.get('eval_foundation_applied_avg_f1', 0)
        }
        
        self.results.append(result)
        
        # Save results
        self.save_results()
        
        # Clean up to free memory
        del model
        del trainer
        torch.cuda.empty_cache()
        
        return result
    
    def run_grid_search(self, param_grid: Dict[str, List]) -> List[Dict]:
        """Run grid search over parameter combinations"""
        # Generate all combinations
        keys = param_grid.keys()
        values = param_grid.values()
        
        experiments = []
        for i, combination in enumerate(itertools.product(*values)):
            params = dict(zip(keys, combination))
            config = ExperimentConfig(
                name=f"experiment_{i:03d}",
                **params
            )
            result = self.run_experiment(config)
            experiments.append(result)
            
            # Print summary
            print(f"\nResults for {config.name}:")
            print(f"  Foundation F1: {result['foundation_f1']:.3f}")
            print(f"  Applied F1: {result['applied_f1']:.3f}")
            print(f"  Target Avg F1: {result['target_avg_f1']:.3f}")
        
        return experiments
    
    def save_results(self):
        """Save all results to JSON"""
        with open(self.output_dir / 'tuning_results.json', 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
    
    def get_best_config(self) -> Dict:
        """Find the best configuration based on target metrics"""
        if not self.results:
            return None
        
        best_result = max(self.results, key=lambda x: x['target_avg_f1'])
        return best_result


# Quick start function for Phase 1 experiments
def run_phase1_experiments(tokenized_dataset, label_columns):
    """Phase 1: Learning rate and warmup tuning"""
    
    tuner = HyperparameterTuner(
        tokenized_dataset=tokenized_dataset,
        label_columns=label_columns
    )
    
    # Define parameter grid for Phase 1
    param_grid = {
        'learning_rate': [1e-5, 2e-5, 3e-5],
        'warmup_ratio': [0.1, 0.2, 0.3],
        'num_epochs': [10, 15]  # Try longer training too
    }
    
    results = tuner.run_grid_search(param_grid)
    
    # Find best configuration
    best = tuner.get_best_config()
    print("\n" + "="*60)
    print("BEST CONFIGURATION FROM PHASE 1")
    print("="*60)
    print(f"Config: {best['config']}")
    print(f"Foundation F1: {best['foundation_f1']:.3f}")
    print(f"Applied F1: {best['applied_f1']:.3f}")
    print(f"Average of both: {best['target_avg_f1']:.3f}")
    
    return tuner, best


# Advanced experiment for custom class weights
def run_custom_weights_experiment(tokenized_dataset, label_columns):
    """Experiment with custom class weights to improve precision"""
    
    tuner = HyperparameterTuner(
        tokenized_dataset=tokenized_dataset,
        label_columns=label_columns
    )
    
    # Custom weight configurations
    # Lower weights to reduce over-prediction (improve precision)
    weight_configs = [
        {'foundation': 1.5, 'compliance': 5.5, 'applied': 1.2},  # Reduce foundation & applied
        {'foundation': 1.8, 'compliance': 5.5, 'applied': 1.4},  # Moderate reduction
        {'foundation': 2.1, 'compliance': 5.5, 'applied': 1.6},  # Original weights
        {'foundation': 2.5, 'compliance': 5.5, 'applied': 1.8},  # Increase weights
    ]
    
    results = []
    for i, weights in enumerate(weight_configs):
        config = ExperimentConfig(
            name=f"custom_weights_{i}",
            class_weights=weights,
            learning_rate=2e-5,  # Use best from Phase 1
            warmup_ratio=0.2,
            num_epochs=15
        )
        result = tuner.run_experiment(config)
        results.append(result)
    
    return tuner, results