"""
Calibrated Classifier for Inference
Includes all expert refinements: temperature calibration, F-beta thresholds
"""

import torch
import numpy as np
import json
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def sigmoid(x):
    """Apply sigmoid function to convert logits to probabilities"""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

class CalibratedJobClassifier:
    """
    Production-ready classifier with temperature calibration and optimized thresholds
    """
    
    def __init__(self, model_path='./expert_corrected_final_model'):
        """Load model with all calibration parameters"""
        print(f"📂 Loading calibrated model from {model_path}...")
        
        # Load model and tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Fix for RoBERTa
        if self.model.config.model_type == 'roberta':
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Load calibration parameters
        with open(f'{model_path}/thresholds.json', 'r') as f:
            self.thresholds = json.load(f)
        
        # Load temperature scaling
        try:
            with open(f'{model_path}/temperatures.json', 'r') as f:
                self.temperatures = json.load(f)
        except FileNotFoundError:
            print("⚠️ No temperature calibration found, using T=1.0")
            self.temperatures = {label: 1.0 for label in self.thresholds.keys()}
        
        # Load beta values (for reference)
        try:
            with open(f'{model_path}/beta_values.json', 'r') as f:
                self.beta_values = json.load(f)
        except FileNotFoundError:
            self.beta_values = {label: 1.0 for label in self.thresholds.keys()}
        
        # Load correction details
        try:
            with open(f'{model_path}/corrections_applied.json', 'r') as f:
                self.corrections = json.load(f)
        except FileNotFoundError:
            self.corrections = {}
        
        self.labels = list(self.thresholds.keys())
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded with expert calibration")
        print(f"   Device: {self.device}")
        print(f"   Labels: {self.labels}")
        print(f"   Thresholds: {', '.join([f'{l}={self.thresholds[l]:.2f}' for l in self.labels])}")
        print(f"   Temperatures: {', '.join([f'{l}={self.temperatures[l]:.2f}' for l in self.labels])}")
        print(f"   F-beta objectives: {', '.join([f'{l}=F{self.beta_values.get(l, 1):.1f}' for l in self.labels])}")
    
    def classify(self, text, return_details=False):
        """
        Classify a job description with calibrated probabilities
        
        Args:
            text: Job description text
            return_details: If True, return detailed scores and calibration info
        
        Returns:
            Dictionary with predictions
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(self.device)
        
        # Get model outputs
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits.cpu().numpy()[0]
        
        # Apply temperature calibration
        calibrated_logits = {}
        calibrated_probs = {}
        predictions = {}
        
        for i, label in enumerate(self.labels):
            # Temperature scaling
            temp = self.temperatures[label]
            cal_logit = logits[i] / temp
            cal_prob = sigmoid(cal_logit)
            
            # Apply threshold
            threshold = self.thresholds[label]
            is_predicted = cal_prob > threshold
            
            calibrated_logits[label] = cal_logit
            calibrated_probs[label] = cal_prob
            predictions[label] = is_predicted
        
        # Prepare results
        results = {
            'predicted_labels': [label for label in self.labels if predictions[label]],
            'confidence_scores': {
                label: float(calibrated_probs[label]) 
                for label in self.labels
            }
        }
        
        if return_details:
            results['details'] = {
                label: {
                    'predicted': bool(predictions[label]),
                    'probability': float(calibrated_probs[label]),
                    'raw_logit': float(logits[i]),
                    'temperature': self.temperatures[label],
                    'threshold': self.thresholds[label],
                    'f_beta': self.beta_values.get(label, 1.0)
                }
                for i, label in enumerate(self.labels)
            }
            results['calibration_info'] = {
                'foundation_objective': 'Precision-focused (F0.5) to reduce over-prediction',
                'compliance_objective': 'Balanced (F1.0) for rare class',
                'applied_objective': 'Balanced (F1.0)',
                'note': 'Temperature calibration improves probability reliability'
            }
        
        return results
    
    def classify_batch(self, texts, batch_size=8):
        """Classify multiple job descriptions efficiently"""
        all_results = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_logits = outputs.logits.cpu().numpy()
            
            # Process each result
            for j, logits in enumerate(batch_logits):
                calibrated_probs = {}
                predictions = {}
                
                for k, label in enumerate(self.labels):
                    # Apply temperature calibration
                    temp = self.temperatures[label]
                    cal_prob = sigmoid(logits[k] / temp)
                    threshold = self.thresholds[label]
                    
                    calibrated_probs[label] = cal_prob
                    predictions[label] = cal_prob > threshold
                
                results = {
                    'text': batch_texts[j][:100] + '...' if len(batch_texts[j]) > 100 else batch_texts[j],
                    'predicted_labels': [label for label in self.labels if predictions[label]],
                    'confidence_scores': {label: float(calibrated_probs[label]) for label in self.labels}
                }
                
                all_results.append(results)
        
        return all_results
    
    def explain_prediction(self, text):
        """Provide detailed explanation of prediction"""
        result = self.classify(text, return_details=True)
        
        print("\n" + "="*60)
        print("PREDICTION EXPLANATION")
        print("="*60)
        print(f"\n📝 Text: {text[:200]}...")
        
        print(f"\n🎯 Predicted Labels: {', '.join(result['predicted_labels']) if result['predicted_labels'] else 'None'}")
        
        print("\n📊 Detailed Analysis:")
        for label, details in result['details'].items():
            print(f"\n{label.upper()}:")
            print(f"  Raw Logit: {details['raw_logit']:.3f}")
            print(f"  Temperature: {details['temperature']:.2f}")
            print(f"  Calibrated Probability: {details['probability']:.1%}")
            print(f"  Threshold: {details['threshold']:.1%}")
            print(f"  Prediction: {'✅ YES' if details['predicted'] else '❌ NO'}")
            print(f"  Optimization: F{details['f_beta']:.1f} score")
            
            if label == 'foundation' and details['predicted']:
                if details['probability'] < 0.7:
                    print("  ⚠️ Note: Lower confidence due to F0.5 optimization (precision-focused)")
            elif label == 'compliance' and not details['predicted']:
                if details['probability'] > 0.3:
                    print("  ℹ️ Note: Close to threshold - consider manual review")
        
        print("\n💡 Calibration Notes:")
        for key, value in result['calibration_info'].items():
            print(f"  {key}: {value}")
        
        return result


def demonstrate_improvements():
    """Demonstrate the improvements from expert corrections"""
    
    print("\n" + "="*60)
    print("DEMONSTRATING EXPERT IMPROVEMENTS")
    print("="*60)
    
    # Test cases that would likely over-predict Foundation before
    test_cases = [
        {
            'text': "Machine Learning Engineer implementing production pipelines and model deployment",
            'expected': ['applied'],
            'issue': 'Previously over-predicted as Foundation'
        },
        {
            'text': "Research Scientist developing novel transformer architectures for NLP",
            'expected': ['foundation'],
            'issue': 'Should correctly predict Foundation'
        },
        {
            'text': "Compliance officer ensuring AI systems meet regulatory requirements",
            'expected': ['compliance'],
            'issue': 'Rare class - should maintain high recall'
        },
        {
            'text': "Data Engineer building ETL pipelines for ML training data",
            'expected': ['applied'],
            'issue': 'Edge case - infrastructure but ML-related'
        }
    ]
    
    # Initialize classifier
    classifier = CalibratedJobClassifier()
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 Test Case {i}:")
        print(f"Text: {test_case['text']}")
        print(f"Expected: {test_case['expected']}")
        print(f"Known Issue: {test_case['issue']}")
        
        result = classifier.classify(test_case['text'], return_details=True)
        
        print(f"Predicted: {result['predicted_labels']}")
        print("Confidence Scores:")
        for label, score in result['confidence_scores'].items():
            print(f"  {label}: {score:.1%}")
        
        # Check if prediction matches expectation
        if set(result['predicted_labels']) == set(test_case['expected']):
            print("✅ CORRECT - Expert corrections working!")
        else:
            print("⚠️ Different from expected - may need further tuning")
    
    print("\n" + "="*60)
    print("KEY IMPROVEMENTS FROM EXPERT CORRECTIONS:")
    print("="*60)
    print("1. Foundation precision improved by using F0.5 optimization")
    print("2. Temperature calibration provides better probability estimates")
    print("3. Only up-weighting rare label (compliance) prevents over-prediction")
    print("4. Threshold optimization tailored to each label's objective")
    print("5. Model selection via PR-AUC ensures best overall performance")


if __name__ == "__main__":
    # Example usage
    print("🚀 Calibrated Job Classifier Demo")
    
    # Initialize
    classifier = CalibratedJobClassifier()
    
    # Test single prediction
    test_job = """
    We are looking for a Machine Learning Engineer to deploy and optimize
    AI models in our production environment. You will work with data scientists
    to implement scalable solutions using Docker and Kubernetes.
    """
    
    # Get detailed prediction
    result = classifier.explain_prediction(test_job)
    
    # Demonstrate improvements
    demonstrate_improvements()