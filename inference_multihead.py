#!/usr/bin/env python3
"""
Simple Inference Script for Multi-Head Job Classifier

Usage:
    python inference_multihead.py "ML Engineer working on computer vision"
    python inference_multihead.py --file job_descriptions.txt
    python inference_multihead.py --batch input.csv output.csv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class MultiHeadJobClassifier(nn.Module):
    """Multi-head classifier (minimal version for inference)"""
    
    def __init__(self, model_name='roberta-base', num_classes_a=3, dropout=0.2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        
        self.head_a = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes_a)
        )
        
        self.head_b = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, input_ids, attention_mask=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]      # <— CLS
        cls = self.dropout(cls)
        logits_a = self.head_a(cls)
        logits_b = self.head_b(cls)
        return logits_a, logits_b

class JobClassifierInference:
    """Easy-to-use inference wrapper"""
    
    def __init__(self, model_dir='./multihead_job_classifier'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_dir = Path(model_dir)
        
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory {model_dir} not found!")
        
        # Load model
        self._load_model()
        print(f"✅ Model loaded from {model_dir}")
        print(f"   Device: {self.device}")
    
    def _load_model(self):
        """Load model, tokenizer, and configuration"""
        # Load checkpoint
        checkpoint = torch.load(
            self.model_dir / 'model.pt', 
            map_location=self.device
        )
        
        # Initialize model
        self.model = MultiHeadJobClassifier(
            model_name=checkpoint['model_config']['model_name'],
            num_classes_a=checkpoint['model_config']['num_classes_a'],
            dropout=checkpoint['model_config']['dropout']
        )
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        
        # Fix for RoBERTa
        if 'roberta' in checkpoint['model_config']['model_name'].lower():
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Load threshold
        self.compliance_threshold = checkpoint['compliance_threshold']
    
    def predict(self, text):
        """
        Predict labels for a single job description
        
        Returns:
            dict: Predictions with confidence scores
        """
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            logits_a, logits_b = self.model(input_ids, attention_mask)
            
            # Head A: Softmax
            probs_a = F.softmax(logits_a, dim=1)[0]
            pred_a = torch.argmax(probs_a).item()
            
            # Head B: Sigmoid
            prob_b = torch.sigmoid(logits_b)[0, 0].item()
            pred_b = prob_b > self.compliance_threshold
        
        # Format results
        result = {
            'text_preview': text[:100] + '...' if len(text) > 100 else text,
            'is_ai_job': pred_a != 0,
            'labels': {
                'foundation': pred_a == 1,
                'applied': pred_a == 2,
                'compliance': pred_b
            },
            'confidence': {
                'neither': round(probs_a[0].item(), 3),
                'foundation': round(probs_a[1].item(), 3),
                'applied': round(probs_a[2].item(), 3),
                'compliance': round(prob_b, 3)
            },
            'predicted_category': self._get_category_name(pred_a, pred_b)
        }
        
        return result
    
    def _get_category_name(self, pred_a, pred_b):
        parts = []
        if pred_a == 1: parts.append("Foundation AI Research")
        elif pred_a == 2: parts.append("Applied AI/ML")
        elif pred_a == 0: parts.append("Not AI-related")
        if pred_b: parts.append("AI Compliance")
        return " + ".join(parts)
        
    def predict_batch(self, texts):
        """Predict labels for multiple job descriptions"""
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results
    
    def predict_file(self, input_file, output_file=None):
        """
        Process a file with job descriptions
        
        Args:
            input_file: Text file (one job per line) or CSV with 'job_description' column
            output_file: Optional output CSV file
        """
        input_path = Path(input_file)
        
        if input_path.suffix == '.csv':
            # CSV input
            df = pd.read_csv(input_path)
            if 'job_description' not in df.columns:
                raise ValueError("CSV must have 'job_description' column")
            texts = df['job_description'].tolist()
        else:
            # Text file input
            with open(input_path, 'r') as f:
                texts = [line.strip() for line in f if line.strip()]
        
        print(f"Processing {len(texts)} job descriptions...")
        
        # Predict
        results = self.predict_batch(texts)
        
        # Create output dataframe
        output_data = []
        for result in results:
            output_data.append({
                'text': result['text_preview'],
                'prediction': result['predicted_category'],
                'foundation': result['labels']['foundation'],
                'applied': result['labels']['applied'],
                'compliance': result['labels']['compliance'],
                'confidence_foundation': result['confidence']['foundation'],
                'confidence_applied': result['confidence']['applied'],
                'confidence_compliance': result['confidence']['compliance']
            })
        
        output_df = pd.DataFrame(output_data)
        
        # Save if output file specified
        if output_file:
            output_df.to_csv(output_file, index=False)
            print(f"✅ Results saved to {output_file}")
        
        return output_df


def format_result(result):
    """Pretty print a single result"""
    print("\n" + "="*60)
    print(f"📝 Text: {result['text_preview']}")
    print("-"*60)
    
    if not result['is_ai_job']:
        print(f"🏷️  Prediction: {result['predicted_category']}")
        print(f"   Confidence: {result['confidence']['neither']:.1%}")
    else:
        print(f"🏷️  Prediction: {result['predicted_category']}")
        print("\n📊 Label Breakdown:")
        
        labels = result['labels']
        confidence = result['confidence']
        
        # Show active labels
        if labels['foundation']:
            print(f"   ✅ Foundation AI Research ({confidence['foundation']:.1%})")
        if labels['applied']:
            print(f"   ✅ Applied AI/ML ({confidence['applied']:.1%})")
        if labels['compliance']:
            print(f"   ✅ AI Compliance ({confidence['compliance']:.1%})")
        
        # Show confidence for all categories
        print("\n📈 All Confidence Scores:")
        print(f"   Neither:    {confidence['neither']:.1%}")
        print(f"   Foundation: {confidence['foundation']:.1%}")
        print(f"   Applied:    {confidence['applied']:.1%}")
        print(f"   Compliance: {confidence['compliance']:.1%}")


def main():
    parser = argparse.ArgumentParser(
        description='Job Classification Inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single prediction
  python inference_multihead.py "ML Engineer working on computer vision"
  
  # Process text file (one job per line)
  python inference_multihead.py --file jobs.txt
  
  # Process CSV and save results
  python inference_multihead.py --batch input.csv output.csv
  
  # Use different model directory
  python inference_multihead.py --model-dir ./my_model "Senior AI Researcher"
        """
    )
    
    parser.add_argument('text', nargs='?', help='Job description text to classify')
    parser.add_argument('--file', help='Input file (text or CSV)')
    parser.add_argument('--batch', nargs=2, metavar=('INPUT', 'OUTPUT'),
                        help='Batch process CSV file')
    parser.add_argument('--model-dir', default='./multihead_job_classifier',
                        help='Model directory')
    parser.add_argument('--json', action='store_true',
                        help='Output as JSON')
    
    args = parser.parse_args()
    
    # Initialize classifier
    try:
        classifier = JobClassifierInference(args.model_dir)
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please train the model first using: python train_multihead_classifier.py")
        sys.exit(1)
    
    # Process based on input type
    if args.batch:
        # Batch processing
        input_file, output_file = args.batch
        df = classifier.predict_file(input_file, output_file)
        print(f"\n📊 Summary:")
        print(df['prediction'].value_counts())
    
    elif args.file:
        # File processing
        df = classifier.predict_file(args.file)
        print("\n📊 Results:")
        print(df[['text', 'prediction']])
        print(f"\n📈 Summary:")
        print(df['prediction'].value_counts())
    
    elif args.text:
        # Single text prediction
        result = classifier.predict(args.text)
        
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            format_result(result)
    
    else:
        # Interactive mode
        print("\n🤖 Interactive Job Classifier")
        print("Type 'quit' to exit\n")
        
        while True:
            try:
                text = input("Enter job description: ").strip()
                if text.lower() in ['quit', 'exit', 'q']:
                    break
                if text:
                    result = classifier.predict(text)
                    format_result(result)
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break


if __name__ == '__main__':
    main()