#!/usr/bin/env python
"""Compare all available models and find the best one for breast cancer classification."""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import torch
import torch.nn as nn
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.utils import Config, setup_logger
from src.data import get_dataloaders
from src.models import get_model

logger = setup_logger(__name__)

# All available models to compare
AVAILABLE_MODELS = [
    'resnet18',
    'resnet34', 
    'resnet50',
    'efficientnet_b0',
    'efficientnet_b1',
    'vit_b16',
]


def evaluate_model(model, dataloader, device, criterion):
    """Evaluate a model and return detailed metrics."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Evaluating', leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of cancer class
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
    }


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for images, labels in tqdm(dataloader, desc='Training', leave=False):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def compare_models(config, models_to_test=None, quick_test=False):
    """Compare multiple models and return results."""
    if models_to_test is None:
        models_to_test = AVAILABLE_MODELS
    
    device = config.training.device
    num_epochs = 3 if quick_test else config.training.num_epochs
    
    # Load data
    logger.info("Loading data...")
    dataloaders = get_dataloaders(
        data_dir=config.data.data_dir,
        train_split=config.data.train_split,
        val_split=config.data.val_split,
        batch_size=config.training.batch_size,
        num_workers=config.data.num_workers,
        augment=config.augmentation.enabled,
        image_size=config.data.image_size,
    )
    
    train_loader = dataloaders['train']
    val_loader = dataloaders['val']
    
    results = []
    histories = {}
    
    for model_name in models_to_test:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training model: {model_name}")
        logger.info(f"{'='*60}")
        
        try:
            # Initialize model
            model = get_model(
                model_name=model_name,
                num_classes=config.model.num_classes,
                pretrained=config.model.pretrained,
                dropout_rate=config.model.dropout_rate,
            )
            model = model.to(device)
            
            num_params = sum(p.numel() for p in model.parameters())
            logger.info(f"Model parameters: {num_params:,}")
            
            # Loss and optimizer
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=num_epochs
            )
            
            # Training history
            history = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}
            best_val_acc = 0.0
            
            # Train
            for epoch in range(num_epochs):
                train_loss = train_one_epoch(
                    model, train_loader, criterion, optimizer, device
                )
                metrics = evaluate_model(model, val_loader, device, criterion)
                
                scheduler.step()
                
                history['train_loss'].append(train_loss)
                history['val_loss'].append(metrics['loss'])
                history['val_accuracy'].append(metrics['accuracy'] * 100)
                
                if metrics['accuracy'] > best_val_acc:
                    best_val_acc = metrics['accuracy']
                
                logger.info(
                    f"Epoch {epoch+1}/{num_epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {metrics['loss']:.4f} | "
                    f"Val Acc: {metrics['accuracy']*100:.2f}%"
                )
            
            # Final evaluation
            final_metrics = evaluate_model(model, val_loader, device, criterion)
            
            results.append({
                'model': model_name,
                'parameters': num_params,
                'accuracy': final_metrics['accuracy'] * 100,
                'precision': final_metrics['precision'] * 100,
                'recall': final_metrics['recall'] * 100,
                'f1': final_metrics['f1'] * 100,
                'auc': final_metrics['auc'] * 100,
                'best_accuracy': best_val_acc * 100,
            })
            
            histories[model_name] = history
            
            logger.info(f"✓ {model_name} - Best Accuracy: {best_val_acc*100:.2f}%")
            
            # Save best model
            if best_val_acc == max([r['best_accuracy']/100 for r in results]):
                best_path = Path(config.checkpoint_dir) / "best_model.pt"
                best_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    'model_name': model_name,
                    'model_state_dict': model.state_dict(),
                    'accuracy': best_val_acc,
                }, best_path)
                logger.info(f"✓ Saved as best model: {best_path}")
            
        except Exception as e:
            logger.error(f"Error training {model_name}: {e}")
            continue
    
    return results, histories


def plot_comparison(results, histories, save_path=None):
    """Plot model comparison charts."""
    df = pd.DataFrame(results).sort_values('accuracy', ascending=False)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Accuracy comparison bar chart
    ax1 = axes[0, 0]
    colors = plt.cm.viridis([0.2 + 0.6 * i / len(df) for i in range(len(df))])
    bars = ax1.bar(df['model'], df['accuracy'], color=colors, edgecolor='black')
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Model Accuracy Comparison', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 100)
    ax1.tick_params(axis='x', rotation=45)
    for bar, acc in zip(bars, df['accuracy']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Multi-metric comparison
    ax2 = axes[0, 1]
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = range(len(df))
    width = 0.2
    for i, metric in enumerate(metrics):
        ax2.bar([xi + i*width for xi in x], df[metric], width=width, 
                label=metric.capitalize(), alpha=0.8)
    ax2.set_xticks([xi + width*1.5 for xi in x])
    ax2.set_xticklabels(df['model'], rotation=45, ha='right')
    ax2.set_ylabel('Score (%)')
    ax2.set_title('All Metrics Comparison', fontsize=12, fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.set_ylim(0, 105)
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Training curves for all models
    ax3 = axes[1, 0]
    for model_name, history in histories.items():
        ax3.plot(history['val_accuracy'], label=model_name, linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Validation Accuracy (%)')
    ax3.set_title('Training Progress', fontsize=12, fontweight='bold')
    ax3.legend(loc='lower right')
    ax3.grid(alpha=0.3)
    
    # 4. Parameters vs Accuracy scatter
    ax4 = axes[1, 1]
    sizes = [50 + (p / 1e6) * 10 for p in df['parameters']]
    scatter = ax4.scatter(df['parameters'] / 1e6, df['accuracy'], 
                         s=sizes, c=df['auc'], cmap='RdYlGn', 
                         edgecolors='black', alpha=0.8)
    for i, row in df.iterrows():
        ax4.annotate(row['model'], (row['parameters']/1e6, row['accuracy']),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax4.set_xlabel('Parameters (Millions)')
    ax4.set_ylabel('Accuracy (%)')
    ax4.set_title('Model Efficiency (Size vs Performance)', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax4, label='AUC (%)')
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Saved comparison plot: {save_path}")
    
    plt.show()
    return df


def main():
    parser = argparse.ArgumentParser(description="Compare all models for breast cancer classification")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config file")
    parser.add_argument("--models", nargs='+', default=None, help="Specific models to test")
    parser.add_argument("--quick", action='store_true', help="Quick test with fewer epochs")
    parser.add_argument("--output", type=str, default="logs/model_comparison.json", help="Output JSON file")
    
    args = parser.parse_args()
    
    # Load config
    config = Config.from_yaml(args.config)
    logger.info(f"Config: {args.config}")
    
    # Set seed
    torch.manual_seed(config.training.seed)
    
    # Compare models
    results, histories = compare_models(
        config,
        models_to_test=args.models,
        quick_test=args.quick,
    )
    
    # Create results dataframe
    df = pd.DataFrame(results).sort_values('accuracy', ascending=False)
    
    # Print results
    print("\n" + "="*80)
    print("MODEL COMPARISON RESULTS")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    # Find best model
    best_model = df.iloc[0]
    print(f"\n🏆 BEST MODEL: {best_model['model']}")
    print(f"   Accuracy: {best_model['accuracy']:.2f}%")
    print(f"   Precision: {best_model['precision']:.2f}%")
    print(f"   Recall: {best_model['recall']:.2f}%")
    print(f"   F1-Score: {best_model['f1']:.2f}%")
    print(f"   AUC: {best_model['auc']:.2f}%")
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"✓ Results saved: {output_path}")
    
    # Plot comparison
    plot_path = output_path.parent / "model_comparison.png"
    plot_comparison(results, histories, save_path=plot_path)
    
    return df


if __name__ == "__main__":
    main()
