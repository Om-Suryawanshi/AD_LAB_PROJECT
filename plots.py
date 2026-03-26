import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from metrics import precision_recall_f1_support, confusion_matrix as get_confusion_matrix

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# ============================================================================
# 1. CONFUSION MATRIX HEATMAP
# ============================================================================
def plot_confusion_matrix(y_true, y_pred, model_name="Model"):
    """Plot confusion matrix as heatmap"""
    cm, labels = get_confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels, cbar_kws={'label': 'Count'})
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.show()


# ============================================================================
# 2. PRECISION, RECALL, F1-SCORE COMPARISON (PER CLASS)
# ============================================================================
def plot_per_class_metrics(y_true, y_pred, model_name="Model"):
    """Plot per-class precision, recall, and F1-score as grouped bar chart"""
    stats = precision_recall_f1_support(y_true, y_pred)
    labels = stats['labels']
    
    precision_vals = [stats['per_class'][l]['precision'] for l in labels]
    recall_vals = [stats['per_class'][l]['recall'] for l in labels]
    f1_vals = [stats['per_class'][l]['f1'] for l in labels]
    
    x = np.arange(len(labels))
    width = 0.25
    
    plt.figure(figsize=(12, 6))
    plt.bar(x - width, precision_vals, width, label='Precision', alpha=0.8)
    plt.bar(x, recall_vals, width, label='Recall', alpha=0.8)
    plt.bar(x + width, f1_vals, width, label='F1-Score', alpha=0.8)
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title(f'Per-Class Metrics - {model_name}', fontsize=14, fontweight='bold')
    plt.xticks(x, labels)
    plt.legend()
    plt.ylim([0, 1.1])
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================================
# 3. MACRO vs MICRO vs WEIGHTED AVERAGES
# ============================================================================
def plot_average_metrics(y_true, y_pred, model_name="Model"):
    """Compare different averaging methods for precision, recall, F1"""
    stats = precision_recall_f1_support(y_true, y_pred)
    
    avg_types = ['micro', 'macro', 'weighted']
    metrics = ['precision', 'recall', 'f1']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for idx, metric in enumerate(metrics):
        values = [stats[avg_type][metric] for avg_type in avg_types]
        axes[idx].bar(avg_types, values, color=colors, alpha=0.7, edgecolor='black')
        axes[idx].set_ylabel('Score', fontsize=11)
        axes[idx].set_title(f'{metric.capitalize()}', fontsize=12, fontweight='bold')
        axes[idx].set_ylim([0, 1.1])
        axes[idx].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for i, v in enumerate(values):
            axes[idx].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=10)
    
    fig.suptitle(f'Average Metrics Comparison - {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# ============================================================================
# 4. ACCURACY COMPARISON ACROSS MODELS
# ============================================================================
def plot_model_accuracy_comparison(model_results):
    """
    Plot accuracy comparison across multiple models
    model_results: dict with structure {model_name: {'train': acc, 'test': acc}}
    """
    model_names = list(model_results.keys())
    train_accs = [model_results[m]['train'] for m in model_names]
    test_accs = [model_results[m]['test'] for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    bars1 = plt.bar(x - width/2, train_accs, width, label='Train Accuracy', alpha=0.8)
    bars2 = plt.bar(x + width/2, test_accs, width, label='Test Accuracy', alpha=0.8)
    
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x, model_names, rotation=15)
    plt.legend()
    plt.ylim([0, 1.1])
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()


# ============================================================================
# 5. CLASS DISTRIBUTION PLOT
# ============================================================================
def plot_class_distribution(y_train, y_test):
    """Plot class distribution in train and test sets"""
    from collections import Counter
    
    train_counts = Counter(y_train)
    test_counts = Counter(y_test)
    
    classes = sorted(set(y_train) | set(y_test))
    train_vals = [train_counts.get(c, 0) for c in classes]
    test_vals = [test_counts.get(c, 0) for c in classes]
    
    x = np.arange(len(classes))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, train_vals, width, label='Train', alpha=0.8)
    plt.bar(x + width/2, test_vals, width, label='Test', alpha=0.8)
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title('Class Distribution', fontsize=14, fontweight='bold')
    plt.xticks(x, classes)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================================
# 6. SUPPORT (SAMPLES PER CLASS)
# ============================================================================
def plot_support_per_class(y_true, y_pred, model_name="Model"):
    """Plot number of samples per class (support)"""
    stats = precision_recall_f1_support(y_true, y_pred)
    labels = stats['labels']
    support_vals = [stats['per_class'][l]['support'] for l in labels]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, support_vals, color='steelblue', alpha=0.7, edgecolor='black')
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Support (Number of Samples)', fontsize=12)
    plt.title(f'Support per Class - {model_name}', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.show()


# ============================================================================
# 7. TRUE POSITIVES, FALSE POSITIVES, FALSE NEGATIVES
# ============================================================================
def plot_error_analysis(y_true, y_pred, model_name="Model"):
    """Plot TP, FP, FN for each class"""
    stats = precision_recall_f1_support(y_true, y_pred)
    labels = stats['labels']
    
    tp_vals = [stats['per_class'][l]['tp'] for l in labels]
    fp_vals = [stats['per_class'][l]['fp'] for l in labels]
    fn_vals = [stats['per_class'][l]['fn'] for l in labels]
    
    x = np.arange(len(labels))
    width = 0.25
    
    plt.figure(figsize=(12, 6))
    plt.bar(x - width, tp_vals, width, label='True Positives', alpha=0.8)
    plt.bar(x, fp_vals, width, label='False Positives', alpha=0.8)
    plt.bar(x + width, fn_vals, width, label='False Negatives', alpha=0.8)
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title(f'Error Analysis by Class - {model_name}', fontsize=14, fontweight='bold')
    plt.xticks(x, labels)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================================
# 8. OVERALL METRICS SUMMARY (Accuracy + Balanced Accuracy)
# ============================================================================
def plot_overall_metrics(y_true, y_pred, model_name="Model"):
    """Plot overall accuracy and balanced accuracy"""
    from metrics import balanced_accuracy, accuracy
    
    acc = accuracy(y_true, y_pred)
    bal_acc = balanced_accuracy(y_true, y_pred)
    
    metrics = ['Accuracy', 'Balanced Accuracy']
    values = [acc, bal_acc]
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(metrics, values, color=['#2ecc71', '#3498db'], alpha=0.7, edgecolor='black', linewidth=2)
    
    plt.ylabel('Score', fontsize=12)
    plt.title(f'Overall Metrics - {model_name}', fontsize=14, fontweight='bold')
    plt.ylim([0, 1.1])
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

