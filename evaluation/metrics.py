"""
Advanced evaluation metrics and statistical testing
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, matthews_corrcoef,
    brier_score_loss, log_loss, classification_report
)
from sklearn.calibration import calibration_curve
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class AdvancedEvaluator:
    """
    Advanced model evaluation with comprehensive metrics
    """
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        self.metrics_history = {}
    
    def compute_all_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_prob: np.ndarray,
        model_name: str = 'Model'
    ) -> Dict[str, float]:
        """
        Compute comprehensive evaluation metrics
        """
        metrics = {}
        
        # Classification metrics
        metrics['Accuracy'] = accuracy_score(y_true, y_pred)
        metrics['Precision'] = precision_score(y_true, y_pred, average='binary')
        metrics['Recall'] = recall_score(y_true, y_pred, average='binary')
        metrics['F1_Score'] = f1_score(y_true, y_pred, average='binary')
        metrics['MCC'] = matthews_corrcoef(y_true, y_pred)
        
        # Probability metrics
        metrics['ROC_AUC'] = roc_auc_score(y_true, y_prob)
        metrics['Brier_Score'] = brier_score_loss(y_true, y_prob)
        metrics['Log_Loss'] = log_loss(y_true, y_prob)
        
        # Additional metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['TP'] = tp
        metrics['TN'] = tn
        metrics['FP'] = fp
        metrics['FN'] = fn
        metrics['Sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['Specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['PPV'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['NPV'] = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        # Youden's J statistic
        metrics['Youden_J'] = metrics['Sensitivity'] + metrics['Specificity'] - 1
        
        self.metrics_history[model_name] = metrics
        
        print(f"\n📊 {model_name} Performance:")
        for key, value in metrics.items():
            if key not in ['TP', 'TN', 'FP', 'FN']:
                print(f"   {key}: {value:.4f}")
        
        return metrics
    
    def plot_roc_curves(
        self, 
        y_true: np.ndarray, 
        y_prob_dict: Dict[str, np.ndarray],
        save_path: Optional[str] = None
    ):
        """Plot ROC curves for multiple models"""
        plt.figure(figsize=(10, 8))
        
        for model_name, y_prob in y_prob_dict.items():
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc = roc_auc_score(y_true, y_prob)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ ROC curves saved to: {save_path}")
        
        plt.show()
    
    def plot_calibration_curves(
        self,
        y_true: np.ndarray,
        y_prob_dict: Dict[str, np.ndarray],
        n_bins: int = 10,
        save_path: Optional[str] = None
    ):
        """Plot calibration curves for multiple models"""
        plt.figure(figsize=(10, 8))
        
        for model_name, y_prob in y_prob_dict.items():
            prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
            plt.plot(prob_pred, prob_true, marker='o', label=model_name, linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=1)
        plt.xlabel('Mean Predicted Probability')
        plt.ylabel('Fraction of Positives')
        plt.title('Calibration Curves')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Calibration curves saved to: {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = 'Confusion Matrix',
        save_path: Optional[str] = None
    ):
        """Plot confusion matrix with annotations"""
        cm = confusion_matrix(y_true, y_pred)
        cm_percent = cm / cm.sum() * 100
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Heatmap with counts and percentages
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names, yticklabels=self.class_names,
                    ax=ax)
        
        # Add percentages
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j + 0.5, i + 0.8, f'({cm_percent[i, j]:.1f}%)',
                        ha='center', va='center', fontsize=9, color='black')
        
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(title)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Confusion matrix saved to: {save_path}")
        
        plt.show()
    
    def plot_performance_radar(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        metrics_to_plot: List[str] = ['Accuracy', 'F1_Score', 'ROC_AUC', 'Precision', 'Recall'],
        save_path: Optional[str] = None
    ):
        """Radar chart for model performance comparison"""
        import matplotlib.pyplot as plt
        import numpy as np
        
        n_metrics = len(metrics_to_plot)
        angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
        angles += angles[:1]  # Close the loop
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        for model_name, metrics in metrics_dict.items():
            values = [metrics.get(m, 0) for m in metrics_to_plot]
            values += values[:1]  # Close the loop
            ax.plot(angles, values, linewidth=2, label=model_name)
            ax.fill(angles, values, alpha=0.1)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics_to_plot)
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
        ax.set_title('Model Performance Comparison')
        ax.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Radar chart saved to: {save_path}")
        
        plt.show()
    
    def compare_models_statistically(
        self,
        model_predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
        metric: str = 'accuracy'
    ) -> pd.DataFrame:
        """
        Statistical comparison of multiple models
        """
        from sklearn.model_selection import StratifiedKFold
        
        results = {}
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for model_name in model_predictions.keys():
            scores = []
            for train_idx, test_idx in skf.split(y_true, y_true):
                y_true_fold = y_true[test_idx]
                y_pred_fold = model_predictions[model_name][test_idx]
                
                if metric == 'accuracy':
                    score = accuracy_score(y_true_fold, y_pred_fold)
                elif metric == 'f1':
                    score = f1_score(y_true_fold, y_pred_fold)
                elif metric == 'auc':
                    # Need probabilities for AUC
                    score = roc_auc_score(y_true_fold, model_predictions[model_name + '_prob'][test_idx])
                else:
                    score = accuracy_score(y_true_fold, y_pred_fold)
                
                scores.append(score)
            
            results[model_name] = scores
        
        # Perform paired t-tests
        comparisons = []
        model_names = list(results.keys())
        for i in range(len(model_names)):
            for j in range(i+1, len(model_names)):
                stat, p_val = ttest_rel(results[model_names[i]], results[model_names[j]])
                comparisons.append({
                    'Model_1': model_names[i],
                    'Model_2': model_names[j],
                    't_statistic': stat,
                    'p_value': p_val,
                    'Significant': p_val < 0.05
                })
        
        df = pd.DataFrame(comparisons)
        print(f"\n📊 Statistical Comparisons ({metric}):")
        print(df)
        
        return df
    
    def generate_report(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """Generate comprehensive evaluation report"""
        df = pd.DataFrame(metrics_dict).T
        df.index.name = 'Model'
        
        # Add ranking for each metric
        for col in df.columns:
            if col not in ['TP', 'TN', 'FP', 'FN'] and df[col].dtype in [float, int]:
                df[f'{col}_Rank'] = df[col].rank(ascending=False, method='min')
        
        print("\n📊 Evaluation Report:")
        print(df)
        
        if save_path:
            df.to_csv(save_path)
            print(f"✅ Report saved to: {save_path}")
        
        return df


class StatisticalValidator:
    """
    Advanced statistical validation
    """
    
    @staticmethod
    def bootstrap_confidence_interval(
        data: np.ndarray,
        metric_func: callable,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95
    ) -> Tuple[float, float, float]:
        """
        Compute bootstrap confidence interval for a metric
        """
        bootstrap_scores = []
        n_samples = len(data)
        
        for _ in range(n_bootstrap):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            bootstrap_scores.append(metric_func(data[indices]))
        
        lower = np.percentile(bootstrap_scores, (1 - confidence_level) / 2 * 100)
        upper = np.percentile(bootstrap_scores, (1 + confidence_level) / 2 * 100)
        mean = np.mean(bootstrap_scores)
        
        return mean, lower, upper
    
    @staticmethod
    def permutation_importance(
        model,
        X: np.ndarray,
        y: np.ndarray,
        metric_func: callable,
        n_permutations: int = 100,
        random_seed: int = 42
    ) -> Dict[str, float]:
        """
        Compute permutation importance for features
        """
        np.random.seed(random_seed)
        
        # Baseline performance
        baseline_score = metric_func(y, model.predict(X))
        
        importance = {}
        n_features = X.shape[1]
        
        for i in range(n_features):
            scores = []
            for _ in range(n_permutations):
                X_permuted = X.copy()
                X_permuted[:, i] = np.random.permutation(X_permuted[:, i])
                score = metric_func(y, model.predict(X_permuted))
                scores.append(score)
            
            mean_score = np.mean(scores)
            importance[i] = baseline_score - mean_score
        
        return importance
    
    @staticmethod
    def fdr_correction(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
        """
        Benjamini-Hochberg FDR correction
        """
        from statsmodels.stats.multitest import fdrcorrection
        return fdrcorrection(p_values, alpha=alpha)[1]
    
    @staticmethod
    def calculate_effect_size(
        group1: np.ndarray,
        group2: np.ndarray,
        method: str = 'cohen_d'
    ) -> float:
        """
        Calculate effect size between two groups
        """
        if method == 'cohen_d':
            n1, n2 = len(group1), len(group2)
            mean1, mean2 = np.mean(group1), np.mean(group2)
            var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
            pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
            return (mean1 - mean2) / pooled_std
        
        elif method == 'hedges_g':
            # Hedges' g is a bias-corrected version of Cohen's d
            d = StatisticalValidator.calculate_effect_size(group1, group2, 'cohen_d')
            n1, n2 = len(group1), len(group2)
            correction = 1 - (3 / (4 * (n1 + n2) - 9))
            return d * correction
        
        else:
            raise ValueError(f"Unknown method: {method}")