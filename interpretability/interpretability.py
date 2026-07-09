"""
Advanced model interpretability with multiple XAI techniques
"""

import numpy as np
import pandas as pd
import torch
import shap
import lime
import lime.lime_tabular
from captum.attr import IntegratedGradients, LayerAttribution, NoiseTunnel
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import mannwhitneyu, spearmanr, kruskal
from statsmodels.stats.multitest import fdrcorrection
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class AdvancedInterpreter:
    """
    Comprehensive model interpretability with multiple XAI methods
    """
    
    def __init__(
        self,
        model,
        feature_names: List[str],
        class_names: List[str],
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.device = device
        self.model.to(device)
    
    def compute_shap_values(self, X: np.ndarray, n_samples: int = 100):
        """
        Compute SHAP values for global interpretability
        """
        print("🔍 Computing SHAP values...")
        
        def model_predict(x):
            x_tensor = torch.tensor(x, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                pred = self.model(x_tensor)
            return pred.cpu().numpy().flatten()
        
        # Create explainer
        explainer = shap.Explainer(
            model_predict, 
            X, 
            feature_names=self.feature_names,
            algorithm="permutation"
        )
        
        shap_values = explainer(X[:n_samples])
        
        print(f"✅ SHAP values computed: {shap_values.values.shape}")
        return shap_values
    
    def compute_lime_values(self, X: np.ndarray, y: np.ndarray, n_samples: int = 1000):
        """
        Compute LIME values for local interpretability
        """
        print("🔍 Computing LIME values...")
        
        def model_predict(x):
            x_tensor = torch.tensor(x, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                pred = self.model(x_tensor)
            return pred.cpu().numpy()
        
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode='classification'
        )
        
        lime_explanations = []
        for i in range(min(n_samples, len(X))):
            exp = explainer.explain_instance(
                X[i],
                model_predict,
                num_features=10
            )
            lime_explanations.append(exp)
        
        print(f"✅ LIME explanations computed for {len(lime_explanations)} samples")
        return lime_explanations
    
    def compute_integrated_gradients(self, X: np.ndarray, n_steps: int = 50):
        """
        Compute Integrated Gradients for feature attribution
        """
        print("🔍 Computing Integrated Gradients...")
        
        ig = IntegratedGradients(self.model)
        
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        baselines = torch.zeros_like(X_tensor)
        
        attributions = ig.attribute(
            X_tensor,
            baselines=baselines,
            n_steps=n_steps,
            internal_batch_size=min(32, len(X))
        )
        
        attributions = attributions.cpu().numpy()
        print(f"✅ Integrated Gradients computed: {attributions.shape}")
        return attributions
    
    def differential_abundance_analysis(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        test_type: str = 'wilcoxon'
    ) -> pd.DataFrame:
        """
        Comprehensive differential abundance analysis
        """
        print("🔍 Performing differential abundance analysis...")
        
        X_class0 = X[y == 0]
        X_class1 = X[y == 1]
        
        results = []
        
        for i, name in enumerate(self.feature_names):
            if test_type == 'wilcoxon':
                stat, p_val = mannwhitneyu(X_class1[:, i], X_class0[:, i], alternative='two-sided')
            elif test_type == 'kruskal':
                stat, p_val = kruskal(X_class1[:, i], X_class0[:, i])
            else:
                from scipy import stats
                stat, p_val = stats.ttest_ind(X_class1[:, i], X_class0[:, i])
            
            # Effect size (Cohen's d)
            pooled_std = np.sqrt((np.var(X_class1[:, i]) + np.var(X_class0[:, i])) / 2)
            effect_size = (np.mean(X_class1[:, i]) - np.mean(X_class0[:, i])) / pooled_std
            
            # Fold change
            fold_change = np.exp(np.mean(X_class1[:, i]) - np.mean(X_class0[:, i]))
            
            results.append({
                'Feature': name,
                'Mean_Class0': np.mean(X_class0[:, i]),
                'Mean_Class1': np.mean(X_class1[:, i]),
                'Std_Class0': np.std(X_class0[:, i]),
                'Std_Class1': np.std(X_class1[:, i]),
                'Effect_Size_Cohen_d': effect_size,
                'Fold_Change': fold_change,
                'Statistic': stat,
                'P_Value': p_val
            })
        
        df = pd.DataFrame(results)
        
        # FDR correction
        _, df['Adjusted_P_Value_q'] = fdrcorrection(df['P_Value'].values, alpha=0.05)
        
        # Significance
        df['Significant'] = df['Adjusted_P_Value_q'] < 0.05
        df['Direction'] = df['Effect_Size_Cohen_d'].apply(
            lambda x: '↑ Progressors' if x > 0 else '↓ Progressors'
        )
        
        df = df.sort_values('Adjusted_P_Value_q')
        
        print(f"✅ Differential analysis complete")
        print(f"   Significant features (q < 0.05): {df['Significant'].sum()}")
        
        return df
    
    def pathway_enrichment_analysis(self, top_features: pd.DataFrame) -> dict:
        """
        Perform pathway enrichment analysis for identified biomarkers
        """
        print("🔍 Performing pathway enrichment analysis...")
        
        # This is a simplified version
        # In production, use MetaboAnalyst API or KEGG REST API
        
        pathways = {
            'Sphingolipid Metabolism': ['Cer(d18:1/24:1)', 'Cer(d18:1/16:0)', 'SM(d18:1/16:0)'],
            'Glycerophospholipid Metabolism': ['PE(38:4)', 'PC(36:1)', 'LPC(18:2)', 'PC(38:6)'],
            'Ceramide Signaling': ['Cer(d18:1/24:1)', 'Cer(d18:1/16:0)'],
        }
        
        # Map features to pathways
        feature_set = set(top_features['Feature'].values)
        pathway_results = {}
        
        for pathway, lipids in pathways.items():
            matched = [l for l in lipids if l in feature_set]
            pathway_results[pathway] = {
                'matched_lipids': matched,
                'n_matched': len(matched),
                'n_total': len(lipids),
                'coverage': len(matched) / len(lipids)
            }
        
        # Enrichment p-value (hypergeometric test)
        # Simplified: using binomial approximation
        from scipy.stats import binom_test
        
        total_features = len(self.feature_names)
        for pathway, result in pathway_results.items():
            n_lipids = len(pathways[pathway])
            n_matched = result['n_matched']
            p = n_lipids / total_features
            p_val = binom_test(n_matched, n_lipids, p, alternative='greater')
            result['enrichment_p'] = p_val
        
        print(f"✅ Pathway analysis complete")
        return pathway_results
    
    def compute_feature_correlations(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        clinical_metadata: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Compute correlations between features and clinical outcomes
        """
        print("🔍 Computing feature correlations...")
        
        results = []
        for i, name in enumerate(self.feature_names):
            # Spearman correlation with progression status
            rho, p_val = spearmanr(X[:, i], y)
            results.append({
                'Feature': name,
                'Spearman_Rho': rho,
                'P_Value': p_val
            })
        
        df = pd.DataFrame(results)
        _, df['Adjusted_P_Value'] = fdrcorrection(df['P_Value'].values, alpha=0.05)
        
        # Add clinical correlations if available
        if clinical_metadata is not None:
            for col in clinical_metadata.columns:
                if col != 'Class' and pd.api.types.is_numeric_dtype(clinical_metadata[col]):
                    for i, name in enumerate(self.feature_names):
                        rho, p_val = spearmanr(X[:, i], clinical_metadata[col].values)
                        df[f'Corr_{col}'] = rho
                        df[f'P_{col}'] = p_val
        
        print(f"✅ Feature correlations complete")
        return df
    
    def identify_top_biomarkers(
        self,
        X: np.ndarray,
        y: np.ndarray,
        shap_values,
        diff_df: pd.DataFrame,
        n_top: int = 15
    ) -> pd.DataFrame:
        """
        Identify top biomarkers using multiple criteria
        """
        print("🔍 Identifying top biomarkers...")
        
        # Extract SHAP importance
        importance = np.abs(shap_values.values).mean(axis=0)
        
        # Create summary DataFrame
        df = pd.DataFrame({
            'Feature': self.feature_names,
            'SHAP_Importance': importance,
            'SHAP_Rank': np.argsort(-importance) + 1
        })
        
        # Merge with differential analysis
        df = df.merge(diff_df[['Feature', 'Effect_Size_Cohen_d', 'Adjusted_P_Value_q', 'Direction']], 
                      on='Feature', how='left')
        
        # Normalize scores
        df['SHAP_Normalized'] = (df['SHAP_Importance'] - df['SHAP_Importance'].min()) / \
                                 (df['SHAP_Importance'].max() - df['SHAP_Importance'].min())
        
        df['Effect_Normalized'] = (df['Effect_Size_Cohen_d'].abs() - df['Effect_Size_Cohen_d'].abs().min()) / \
                                   (df['Effect_Size_Cohen_d'].abs().max() - df['Effect_Size_Cohen_d'].abs().min())
        
        # Combined score (weighted average)
        df['Combined_Score'] = 0.6 * df['SHAP_Normalized'] + 0.4 * df['Effect_Normalized']
        
        # Significance flag
        df['Significant'] = df['Adjusted_P_Value_q'] < 0.05
        
        # Sort by combined score
        df = df.sort_values('Combined_Score', ascending=False)
        
        top_features = df.head(n_top)
        
        print(f"✅ Top {n_top} biomarkers identified")
        print(top_features[['Feature', 'SHAP_Importance', 'Effect_Size_Cohen_d', 'Adjusted_P_Value_q']])
        
        return top_features
    
    def plot_shap_summary(self, shap_values, save_path: Optional[str] = None):
        """Generate SHAP summary plot"""
        plt.figure(figsize=(12, 10))
        shap.summary_plot(shap_values, feature_names=self.feature_names, show=False)
        plt.title('SHAP Feature Importance Summary')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ SHAP summary saved to: {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, top_features: pd.DataFrame, save_path: Optional[str] = None):
        """Plot feature importance with effect sizes"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 8))
        
        # Plot 1: SHAP Importance
        features = top_features['Feature'].values[::-1]
        importance = top_features['SHAP_Importance'].values[::-1]
        axes[0].barh(features, importance, color='steelblue')
        axes[0].set_xlabel('SHAP Importance')
        axes[0].set_title('SHAP Importance')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Effect Size
        effect = top_features['Effect_Size_Cohen_d'].values[::-1]
        colors = ['green' if x > 0 else 'red' for x in effect]
        axes[1].barh(features, effect, color=colors)
        axes[1].axvline(0, color='black', linestyle='-', linewidth=0.5)
        axes[1].set_xlabel('Effect Size (Cohen\'s d)')
        axes[1].set_title('Effect Size')
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Combined Score
        score = top_features['Combined_Score'].values[::-1]
        axes[2].barh(features, score, color='purple')
        axes[2].set_xlabel('Combined Score')
        axes[2].set_title('Combined Biomarker Score')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Feature importance saved to: {save_path}")
        
        plt.show()
    
    def plot_effect_curves(
        self, 
        curves: dict, 
        top_features: Optional[List[str]] = None, 
        n_features: int = 6,
        save_path: Optional[str] = None
    ):
        """Plot NAM effect curves for top features"""
        if top_features is None:
            # Select features with highest variance
            variances = {}
            for name, (x_vals, y_vals) in curves.items():
                variances[name] = np.var(y_vals)
            top_features = sorted(variances, key=variances.get, reverse=True)[:n_features]
        
        n = min(len(top_features), 6)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for ax, name in zip(axes[:n], top_features[:n]):
            if name in curves:
                x_vals, y_vals = curves[name]
                ax.plot(x_vals, y_vals, 'b-', linewidth=2, label='NAM Effect')
                ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
                
                # Add confidence interval
                ci = np.std(y_vals) * 1.96 / np.sqrt(len(y_vals))
                ax.fill_between(x_vals, y_vals - ci, y_vals + ci, alpha=0.2, color='blue')
                
                ax.set_xlabel('Normalized Intensity')
                ax.set_ylabel('Contribution to Prediction')
                ax.set_title(name)
                ax.grid(True, alpha=0.3)
                ax.legend()
        
        # Hide unused subplots
        for i in range(n, 6):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Effect curves saved to: {save_path}")
        
        plt.show()