#!/usr/bin/env python
"""
Advanced CKD Lipidomics Prediction Pipeline
"""

import os
import sys
import warnings
import argparse
import yaml
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import random
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import CONFIG
from data.preprocessor import LipidomicPreprocessor
from models.attention_nam import AttentionNeuralAdditiveModel, AdvancedNAMTrainer
from interpretability.advanced_interpretability import AdvancedInterpreter
from evaluation.advanced_metrics import AdvancedEvaluator, StatisticalValidator
from utils.logger import setup_logger
from utils.reproducibility import set_seed

# Suppress warnings
warnings.filterwarnings('ignore')


def main(config_path: str = None):
    """
    Main execution function with advanced pipeline
    """
    # Initialize
    start_time = datetime.now()
    logger = setup_logger()
    set_seed(CONFIG.data.random_seed)
    
    logger.info("=" * 80)
    logger.info("🧬 ADVANCED CKD LIPIDOMICS PREDICTION PIPELINE")
    logger.info(f"📅 Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    
    # ============================================================
    # 1. DATA LOADING AND PREPROCESSING
    # ============================================================
    logger.info("\n📥 STEP 1: Data Loading and Preprocessing")
    logger.info("-" * 50)
    
    preprocessor = LipidomicPreprocessor()
    
    # Load data
    data, metadata = preprocessor.load_data(
        CONFIG.data.data_path,
        CONFIG.data.metadata_path
    )
    
    # Preprocess
    X, y, feature_names = preprocessor.extract_features(data, metadata)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Handle class imbalance
    if CONFIG.model.use_attention:
        X_train, y_train = preprocessor.handle_class_imbalance(
            X_train, y_train, method='smote'
        )
    
    logger.info(f"✅ Data ready:")
    logger.info(f"   Training: {X_train.shape}")
    logger.info(f"   Testing: {X_test.shape}")
    logger.info(f"   Features: {len(feature_names)}")
    logger.info(f"   Classes: {preprocessor.class_names}")
    
    # ============================================================
    # 2. MODEL TRAINING
    # ============================================================
    logger.info("\n🚀 STEP 2: Model Training")
    logger.info("-" * 50)
    
    # Create model
    model = AttentionNeuralAdditiveModel(
        n_features=X_train.shape[1],
        hidden_layers=CONFIG.model.hidden_layers,
        dropout_rate=CONFIG.model.dropout_rate,
        l2_reg=CONFIG.model.l2_regularization,
        use_attention=CONFIG.model.use_attention,
        attention_heads=CONFIG.model.attention_heads,
        use_skip=CONFIG.model.use_skip_connections
    )
    
    logger.info(f"📊 Model Architecture:")
    logger.info(f"   Features: {X_train.shape[1]}")
    logger.info(f"   Hidden Layers: {CONFIG.model.hidden_layers}")
    logger.info(f"   Attention: {CONFIG.model.use_attention}")
    logger.info(f"   Skip Connections: {CONFIG.model.use_skip_connections}")
    
    # Create trainer
    trainer = AdvancedNAMTrainer(
        model=model,
        learning_rate=CONFIG.model.learning_rate,
        batch_size=CONFIG.model.batch_size,
        epochs=CONFIG.model.epochs,
        use_amp=CONFIG.model.use_amp,
        gradient_clip_norm=CONFIG.model.gradient_clip_norm,
        warmup_epochs=CONFIG.model.warmup_epochs,
        early_stopping_patience=CONFIG.model.early_stopping_patience
    )
    
    # Create dataloaders
    from torch.utils.data import TensorDataset, DataLoader
    
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG.model.batch_size,
        shuffle=True
    )
    
    # Validation split
    val_size = int(0.2 * len(X_train))
    val_indices = np.random.permutation(len(X_train))[:val_size]
    train_indices = np.random.permutation(len(X_train))[val_size:]
    
    X_val = X_train[train_indices]
    y_val = y_train[train_indices]
    X_train_final = X_train[train_indices]
    y_train_final = y_train[train_indices]
    
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG.model.batch_size
    )
    
    # Train
    history = trainer.fit(train_loader, val_loader)
    
    logger.info(f"✅ Training complete")
    
    # ============================================================
    # 3. MODEL EVALUATION
    # ============================================================
    logger.info("\n📊 STEP 3: Model Evaluation")
    logger.info("-" * 50)
    
    evaluator = AdvancedEvaluator(preprocessor.class_names)
    
    # Predict on test set
    y_test_prob = trainer.predict(X_test)
    y_test_pred = (y_test_prob >= 0.5).astype(int)
    
    # Compute metrics
    test_metrics = evaluator.compute_all_metrics(
        y_test, y_test_pred, y_test_prob,
        model_name='AttentionNAM'
    )
    
    # Plot confusion matrix
    evaluator.plot_confusion_matrix(
        y_test, y_test_pred,
        title='Attention NAM - Confusion Matrix',
        save_path='results/figures/confusion_matrix_advanced.png'
    )
    
    # ============================================================
    # 4. INTERPRETABILITY ANALYSIS
    # ============================================================
    logger.info("\n🔍 STEP 4: Interpretability Analysis")
    logger.info("-" * 50)
    
    interpreter = AdvancedInterpreter(
        model=model,
        feature_names=feature_names,
        class_names=preprocessor.class_names
    )
    
    # Compute SHAP values
    shap_values = interpreter.compute_shap_values(X_test)
    interpreter.plot_shap_summary(
        shap_values,
        save_path='results/figures/shap_summary_advanced.png'
    )
    
    # Differential abundance analysis
    diff_df = interpreter.differential_abundance_analysis(
        X_test, y_test, test_type='wilcoxon'
    )
    diff_df.to_csv('results/tables/differential_abundance_advanced.csv', index=False)
    
    # Identify top biomarkers
    top_biomarkers = interpreter.identify_top_biomarkers(
        X_test, y_test, shap_values, diff_df,
        n_top=CONFIG.interpretability.n_top_features
    )
    top_biomarkers.to_csv('results/tables/top_biomarkers_advanced.csv', index=False)
    
    # Plot feature importance
    interpreter.plot_feature_importance(
        top_biomarkers,
        save_path='results/figures/feature_importance_advanced.png'
    )
    
    # ============================================================
    # 5. SUMMARY REPORT
    # ============================================================
    logger.info("\n📋 STEP 5: Summary Report")
    logger.info("-" * 50)
    
    # Save metrics
    df_metrics = pd.DataFrame([test_metrics])
    df_metrics.to_csv('results/tables/test_metrics_advanced.csv', index=False)
    
    # Save results
    results_summary = {
        'Total_Samples': len(X),
        'Training_Samples': len(X_train),
        'Test_Samples': len(X_test),
        'Features': len(feature_names),
        'Classes': list(preprocessor.class_names),
        'Class_Distribution': dict(zip(*np.unique(y, return_counts=True))),
        'Test_Accuracy': test_metrics['Accuracy'],
        'Test_AUC_ROC': test_metrics['ROC_AUC'],
        'Test_F1': test_metrics['F1_Score'],
        'Top_3_Biomarkers': top_biomarkers['Feature'].head(3).tolist()
    }
    
    with open('results/summary.yaml', 'w') as f:
        yaml.dump(results_summary, f)
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("✅ PIPELINE EXECUTION COMPLETE!")
    logger.info("=" * 80)
    
    logger.info(f"\n📊 Performance Summary:")
    logger.info(f"   Accuracy: {test_metrics['Accuracy']:.4f}")
    logger.info(f"   AUC-ROC: {test_metrics['ROC_AUC']:.4f}")
    logger.info(f"   F1-Score: {test_metrics['F1_Score']:.4f}")
    
    logger.info(f"\n🧬 Top Biomarkers:")
    for i, (idx, row) in enumerate(top_biomarkers.head(5).iterrows(), 1):
        logger.info(f"   {i}. {row['Feature']} (d={row['Effect_Size_Cohen_d']:.2f}, q={row['Adjusted_P_Value_q']:.4f})")
    
    elapsed = datetime.now() - start_time
    logger.info(f"\n⏱️  Total execution time: {elapsed}")
    logger.info(f"📁 Results saved to: results/")
    
    return model, history, test_metrics, top_biomarkers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Advanced CKD Lipidomics Pipeline')
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()
    
    if args.debug:
        print("🐛 Debug mode enabled")
        import ipdb
        ipdb.set_trace()
    
    main(args.config)