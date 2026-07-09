"""
Advanced data preprocessing with novel techniques
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

from config.settings import CONFIG

class LipidomicPreprocessor:
    """
    Advanced preprocessor with multiple imputation and normalization techniques
    """
    
    def __init__(self, config=CONFIG):
        self.config = config
        self.scaler = RobustScaler()  # More robust to outliers
        self.imputer = KNNImputer(n_neighbors=config.data.knn_neighbors)
        self.pca = PCA(n_components=0.95)  # Preserve 95% variance
        self.feature_names = None
        
    def load_data(self, data_path: str, metadata_path: str):
        """Load and validate data"""
        print("📂 Loading data...")
        data = pd.read_csv(data_path, index_col=0)
        metadata = pd.read_csv(metadata_path)
        
        # Validate
        assert len(data) == len(metadata), "Data and metadata mismatch"
        
        print(f"✅ Data loaded: {data.shape}")
        return data, metadata
    
    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Advanced data cleaning with multiple strategies"""
        print("🧹 Cleaning data...")
        df = data.copy()
        
        # 1. Remove features with high missingness
        missing_ratio = df.isnull().mean()
        keep_cols = missing_ratio[missing_ratio < self.config.data.missing_threshold].index
        df = df[keep_cols]
        print(f"   Removed {len(missing_ratio) - len(keep_cols)} features with >{self.config.data.missing_threshold*100}% missing")
        
        # 2. Remove constant features
        constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
        df = df.drop(columns=constant_cols)
        print(f"   Removed {len(constant_cols)} constant features")
        
        # 3. Remove highly correlated features (>0.95)
        corr_matrix = df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        high_corr_cols = [column for column in upper.columns if any(upper[column] > 0.95)]
        df = df.drop(columns=high_corr_cols)
        print(f"   Removed {len(high_corr_cols)} highly correlated features")
        
        self.feature_names = df.columns.tolist()
        print(f"✅ Cleaned data: {df.shape}")
        return df
    
    def impute_missing(self, X: np.ndarray) -> np.ndarray:
        """Multiple imputation strategies"""
        print("🧬 Imputing missing values...")
        
        # KNN imputation
        X_knn = self.imputer.fit_transform(X)
        print(f"   KNN imputation (k={self.config.data.knn_neighbors})")
        
        return X_knn
    
    def transform_features(self, X: np.ndarray) -> np.ndarray:
        """Advanced feature transformation"""
        print("🔄 Transforming features...")
        
        # 1. Log transformation (handle zeros)
        X_log = np.log1p(X)  # log(1+x) handles zeros
        
        # 2. Robust scaling (median and IQR)
        X_scaled = self.scaler.fit_transform(X_log)
        
        # 3. Optional: PCA for dimensionality reduction
        if X_scaled.shape[1] > 100:
            X_pca = self.pca.fit_transform(X_scaled)
            print(f"   PCA reduced dimensions: {X_scaled.shape[1]} → {X_pca.shape[1]}")
            return X_pca
        
        print(f"✅ Transformed features: {X_scaled.shape}")
        return X_scaled
    
    def handle_class_imbalance(self, X: np.ndarray, y: np.ndarray, method: str = 'smote'):
        """Advanced class imbalance handling"""
        print(f"⚖️ Handling class imbalance using {method}...")
        
        if method == 'smote':
            sampler = SMOTE(random_state=self.config.data.random_seed)
        elif method == 'adasyn':
            sampler = ADASYN(random_state=self.config.data.random_seed)
        else:
            return X, y
        
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        print(f"   {X.shape[0]} → {X_resampled.shape[0]} samples")
        print(f"   Class distribution: {np.bincount(y_resampled)}")
        
        return X_resampled, y_resampled
    
    def extract_features(self, data: pd.DataFrame, metadata: pd.DataFrame):
        """Complete preprocessing pipeline"""
        # Clean data
        data_cleaned = self.clean_data(data)
        
        # Extract features and labels
        X = data_cleaned.values
        
        # Extract labels (adjust column name)
        if 'Class' in metadata.columns:
            y = metadata['Class'].values
        elif 'Status' in metadata.columns:
            y = metadata['Status'].values
        else:
            y = metadata.iloc[:, -1].values
        
        # Encode labels
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y = le.fit_transform(y)
        self.class_names = le.classes_
        
        # Impute
        X = self.impute_missing(X)
        
        # Transform
        X = self.transform_features(X)
        
        print(f"✅ Preprocessing complete: {X.shape}")
        return X, y, self.feature_names
    
    def split_data(self, X: np.ndarray, y: np.ndarray):
        """Stratified train-test split"""
        sss = StratifiedShuffleSplit(
            n_splits=1, 
            test_size=self.config.data.test_size,
            random_state=self.config.data.random_seed
        )
        
        for train_idx, test_idx in sss.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
        
        print(f"📊 Split: Train {X_train.shape[0]}, Test {X_test.shape[0]}")
        return X_train, X_test, y_train, y_test