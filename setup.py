from setuptools import setup, find_packages

setup(
    name="ckd-lipidomics-advanced",
    version="1.0.0",
    author="Esmael Ahmed",
    author_email="esmael.ahmed@wu.edu.et",
    description="Advanced CKD Lipidomics Prediction with Neural Additive Models",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.10.0",
        "statsmodels>=0.14.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.12.0",
        "shap>=0.42.0",
        "imbalanced-learn>=0.10.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
    ],
)