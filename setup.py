"""WarpWeft-SSL — installable package."""
from setuptools import setup, find_packages

setup(
    name="warpweft",
    version="0.9.0",
    description="Self-supervised fabric anomaly detection via masked-autoencoder reconstruction",
    author="Sameer Manchi",
    python_requires=">=3.9",
    packages=find_packages(exclude=["tests", "notebooks", "scripts"]),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "pillow>=10.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "einops>=0.7.0",
        "matplotlib>=3.7.0",
        "scikit-image>=0.21.0",
        "scikit-learn>=1.3.0",
        "opencv-python>=4.8.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
