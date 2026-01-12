from setuptools import setup, find_packages

setup(
    name='surya-flare-forecasting',
    version='1.0.0',
    description='Solar flare forecasting with SuryaBench dataset',
    author='Solar Physics Research Team',
    packages=find_packages(),
    install_requires=[
        'torch>=2.0.0',
        'torchvision>=0.15.0',
        'numpy>=1.24.0',
        'pandas>=2.0.0',
        'scipy>=1.11.0',
        'scikit-learn>=1.3.0',
        'opencv-python>=4.8.0',
        'netCDF4>=1.6.0',
        'xarray>=2023.9.0',
        'pyyaml>=6.0',
        'tqdm>=4.66.0',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'tensorboard>=2.13.0',
        'boto3>=1.28.0',
    ],
    python_requires='>=3.8',
)
