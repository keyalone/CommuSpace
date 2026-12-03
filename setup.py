from setuptools import setup, find_packages

setup(
        name="CommuSpace", 
        version='1.0.0',
        author="Hui-Sheng Li",
        author_email="lihs@mails.ccnu.edu.cn",
        url='https://github.com/keyalone/CommuSpace',
        description='Communication-space representation of multicellular tissue organization.',
        license='MIT',
        project_urls={
            'Source': 'https://github.com/keyalone/CommuSpace',
            'Issues': 'https://github.com/keyalone/CommuSpace/issues',
        },
        packages=find_packages(),
        include_package_data=True,
        install_requires=[
            # Versions are bounded to the Python 3.10/Scanpy stack used for
            # the manuscript analyses; CUDA-specific Torch wheels remain a
            # user/environment choice.
            'numpy>=1.26,<3',
            'pandas>=2.0,<3',
            'scipy>=1.10,<2',
            'scikit-learn>=1.3,<2',
            'anndata>=0.10,<1',
            'scanpy>=1.9,<2',
            'matplotlib>=3.7,<4',
            'statsmodels>=0.14,<1',
            'joblib>=1.3,<2',
            'tqdm>=4.65,<5',
            'seaborn>=0.13,<1',
            'networkx>=3,<4',
            'torch>=2.0,<3',
            'tensorly>=0.9,<1',
            'kneed>=0.8,<1',
            'python-igraph>=0.11,<1',
            'leidenalg>=0.10,<1',
            'louvain>=0.8,<1',
            ],
        classifiers= [
            "Programming Language :: Python :: 3.10",
            "License :: OSI Approved :: MIT License",
            "Operating System :: OS Independent",
        ],
        python_requires='>=3.10,<3.11',
)
