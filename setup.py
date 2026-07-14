from setuptools import setup, find_packages

setup(
    name="aether-nn",
    version="0.1.0",
    description="Aether: A Post-Transformer Neural Architecture",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Aether Research",
    url="https://github.com/aether-nn/aether",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
    ],
    extras_require={
        "dev": ["pytest", "black", "isort"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
