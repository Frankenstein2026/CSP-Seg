from setuptools import find_packages, setup


setup(
    name="csp-seg",
    version="1.0.0",
    description="CTU-enhanced histopathology segmentation",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.7",
    install_requires=[
        "batchgenerators==0.25",
        "dicom2nifti==2.4.8",
        "MedPy==0.4.0",
        "matplotlib==3.5.3",
        "nibabel==4.0.2",
        "numpy==1.21.6",
        "Pillow==9.5.0",
        "pandas==1.3.5",
        "requests==2.31.0",
        "scikit-image==0.19.3",
        "scikit-learn==1.0.2",
        "scipy==1.7.3",
        "SimpleITK==2.2.1",
        "tifffile==2021.11.2",
        "timm==0.9.8",
        "torch==1.13.1",
        "torchvision==0.14.1",
        "tqdm==4.65.0",
    ],
    entry_points={
        "console_scripts": [
            "cspseg-train=csp_seg.train:main",
            "cspseg-predict=csp_seg.predict:main",
            "cspseg-evaluate=csp_seg.evaluate:main",
            "cspseg-prepare-ctu=csp_seg.prepare_ctu_channel:main",
        ]
    },
)
