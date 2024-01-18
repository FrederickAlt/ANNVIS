from setuptools import setup

setup(
    name="net_plotter",
    version="0.1.3",  
    description="A script to visualize the piecewise linear nature of relu fully connected neural networks",
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    author="Frederick Altrock",
    author_email="f_altr02@uni-muenster.de",
    packages={'net_plotter': 'net_plotter'}, 
    package_data={'net_plotter': ['*.so']},
    include_package_data=True,
    install_requires=[
        'numpy',
        'torch',
        'functorch'
    ],
    python_requires='>=3.6',
)
