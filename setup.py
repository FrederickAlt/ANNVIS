import sys
import os
from setuptools import setup, Extension, find_packages

DEBUG_LEVEL = 0
WARNINGS = True
PROGRESSBAR = True
PRECISION = 1e-10

if '--silent' in sys.argv:
    PROGRESSBAR = False
    sys.argv.remove('--silent')

if '--debug' in sys.argv:
    idx = sys.argv.index('--debug')
    if len(sys.argv) > idx + 1:
        DEBUG_LEVEL = int(sys.argv[idx + 1])
    else:
        print("No debug level specified, defaulting to 0")
    sys.argv.pop(idx)
    sys.argv.pop(idx)  # pop --debug and the level
if '--noWarnings' in sys.argv:
    WARNINGS = False
    sys.argv.remove('--noWarnings')

cpp_files = []
for dirpath, dirnames, filenames in os.walk('cpp'):
    for filename in filenames:
        if filename.endswith('.cpp'):
            cpp_files.append(os.path.join(dirpath, filename))

flags = ['-std=c++20', '-Wno-reorder']
macros = [("PRECISION",PRECISION)]
libraries = []
flags.append('-g')  # Append debug symbols

if DEBUG_LEVEL:
    macros.append(('DEBUG', DEBUG_LEVEL))  # Define DEBUG in debug mode    
    flags.append('-O0')  # Disable optimizations
    flags += ['-fno-inline', '-fno-inline-small-functions', '-fno-inline-functions']  # Enable sanitizers
    libraries = ['X11']
else:
    flags.append('-O0')  # Optimize code in non-debug mode

if not WARNINGS:
    flags.append('-w')  # Suppress all warnings

if PROGRESSBAR:
    macros.append(('PROGRESSBAR',1))

# Define your C++ extension
ext_modules = [
    Extension('test', cpp_files,
              language='c++',
              include_dirs=['cpp/include'],
              libraries=libraries,
              define_macros=macros,
              extra_compile_args=flags),
]

setup(
    name="net_plotter",
    version="0.1.0",  
    description="A script to visualize the piecewise linear nature of relu fully connected neural networks",
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    author="Frederick Altrock",
    author_email="f_altr02@uni-muenster.de",
    packages={'net_plotter': 'net_plotter'}, 
    ext_modules=ext_modules,
    install_requires=[
        'numpy',
        'torch'
    ],
    python_requires='>=3.6',
)
