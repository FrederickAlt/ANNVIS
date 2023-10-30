import sys
import os
from setuptools import setup, Extension

DEBUG_MODE = False
WARNINGS = True

if '--debug' in sys.argv:
    DEBUG_MODE = True
    sys.argv.remove('--debug')

cpp_files = []
for dirpath, dirnames, filenames in os.walk('cpp'):
    for filename in filenames:
        if filename.endswith('.cpp'):
            cpp_files.append(os.path.join(dirpath, filename))


setup(name = "annvis",
    ext_modules=[
        Extension('annvis', cpp_files,language='c++',include_dirs=['cpp/include'], 
                  define_macros=[('DEBUG', 1)] if DEBUG_MODE else [],
                  extra_compile_args=['-w', '-std=c++17'] if not WARNINGS else ['-std=c++20']),
    ],
)