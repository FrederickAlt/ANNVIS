import sys
from setuptools import setup, Extension

DEBUG_MODE = False

if '--debug' in sys.argv:
    DEBUG_MODE = True
    sys.argv.remove('--debug')

setup(name = "annvis",
    ext_modules=[
        Extension('annvis', ['cpp/main.cpp'],language='c++', define_macros=[('DEBUG', 1)] if DEBUG_MODE else []),
    ],
)