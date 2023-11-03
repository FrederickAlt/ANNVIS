import sys
import os
from setuptools import setup, Extension

DEBUG_MODE = False
WARNINGS = True

if '--debug' in sys.argv:
    DEBUG_MODE = True
    sys.argv.remove('--debug')
if '--noWarnings' in sys.argv:
    WARNINGS = False
    sys.argv.remove('--noWarnings')

cpp_files = []
for dirpath, dirnames, filenames in os.walk('cpp'):
    for filename in filenames:
        if filename.endswith('.cpp'):
            cpp_files.append(os.path.join(dirpath, filename))

flags = ['-std=c++20', '-Wno-reorder']
macros = []
libraries = []

if DEBUG_MODE:
    macros.append(('DEBUG', 1))  # Define DEBUG in debug mode
    flags.append('-g')  # Append debug symbols
    flags.append('-O0')  # Disable optimizations
    libraries = ['sfml-graphics', 'sfml-window', 'sfml-system']
else:
    flags.append('-Ofast')  # Optimize code in non-debug mode

if not WARNINGS:
    flags.append('-w')  # Suppress all warnings

setup(name="test",
      ext_modules=[
          Extension('test', cpp_files,
                    language='c++',
                    include_dirs=['cpp/include'],
                    libraries=libraries,
                    define_macros=macros,
                    extra_compile_args=flags),
      ],
)
