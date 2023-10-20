import numpy
from setuptools import setup, Extension
from Cython.Build import cythonize
import Cython.Compiler.Options

Cython.Compiler.Options.annotate = True

setup(name = "annvis",
    ext_modules=cythonize(["geometry_new.pyx"]),
    include_dirs=[numpy.get_include()]
)