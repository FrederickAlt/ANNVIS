from setuptools import setup, Extension

setup(name = "annvis",
    ext_modules=[
        Extension('annvis', ['cpp/main.cpp'],language='c++'),
    ],
)