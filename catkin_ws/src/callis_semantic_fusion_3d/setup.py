from setuptools import setup
from catkin_pkg.python_setup import generate_distutils_setup

setup(**generate_distutils_setup(
    packages=["callis_semantic_fusion_3d"],
    package_dir={"": "src"},
))
