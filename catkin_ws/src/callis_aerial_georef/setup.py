from distutils.core import setup
from catkin_pkg.python_setup import generate_distutils_setup

d = generate_distutils_setup(
    packages=["callis_aerial_georef"],
    package_dir={"": "src"},
)

setup(**d)
