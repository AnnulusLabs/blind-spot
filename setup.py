from setuptools import find_packages, setup


setup(
    name="blind-spot",
    version="0.1.0",
    description="Document blind-spot detection with local model support.",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
    install_requires=["requests>=2.32.0"],
)
