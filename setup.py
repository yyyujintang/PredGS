#!/usr/bin/env python
from setuptools import find_packages, setup


def readme():
    with open('README.md', encoding='utf-8') as f:
        return f.read()


def get_version():
    version_file = 'openstl/version.py'
    with open(version_file, 'r', encoding='utf-8') as f:
        exec(compile(f.read(), version_file, 'exec'))
    return locals()['__version__']


def parse_requirements(fname='requirements.txt'):
    from os.path import exists
    if not exists(fname):
        return []
    with open(fname, 'r') as f:
        return [line.strip() for line in f
                if line.strip() and not line.startswith('#')]


if __name__ == '__main__':
    setup(
        name='PredGS',
        version=get_version(),
        description='PredGS: High-Fidelity Video Prediction with 2D Gaussian '
                    'Splatting Adapter (built on OpenSTL)',
        long_description=readme(),
        long_description_content_type='text/markdown',
        keywords='video prediction, spatiotemporal predictive learning, '
        'gaussian splatting',
        packages=find_packages(exclude=('configs', 'tools', 'scripts', 'predgs')),
        classifiers=[
            'License :: OSI Approved :: Apache Software License',
            'Operating System :: OS Independent',
            'Programming Language :: Python :: 3',
            'Programming Language :: Python :: 3.10',
            'Topic :: Scientific/Engineering :: Artificial Intelligence',
        ],
        license='Apache License 2.0',
        install_requires=parse_requirements('requirements.txt'),
        zip_safe=False)
