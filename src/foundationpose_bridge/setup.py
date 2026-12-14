import os
from glob import glob

from setuptools import setup

package_name = 'foundationpose_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Shahriar Tasnim',
    maintainer_email='stchowdhury11@gmail.com',
    description='FoundationPose -> xArm5 bridge: base-frame transforms and GOOD/DEFECT pick-and-sort.',
    license='BSD-3-Clause',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'fp_publish_detObjects_to_base_rpy = foundationpose_bridge.fp_publish_detObjects_to_base_rpy:main',
            'fp_grasp_xarm_api = foundationpose_bridge.fp_grasp_xarm_api:main',
        ],
    },
)
