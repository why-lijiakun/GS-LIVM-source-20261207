#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/noetic/setup.bash
source /home/ljk/micromamba/etc/profile.d/conda.sh
conda activate GS-LIVM
source /home/ljk/ljk/devel/setup.bash

exec /usr/bin/python3 - "$@" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
import yaml

checkout = Path('/home/ljk/rmgs-slam-retail-20260824')
commit = 'cc7626c3485c401b3008474e8bdbd62506cc7866'
assert subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip() == commit
subprocess.run(['git', '-C', str(checkout), 'diff', '--quiet', 'HEAD'], check=True)
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
compatibility = out/'compatibility'
compatibility.mkdir(exist_ok=True)


def write_if_changed(path, contents):
    if not path.exists() or path.read_text() != contents:
        path.write_text(contents)


cuda_source = checkout/'src/GS-LIVM/src/gs/gaussian.cu'
assert '#include <ranges>' in cuda_source.read_text()
assert 'std::ranges' not in cuda_source.read_text() and 'std::views' not in cuda_source.read_text()
# The committed CUDA source includes this C++20 header but uses none of it.
write_if_changed(compatibility/'ranges', '#pragma once\n')
pcl_wrapper = compatibility/'pcl/io/ply/ply_parser.h'
pcl_wrapper.parent.mkdir(parents=True, exist_ok=True)
write_if_changed(pcl_wrapper, '''#pragma once
#include <boost/lexical_cast.hpp>
#include <boost/mpl/inherit.hpp>
#include <boost/mpl/inherit_linearly.hpp>
#include <boost/mpl/joint_view.hpp>
#include <boost/mpl/transform.hpp>
#include_next <pcl/io/ply/ply_parser.h>
''')
eigen_compatibility = compatibility/'eigen_vector_alias.h'
write_if_changed(eigen_compatibility, '''#pragma once
#include <Eigen/Core>
#if !EIGEN_VERSION_AT_LEAST(3, 4, 0)
namespace Eigen {
template <typename Scalar> using Vector3 = Matrix<Scalar, 3, 1>;
}
#endif
''')
settings = yaml.safe_load(Path('/home/ljk/ljk/.catkin_tools/profiles/default/config.yaml').read_text())
cmake_options = []
for flag in settings['cmake_args']:
    if flag.startswith('-DCMAKE_CUDA_FLAGS='):
        flag += ' -I'+str(compatibility)
    cmake_options.append(flag)
original_cache = Path('/home/ljk/ljk/build/gslivm/CMakeCache.txt').read_text().splitlines()
cmake = next(line.split('=', 1)[1] for line in original_cache if line.startswith('CMAKE_COMMAND:'))
dependency_keys = {'Ceres_DIR', 'Eigen3_DIR', 'OpenCV_DIR', 'PCL_DIR', 'Torch_DIR', 'TBB_DIR',
                   'CUDAToolkit_ROOT', 'CUDA_TOOLKIT_ROOT_DIR', 'glog_DIR', 'gflags_DIR',
                   'SOPHUS_INCLUDE_DIR', 'tsl-robin-map_DIR', 'VTK_DIR', 'PYTHON_INCLUDE_DIR', 'PYTHON_LIBRARY'}
dependency_options = [
    '-D' + line for line in original_cache if ':' in line and line.split(':', 1)[0] in dependency_keys
    and not line.endswith('-NOTFOUND')
]
configure = [
    cmake, '-S', str(checkout/'src/GS-LIVM'), '-B', str(out/'build'),
    *cmake_options, *dependency_options,
    '-DCATKIN_DEVEL_PREFIX=' + str(out/'devel'),
    '-DCMAKE_INSTALL_PREFIX=' + str(out/'install'),
    '-DCMAKE_CUDA_ARCHITECTURES=75',
    '-DSETUPTOOLS_DEB_LAYOUT=OFF',
]
targets = ('livo_node', 'rmgs_ply_render_eval')
build = [cmake, '--build', str(out/'build'), '--parallel', '3', '--target', *targets]
include_option = ' -include '+str(eigen_compatibility)
(out/'build-command.json').write_text(json.dumps(dict(
    commit=commit, configure=configure, build=build, target_cxx_option=include_option), indent=2))
if '--reuse-configure' in sys.argv:
    assert (out/'build/CMakeCache.txt').is_file()
else:
    print('configure', out/'configure.log', flush=True)
    with (out/'configure.log').open('a') as log:
        subprocess.run(configure, stdout=log, stderr=subprocess.STDOUT, check=True)
for target in targets:
    flags = out/'build/CMakeFiles'/f'{target}.dir/flags.make'
    lines = flags.read_text().splitlines()
    assert sum(line.startswith('CXX_FLAGS = ') for line in lines) == 1
    patched = [line+include_option if line.startswith('CXX_FLAGS = ') and include_option not in line
               else line for line in lines]
    if patched != lines:
        flags.write_text('\n'.join(patched)+'\n')
    link = flags.with_name('link.txt')
    link_line = link.read_text()
    env_root = Path('/home/ljk/micromamba/envs/GS-LIVM')
    lib = env_root/'lib'
    sysroot_lib = env_root/'x86_64-conda-linux-gnu/sysroot/usr/lib'
    patched_link = link_line.replace(' -lcnpy ', f' {lib}/libcnpy.so ')
    patched_link = patched_link.replace(' -lpython3.8 ', f' {lib}/libpython3.9.so ')
    patched_link = patched_link.replace(str(sysroot_lib/'librt.so'), '/lib/x86_64-linux-gnu/librt.so.1')
    patched_link = patched_link.replace(':'+str(sysroot_lib), '')
    patched_link = patched_link.replace('--disable-new-dtags', '--enable-new-dtags')
    if f'{lib}/libpython3.9.so' not in patched_link:
        patched_link = patched_link.rstrip()+f' {lib}/libpython3.9.so\n'
    if f'{lib}/libstdc++.so.6' not in patched_link:
        patched_link = patched_link.rstrip()+f' -Wl,-rpath-link,{lib} {lib}/libstdc++.so.6\n'
    if patched_link != link_line:
        link.write_text(patched_link)
print('build', out/'build.log', flush=True)
with (out/'build.log').open('a') as log:
    subprocess.run(build, stdout=log, stderr=subprocess.STDOUT, check=True)
print('GITHUB_SNAPSHOT_BUILT', commit, flush=True)
PY
