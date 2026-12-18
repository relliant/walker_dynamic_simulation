"""Build the local C++ controller and install only the verified Scene13 kitchen."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = ROOT / 'third_party/TienKung-Lab/deploy/tienkung_velocity'
ORT = 'onnxruntime-linux-x64-1.16.3'
ORT_URL = f'https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/{ORT}.tgz'
ORT_SHA256 = 'b072f989d6315ac0e22dcb4771b083c5156d974a3496ac3504c77f4062eb248e'
LIB = 'libonnxruntime.so.1.16.3'
SCENE_REPO = 'https://github.com/relliant/agentic_robotics.git'
SCENE_COMMIT = '44e963d72fc86ebc27993a45964c9279ca87cc45'
SCENE_PATH = Path('assets/locomanilab/scene13')
RECEIPT = 'scene13_asset_provenance.json'
RECEIPT_SHA256 = 'd82d72c5e62e7faca9c30f3e530ecf958ba0a60d3dc16d06d07b0fa51d74d76b'


def check(path, digest):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'SHA-256 mismatch: {path}')


def unpack_runtime(archive, build):
    check(archive, ORT_SHA256)
    # Only regular headers, notices and the versioned library; no archive links.
    library = build / 'walker_ort'
    library.mkdir()
    with tarfile.open(archive, 'r:gz') as tf:
        for member in tf:
            path = Path(member.name)
            if not member.isfile():
                continue
            if path.parent == Path(ORT, 'include') and path.suffix == '.h':
                output = build / path.name
            elif path in (Path(ORT, 'lib', LIB), Path(ORT, 'LICENSE'), Path(ORT, 'ThirdPartyNotices.txt')):
                output = library / path.name
            else:
                continue
            with tf.extractfile(member) as src, output.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    return library


def build_controller(archive):
    import pybind11

    site = Path(sysconfig.get_path('platlib')).resolve()
    if sys.prefix == sys.base_prefix or not site.is_relative_to(ROOT / '.venv'):
        raise RuntimeError('use the .venv created here by uv sync --locked')
    if (sys.platform, platform.machine()) != ('linux', 'x86_64'):
        raise RuntimeError('the pinned ONNX Runtime build requires Linux x86_64')
    if not shutil.which('c++') or not Path('/usr/include/eigen3/Eigen/Core').is_file():
        raise RuntimeError('install g++ and libeigen3-dev before building')
    model = CONTROLLER / 'walk.onnx'
    check(model, 'c0467b7fd41b2f6dd44f593fa627f7368c00752a358a2956b8fa946da18b48ad')
    with tempfile.TemporaryDirectory(dir=site) as tmp:
        build = Path(tmp)
        if archive is None:
            print('Downloading ONNX Runtime CPU 1.16.3 ...', flush=True)
            archive = build / f'{ORT}.tgz'
            with urllib.request.urlopen(ORT_URL, timeout=90) as src, archive.open('xb') as dst:
                shutil.copyfileobj(src, dst)
        library = unpack_runtime(archive, build)
        module = 'tienkung_velocity' + sysconfig.get_config_var('EXT_SUFFIX')
        subprocess.run([
            'c++', '-std=c++17', '-O3', '-DNDEBUG', '-fPIC', '-shared', '-fvisibility=hidden',
            '-I' + sysconfig.get_path('include'), '-I' + pybind11.get_include(), '-I/usr/include/eigen3',
            '-I' + str(CONTROLLER / 'include'), '-I' + str(build),
            CONTROLLER / 'src/controller.cpp', CONTROLLER / 'src/python.cpp', library / LIB,
            '-Wl,-rpath,$ORIGIN/walker_ort', '-o', build / module,
        ], check=True)
        target = site / library.name
        target.mkdir(exist_ok=True)
        for item in library.iterdir():
            item.replace(target / item.name)
        (build / module).replace(site / module)
    from tienkung_velocity import VelocityController
    VelocityController(str(model))  # Native ONNX shape and inference check, not a physics test.
    print('Native controller and ONNX inference OK', flush=True)


def fetch_scene(destination):
    print('Fetching pinned Scene13 assets only ...', flush=True)
    def git(*args):
        subprocess.run(['git', '-C', destination, '-c', 'core.autocrlf=false', *args], check=True,
                       env={**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_LFS_SKIP_SMUDGE': '1'})

    git('init', '-q')
    git('remote', 'add', 'origin', SCENE_REPO)
    git('fetch', '--depth=1', '--filter=blob:none', '--no-tags', 'origin', SCENE_COMMIT)
    git('sparse-checkout', 'set', '--no-cone', f'/{SCENE_PATH}/')
    git('checkout', '-q', '--detach', SCENE_COMMIT)
    return destination / SCENE_PATH


def verify_scene(source, destination=None):
    receipt = source / RECEIPT
    check(receipt, RECEIPT_SHA256)
    files = json.loads(receipt.read_bytes())['files']
    for row in files:
        path = source / row['path']
        if path.is_symlink() or path.stat().st_size != row['size_bytes']:
            raise ValueError(f'invalid scene asset: {path}')
        check(path, row['sha256'])
        if destination:
            out = destination / row['path']
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
    if destination:
        shutil.copyfile(receipt, destination / RECEIPT)
    print(f'Scene13: verified {len(files)} files', flush=True)


def install_scene(source):
    target = ROOT / SCENE_PATH
    if target.exists():
        verify_scene(target)  # Never silently replace local changes.
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        if source is None:
            checkout = Path(tmp) / 'checkout'
            checkout.mkdir()
            source = fetch_scene(checkout)
        stage = Path(tmp) / 'verified'
        verify_scene(source, stage)
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ort-archive', type=Path, help=f'local copy of {ORT}.tgz')
    parser.add_argument('--scene-source', type=Path, help='local scene13 directory with the pinned receipt')
    only = parser.add_mutually_exclusive_group()
    only.add_argument('--flat-only', action='store_true', help='build the controller without kitchen data')
    only.add_argument('--scene-only', action='store_true', help='install or verify kitchen data only')
    args = parser.parse_args()
    if not args.scene_only:
        build_controller(args.ort_archive)
    if not args.flat_only:
        install_scene(args.scene_source)


if __name__ == '__main__':
    main()
