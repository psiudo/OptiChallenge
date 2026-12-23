"""탐색기를 실행할 폴더를 만든다.

solver/의 소스를 방법별 실행 폴더로 모으고 C++ 모듈을 컴파일한다.
결과는 저장소의 build/ 아래에 소스 해시 이름으로 남긴다.
소스가 그대로면 다시 만들지 않고, 소스를 고치면 새 폴더에 다시 만든다.
"""

import compileall
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parent
SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")

METHODS = ("opening", "stays", "global")
# 엔진마다 쓰는 port_engine의 C++ 소스. 엔진별 차이는 engines/ship_solver.py에 있다.
ENGINES = {
    "allocation": "port_engine_passage",
    "detour": "port_engine_passage",
    "fleet": "port_engine_passage",
    "matching": "port_engine_passage",
    "peak": "port_engine_passage",
    "pricing": "port_engine_priced",
    "reference": "port_engine",
    "replay": "port_engine",
    "segments": "port_engine",
    "transfer": "port_engine_passage",
    "wave": "port_engine_passage",
}


def digest() -> str:
    """소스와 파이썬 버전이 같으면 같은 이름이 나온다."""
    total = hashlib.sha256(sys.version.encode())
    files = [path for path in SOURCE.rglob("*") if path.suffix in {".py", ".cpp", ".json"}]
    for path in sorted([*files, PROJECT / "contest" / "util.py"]):
        total.update(path.relative_to(PROJECT).as_posix().encode())
        total.update(path.read_bytes())
    return total.hexdigest()[:16]


def compile_native(folder: Path) -> None:
    """C++ 소스를 컴파일한다. port_engine.cpp는 이름만 바꿔 original_engine으로도 만든다."""
    includes = subprocess.check_output([sys.executable, "-m", "pybind11", "--includes"], text=True)
    base = ["g++", "-O3", "-std=c++17"]
    shared = [*base, "-shared", "-fPIC", *shlex.split(includes)]
    native = SOURCE / "native"
    renamed = [*shared, "-DMODULE_NAME=original_engine", str(native / "port_engine.cpp")]
    commands = [[*renamed, "-o", str(folder / ("original_engine" + SUFFIX))]]
    for source in sorted(native.glob("*.cpp")):
        if source.stem == "slot_dp":
            commands.append([*base, str(source), "-o", str(folder / "slot_dp")])
        else:
            commands.append([*shared, str(source), "-o", str(folder / (source.stem + SUFFIX))])
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for done in pool.map(subprocess.run, commands):
            done.check_returncode()


def lay_out(target: Path, native: Path, method: str) -> None:
    """방법 하나의 실행 폴더를 채운다. 방법 폴더의 파일이 공용 파일보다 우선한다."""
    shutil.copytree(SOURCE / "methods" / "shared", target)
    if method == "base":
        shutil.copyfile(target / "base_solver.py", target / "entry.py")
    else:
        shutil.copytree(SOURCE / "methods" / method, target, dirs_exist_ok=True)
    for name in ("chain_engine", "discharge_engine"):
        os.link(native / (name + SUFFIX), target / (name + SUFFIX))
    for engine, port_engine in ENGINES.items():
        folder = target / "engines" / engine
        shutil.copytree(SOURCE / "engines", folder)
        shutil.copyfile(PROJECT / "contest" / "util.py", folder / "official_util.py")
        os.link(native / "slot_dp", folder / "slot_dp")
        os.link(native / (port_engine + SUFFIX), folder / ("port_engine" + SUFFIX))
        for name in ("original_engine", "peak_engine"):
            os.link(native / (name + SUFFIX), folder / (name + SUFFIX))


def build() -> Path:
    """실행 폴더들이 들어 있는 폴더를 돌려준다. 없으면 만든다.

    안에는 방법별 폴더와, 방법별 마무리를 뺀 base 폴더가 있다.
    """
    root = PROJECT / "build"
    done = root / digest()
    if done.is_dir():
        return done
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="making_", dir=root) as scratch:
        draft = Path(scratch) / "runtime"
        native = draft / "native"
        native.mkdir(parents=True)
        compile_native(native)
        for method in (*METHODS, "base"):
            lay_out(draft / method, native, method)
        compileall.compile_dir(draft, quiet=2, maxlevels=5)
        try:
            draft.rename(done)
        except OSError:
            # 동시에 돌던 다른 프로세스가 먼저 끝냈으면 그 결과를 쓴다.
            if not done.is_dir():
                raise
    return done


if __name__ == "__main__":
    print(build())
