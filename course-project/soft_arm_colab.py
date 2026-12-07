"""Single-upload MuJoCo soft-arm project for Google Colab and local Python.

COLAB QUICK START
=================
1. Upload this ONE .py file to Colab's Files panel.
2. In a notebook cell run:
       %run soft_arm_colab.py
   This evaluates the supplied four-column Cartesian CEM policy against PID
   and neutral hold, and displays plots. It does not start an expensive train.
3. Other examples (each output directory must be new):
       %run soft_arm_colab.py --controller cartesian --plant sealed
       %run soft_arm_colab.py --controller cartesian --action train --generations 2 --population 6
       %run soft_arm_colab.py --controller ppo --action train --steps 100000 --duration 40 --output ppo_run
       %run soft_arm_colab.py --controller ppo --action evaluate --policy ppo_run/ppo_policy.zip --duration 40 --seed 101
   Use Colab Runtime > Change runtime type > GPU for CUDA, if available.

ONE DISTRIBUTED FILE, ORIGINAL MODEL
===================================
The MJCF generator, a canonical XML snapshot, pneumatic dynamics, calibration,
references, safety/projection, Cartesian policies, and angle PPO code are all
embedded below as readable source. At execution they are materialized into a
private temporary runtime folder to preserve the original imports and resource
loading. No repository, private pip package, separate XML, mesh or JSON upload
is needed. Third-party Python dependencies still require installation/network
when absent. A working preinstalled PyTorch is not replaced by the bootstrap.

Cartesian CEM policy search and MuJoCo physics run on CPU. PPO chooses available
CUDA, then Metal/MPS, then CPU; GPU execution is not a promise of faster MLP PPO
or successful tracking. Supplied Cartesian checkpoints are included. A trained
PPO model is NOT included: train one or pass --policy to evaluate your own.

Sections below retain upstream modules verbatim rather than replacing the arm
with a simplified surrogate. Runtime outputs include metrics, plots, traces,
and trained policies. Optional --video needs a working headless GL backend.
Use only trusted model checkpoints. This is simulation, not hardware safety.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from types import ModuleType, SimpleNamespace


# %% SECTION 1 — Third-party dependencies (no project-specific pip package)
def _version_tuple(distribution):
    try:
        parts = re.findall(r"\d+", importlib.metadata.version(distribution))
        return tuple(int(value) for value in parts[:2])
    except importlib.metadata.PackageNotFoundError:
        return ()


def _ensure_dependencies(controller, install=True, video=False):
    requirements = [
        ("numpy", "numpy", (1, 24), "numpy>=1.24,<3"),
        ("mujoco", "mujoco", (3, 3), "mujoco>=3.3,<4"),
        ("matplotlib", "matplotlib", (3, 7), "matplotlib>=3.7"),
        ("imageio", "imageio", (2, 31), "imageio>=2.31"),
        ("PIL", "Pillow", (9, 0), "Pillow>=9"),
    ]
    if video:
        requirements.append(
            ("imageio_ffmpeg", "imageio-ffmpeg", (0, 4), "imageio-ffmpeg>=0.4")
        )
    if controller == "ppo":
        requirements.extend(
            [
                ("torch", "torch", (2, 3), "torch>=2.3,<3"),
                ("gymnasium", "gymnasium", (0, 29), "gymnasium>=0.29,<2"),
                (
                    "stable_baselines3",
                    "stable-baselines3",
                    (2, 7),
                    "stable-baselines3>=2.7,<3",
                ),
            ]
        )
    missing = [
        requirement
        for module, dist, minimum, requirement in requirements
        if importlib.util.find_spec(module) is None or _version_tuple(dist) < minimum
    ]
    if not missing:
        return
    if not install:
        raise RuntimeError(
            "Missing/outdated dependencies: "
            + ", ".join(missing)
            + ". Run again without --no-install, or install them first."
        )
    torch_constraint = []
    if importlib.util.find_spec("torch") is not None:
        # A CUDA Colab build may have a +cuXXX suffix. Constrain it to what is
        # already installed so pip cannot exchange it for another Torch build.
        installed_torch = importlib.metadata.version("torch")
        if controller == "ppo" and _version_tuple("torch") < (2, 3):
            raise RuntimeError(
                "PPO needs PyTorch >=2.3. Install a suitable CUDA/CPU build first; "
                "this file will not replace an existing PyTorch installation."
            )
        torch_constraint = ["torch==" + installed_torch]
    print(
        "Installing missing third-party dependencies:", ", ".join(missing), flush=True
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            *missing,
            *torch_constraint,
        ]
    )
    importlib.invalidate_caches()


# %% SECTION 2 — Headless Colab rendering, selected BEFORE importing MuJoCo
def _configure_rendering(video, requested="auto"):
    os.environ.setdefault("MPLBACKEND", "Agg")
    if "mujoco" in sys.modules:
        current = os.environ.get("MUJOCO_GL", "platform default")
        if video and current in {"disable", "disabled", "off", "false", "0"}:
            raise RuntimeError(
                "MuJoCo was already imported without rendering. Restart the Colab "
                "runtime, or use !python soft_arm_colab.py ... --video in a fresh process."
            )
        return current
    if not video:
        os.environ["MUJOCO_GL"] = "disable"
        return "disable (physics and plots do not need OpenGL)"
    candidates = (
        [requested]
        if requested != "auto"
        else (["glfw"] if platform.system() == "Darwin" else ["egl", "osmesa"])
    )
    probe = (
        "import mujoco; m=mujoco.MjModel.from_xml_string("
        '\'<mujoco><worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>\'); '
        "d=mujoco.MjData(m); r=mujoco.Renderer(m,64,64); r.update_scene(d); "
        "f=r.render(); assert f.shape==(64,64,3); r.close()"
    )
    failures = []
    for backend in candidates:
        environment = dict(os.environ, MUJOCO_GL=backend)
        try:
            result = subprocess.run(
                [sys.executable, "-c", probe],
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if result.returncode == 0:
                os.environ["MUJOCO_GL"] = backend
                return backend
            failures.append(backend + ": " + result.stderr.strip()[-350:])
        except subprocess.TimeoutExpired:
            failures.append(backend + ": rendering probe timed out")
    raise RuntimeError(
        "No working headless rendering backend. Training and plots work without "
        "--video. For CPU rendering install libOSMesa and restart the runtime; "
        "for a GPU runtime check EGL. " + " | ".join(failures)
    )


# %% SECTION 3 — Embedded runtime activation and source-integrity checks
_EMBEDDED_FILES = {}
_SOURCE_HASHES = {'mujoco/soft_robotic_arm/__init__.py': '9df5f0e941b6b560507f372899b2c57e9061b9903622b7b57996ac9177c56051', 'mujoco/soft_robotic_arm/calibration.py': 'dc9f1c4e6c17304b48da160858cc571cdad82b9969c383d9cfb606998691e98b', 'mujoco/soft_robotic_arm/evaluation.py': '765c903e654308e7fd802b35b794816efa312c51edee538b96cf6ce09fc01eba', 'mujoco/soft_robotic_arm/model.py': '6eb821e188511eac41135181c84490cf25c82651995a4424274bdc392f52b445', 'mujoco/soft_robotic_arm/simulator.py': '2cd4dff52246ae2640ed3ed71b81fb5dab6141100c3ebecfc39cedd41154f196', 'mujoco/soft_robotic_arm/data/calibration.json': 'ff90c7c0a9b2b1e65aacf18c181158d5eb09884da935f4a60394354b7aa919f2', 'course-project/src/course_project/__init__.py': 'f12e712fd16f6638b54194fe060472fdfa90ddf501964e5dbeaad6b238184e5a', 'course-project/src/course_project/__main__.py': 'e5e1829fd815f1eb7f7849fba5c42816ef22f11061315703af4128c1d94e62a6', 'course-project/src/course_project/cli.py': 'c8b8c5559ce7a448fd4cf8057eb745e40ca2821592dc37dbdb882e6f6ac25984', 'course-project/src/course_project/controllers/__init__.py': 'f5200994b6634e31aacb1f80749b0ce0c1bae36cc32cb696249282e6da00b401', 'course-project/src/course_project/controllers/pid.py': '4414148db40c50f0c2fec9d197acc326edf080a6cc690f3d9e7e34c104c9739f', 'course-project/src/course_project/dashboard.py': '826d46f940f81ab2912af70f85cd554a092ee68fcd0c693295c62cb84623fca8', 'course-project/src/course_project/encoding.py': 'c53b66ab1030b3d5c01ad3214ba0f4723dc23233c2b51f98a0562904184bde8f', 'course-project/src/course_project/env.py': '03044f858619a8ea10f44343ab79e16b06cddb27495f9daf371ab654a486ae8f', 'course-project/src/course_project/evaluation.py': '7e7f6f3194ecf2fb253895eec9fe490a5adf72794122e4b960fb818e2283b7c8', 'course-project/src/course_project/experiment.py': '498820dcc3d899d0971843f8e906ce331947d5e69dd4310a624cb4330a712bcf', 'course-project/src/course_project/geometry.py': 'd0688c2f519b9fed51ec080d380524720dd82d58f553596b07f732d72f0aa167', 'course-project/src/course_project/plants/__init__.py': '9a470abbe41221e959c5fb13fbd9f5b036b1d01dd0afd4eb74bfea3c5b6ea291', 'course-project/src/course_project/plants/soft_arm.py': 'c4d295408c06b1a8a71cf523917a39c46416bd88027b4b4f7a369cf010b56e46', 'course-project/src/course_project/progress.py': '566aefd8720d121dce456fe5b9a1df645deb6349de44dce4f6ca1f6384f33b90', 'course-project/src/course_project/projection.py': 'f2dc0c7f193f517776309dca9f73d9cd04da47d3b60524bd5460ac34501f920f', 'course-project/src/course_project/randomization.py': '6346f88e91aa82ee6fcb159a093361d9810a06194d508fb90a68c3e9b5959d6d', 'course-project/src/course_project/references.py': 'bafe7c4422e8af05a93722d6c92c2d2484fb67d83e60de78de4a29f2ae2fa81f', 'course-project/src/course_project/rl/__init__.py': 'e8d648653d848e023a40b6e783469dbd65c88108603083cf29540e49dde32455', 'course-project/src/course_project/rl/devices.py': '705a0746dd617b4407fa503b0eee70b5da6eb67658ee8f0df17d492373711684', 'course-project/src/course_project/rl/networks.py': '387d06e70cbb1b328c1de238417dc292bdc10a0926488c0d6f9b00d94abd0ae9', 'course-project/src/course_project/rl/ppo.py': '694882074f4a6fe4ca721fc2ea34602c6736e1f51d1bb5a3cdff228df593e14f', 'course-project/src/course_project/rl/replay.py': 'e8ceecc37423a33826ccca7e6a441feb3aaf84e29a4d7edeac583045756a8a8a', 'course-project/src/course_project/rl/sac.py': '86dc4d47e8379381cc330a3bbe291ede6ce8f2cf255a05ef14877f6c17660c44', 'course-project/src/course_project/rl/train.py': '4cec9baf9f89b4f3d2fd28df5ddb6c18698ed711cafaf2b8270154b8b9d74e8a', 'course-project/src/course_project/safety.py': 'b3b1367dd649ce5ae5e502e10d518e9c3ceb5b1be33221d15e6c6c9aa5e7c650', 'course-project/src/course_project/visualization.py': 'a7a1ed3f808f7bad222e3b680e6de3455a8159be57f4e3ef2272a5d34dc09bc4', 'course-project/src/course_project/dashboard.html': '00ca334eb7378b1a91bc1b781ad0c53bbb33da7daaf6b191a7be887fc64c7e9a', 'course-project/rl_tracking/__init__.py': 'b04a2960a6e73fb79425eac7e0925988a81b54bf74b99d2dbc2cace2647c6401', 'course-project/rl_tracking/follow_path.py': '801af6c365572a8b549d96d45658d88800c85022bc2e65a8f043d0fcd08f07ca', 'course-project/rl_tracking/full_actuation.py': '641405ff32891257c9a44faa755f26b33ec038e732dbe75eb3bb0c7725b037ad', 'course-project/rl_tracking/random_evaluation.py': '3bb272abf38db765deec6ec5709fba14ce73b0f490a00b3a0c1d58231d568c3a', 'course-project/rl_tracking/reference_signals.py': '1f3c32337a72ae1595cc7093e90e8825092c178b7487d43012a534c6caf0551f', 'course-project/rl_tracking/tip_experiment.py': 'ae7238c21c30b31fc9bb4021791e7eefd53b09ce3f9c09db670efc0bb768771c', 'course-project/rl_tracking/tip_policy.py': 'ebc8b71ab29704fbf95335aa8cfaa9ab3befcee3ec309e40679b1b9e522f0885', 'course-project/rl_tracking/policies/tip-cem-seed7-training.json': '8783069e246c98d58bb664dc6c569eb4f572604b3673f5d5c953558000707520', 'course-project/rl_tracking/policies/tip-cem-seed7.json': '64a224462f7d67819fa1399ad3bcba59f93312702d86f64ae704230f69e34dd0', 'course-project/rl_tracking/policies/tip-four-cem-seed7-training.json': '4fe66209e1a7cf062863b311c56048f256d5156551a6c5fa9a75fb53569ac583', 'course-project/rl_tracking/policies/tip-four-cem-seed7.json': '532afbe42997c580b4af0dc9474b5e9d245178f7efa9abdf776e904ae6312589', 'course-project/rl_tracking/examples/ellipse.csv': '54a1626d52cb46a28d7bd4cf23894845c01fcb4f951850b05ed97030dde758e6', 'mujoco/soft_robotic_arm-0.4.2.dist-info/METADATA': '8b37de44d9dd95f1dcb08ba23ff263eedb5cad20faaded0ef8f1273c9a4c0222'}
_BUNDLE_ID = '1ab050e65b689f2dbed017e082bc9149c9403bd4377248fe3abf41075b9ab169'
# Populated by the self-contained source/helper sections below.
_CANONICAL_MJCF_XML: str
_run_cartesian: Callable
_run_ppo: Callable


def _activate_embedded_runtime():
    marker_name = "_soft_arm_single_file_runtime"
    existing = sys.modules.get(marker_name)
    if existing is not None:
        if existing.bundle_id != _BUNDLE_ID:
            raise RuntimeError(
                "Another version of this export is loaded. Restart the notebook runtime."
            )
        runtime = Path(existing.root).resolve()
        if runtime.is_dir():
            return runtime
        raise RuntimeError(
            "The temporary runtime was removed; restart the notebook runtime."
        )
    for package in ("soft_robotic_arm", "course_project", "rl_tracking"):
        if package in sys.modules:
            raise RuntimeError(
                f"{package} is already loaded from another project. "
                "Restart the runtime before running this self-contained file."
            )
    runtime = Path(tempfile.mkdtemp(prefix="soft-arm-colab-")).resolve()
    for relative, content in _EMBEDDED_FILES.items():
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError("Unsafe path in the embedded source manifest")
        if (
            hashlib.sha256(content.encode("utf-8")).hexdigest()
            != _SOURCE_HASHES[relative]
        ):
            raise RuntimeError("Embedded source integrity mismatch: " + relative)
        destination = runtime.joinpath(*path.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8", newline="")
    roots = [
        runtime / "course-project/src",
        runtime / "course-project",
        runtime / "mujoco",
    ]
    sys.path[:0] = [str(path) for path in roots]
    importlib.invalidate_caches()
    marker = ModuleType(marker_name)
    marker.root, marker.bundle_id = str(runtime), _BUNDLE_ID
    sys.modules[marker_name] = marker
    return runtime


def _assert_embedded_origins(runtime):
    origins = {}
    for name in ("soft_robotic_arm", "course_project", "rl_tracking"):
        module = importlib.import_module(name)
        origin = Path(module.__file__).resolve()
        if not origin.is_relative_to(runtime):
            raise RuntimeError(f"Unexpected external project import: {name}: {origin}")
        origins[name] = str(origin.relative_to(runtime))
    for name, module in list(sys.modules.items()):
        if (
            name.split(".")[0] in origins
            and getattr(module, "__file__", None)
            and not Path(module.__file__).resolve().is_relative_to(runtime)
        ):
            raise RuntimeError(
                "External submodule escaped the standalone bundle: " + name
            )
    return origins


# %% SECTION 4 — Canonical MuJoCo XML, calibration and original simulator
# Canonical calibrated MJCF snapshot; dynamics still come from the original simulator.
_CANONICAL_MJCF_XML = r'''<mujoco model="fabric_soft_arm">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.45 0.45 0.48" diffuse="0.7 0.7 0.7" specular="0.1 0.1 0.1"/>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.18 0.20 0.24" rgb2="0.24 0.26 0.30"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.08"/>
    <material name="mount_wood" rgba="0.62 0.48 0.30 1"/>
    <material name="post_metal" rgba="0.14 0.14 0.16 1"/>
  </asset>
  <worldbody>
    <light pos="0.0 -0.8 1.8" dir="0.0 0.5 -1" diffuse="0.6 0.6 0.65" specular="0.2 0.2 0.2"/>
    <light pos="0.6 0.4 1.5" dir="-0.4 -0.3 -1" diffuse="0.4 0.4 0.45" specular="0.1 0.1 0.1"/>
    <geom name="floor" type="plane" size="2.0 2.0 0.05" material="grid"/>
    <body name="mount" pos="0 0 0.5760">
      <!-- Plywood mount plate (~15x15 cm) -->
      <geom name="mount_plate" type="box" size="0.150 0.150 0.009"
            material="mount_wood" contype="0" conaffinity="0"/>
      <!-- 4 aluminium extrusion posts at corners -->
      <geom name="post_fl" type="cylinder" fromto="-0.10 -0.10 0 -0.10 -0.10 0.30"
            size="0.008" material="post_metal" contype="0" conaffinity="0"/>
      <geom name="post_fr" type="cylinder" fromto=" 0.10 -0.10 0  0.10 -0.10 0.30"
            size="0.008" material="post_metal" contype="0" conaffinity="0"/>
      <geom name="post_bl" type="cylinder" fromto="-0.10  0.10 0 -0.10  0.10 0.30"
            size="0.008" material="post_metal" contype="0" conaffinity="0"/>
      <geom name="post_br" type="cylinder" fromto=" 0.10  0.10 0  0.10  0.10 0.30"
            size="0.008" material="post_metal" contype="0" conaffinity="0"/>
      <!-- Top connector disc (mount -> arm) -->
      <geom name="mount_disc" type="cylinder" pos="0 0 -0.003"
            size="0.0490 0.003" mass="0.010"
            rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
      <body name="level0" pos="0 0 0.000000">
        <joint name="ext0" type="slide" axis="0 0 -1" stiffness="934.2301025" damping="61.50955915" springref="0" range="-0.005 0.030"/>
        <joint name="bx0" type="hinge" axis="1 0 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
        <joint name="by0" type="hinge" axis="0 1 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
        <geom name="ring0" type="cylinder" pos="0 0 0" size="0.0490 0.0025" mass="0.006" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
        <geom name="col0_l0" type="capsule" fromto="0.02800 0.00000 0 0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.92 0.55 0.08 1" contype="0" conaffinity="0"/>
        <geom name="col1_l0" type="capsule" fromto="0.00000 0.02800 0 0.00000 0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.10 0.68 0.18 1" contype="0" conaffinity="0"/>
        <geom name="col2_l0" type="capsule" fromto="-0.02800 0.00000 0 -0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.82 0.18 0.08 1" contype="0" conaffinity="0"/>
        <geom name="col3_l0" type="capsule" fromto="-0.00000 -0.02800 0 -0.00000 -0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.08 0.28 0.90 1" contype="0" conaffinity="0"/>
        <geom name="core0" type="cylinder" pos="0 0 -0.02960" size="0.005 0.02842" mass="0.010500" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
        <body name="level1" pos="0 0 -0.059200">
          <joint name="ext1" type="slide" axis="0 0 -1" stiffness="934.2301025" damping="61.50955915" springref="0" range="-0.005 0.030"/>
          <joint name="bx1" type="hinge" axis="1 0 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
          <joint name="by1" type="hinge" axis="0 1 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
          <geom name="ring1" type="cylinder" pos="0 0 0" size="0.0490 0.0025" mass="0.006" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
          <geom name="col0_l1" type="capsule" fromto="0.02800 0.00000 0 0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.92 0.55 0.08 1" contype="0" conaffinity="0"/>
          <geom name="col1_l1" type="capsule" fromto="0.00000 0.02800 0 0.00000 0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.10 0.68 0.18 1" contype="0" conaffinity="0"/>
          <geom name="col2_l1" type="capsule" fromto="-0.02800 0.00000 0 -0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.82 0.18 0.08 1" contype="0" conaffinity="0"/>
          <geom name="col3_l1" type="capsule" fromto="-0.00000 -0.02800 0 -0.00000 -0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.08 0.28 0.90 1" contype="0" conaffinity="0"/>
          <geom name="core1" type="cylinder" pos="0 0 -0.02960" size="0.005 0.02842" mass="0.010500" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
          <body name="level2" pos="0 0 -0.059200">
            <joint name="ext2" type="slide" axis="0 0 -1" stiffness="934.2301025" damping="61.50955915" springref="0" range="-0.005 0.030"/>
            <joint name="bx2" type="hinge" axis="1 0 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
            <joint name="by2" type="hinge" axis="0 1 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
            <geom name="ring2" type="cylinder" pos="0 0 0" size="0.0490 0.0025" mass="0.006" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
            <geom name="col0_l2" type="capsule" fromto="0.02800 0.00000 0 0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.92 0.55 0.08 1" contype="0" conaffinity="0"/>
            <geom name="col1_l2" type="capsule" fromto="0.00000 0.02800 0 0.00000 0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.10 0.68 0.18 1" contype="0" conaffinity="0"/>
            <geom name="col2_l2" type="capsule" fromto="-0.02800 0.00000 0 -0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.82 0.18 0.08 1" contype="0" conaffinity="0"/>
            <geom name="col3_l2" type="capsule" fromto="-0.00000 -0.02800 0 -0.00000 -0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.08 0.28 0.90 1" contype="0" conaffinity="0"/>
            <geom name="core2" type="cylinder" pos="0 0 -0.02960" size="0.005 0.02842" mass="0.010500" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
            <body name="level3" pos="0 0 -0.059200">
              <joint name="ext3" type="slide" axis="0 0 -1" stiffness="934.2301025" damping="61.50955915" springref="0" range="-0.005 0.030"/>
              <joint name="bx3" type="hinge" axis="1 0 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
              <joint name="by3" type="hinge" axis="0 1 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
              <geom name="ring3" type="cylinder" pos="0 0 0" size="0.0490 0.0025" mass="0.006" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
              <geom name="col0_l3" type="capsule" fromto="0.02800 0.00000 0 0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.92 0.55 0.08 1" contype="0" conaffinity="0"/>
              <geom name="col1_l3" type="capsule" fromto="0.00000 0.02800 0 0.00000 0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.10 0.68 0.18 1" contype="0" conaffinity="0"/>
              <geom name="col2_l3" type="capsule" fromto="-0.02800 0.00000 0 -0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.82 0.18 0.08 1" contype="0" conaffinity="0"/>
              <geom name="col3_l3" type="capsule" fromto="-0.00000 -0.02800 0 -0.00000 -0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.08 0.28 0.90 1" contype="0" conaffinity="0"/>
              <geom name="core3" type="cylinder" pos="0 0 -0.02960" size="0.005 0.02842" mass="0.010500" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
              <body name="level4" pos="0 0 -0.059200">
                <joint name="ext4" type="slide" axis="0 0 -1" stiffness="934.2301025" damping="61.50955915" springref="0" range="-0.005 0.030"/>
                <joint name="bx4" type="hinge" axis="1 0 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
                <joint name="by4" type="hinge" axis="0 1 0" damping="0.3629226883" stiffness="0.4168449461" springref="0"/>
                <geom name="ring4" type="cylinder" pos="0 0 0" size="0.0490 0.0025" mass="0.006" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
                <geom name="col0_l4" type="capsule" fromto="0.02800 0.00000 0 0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.92 0.55 0.08 1" contype="0" conaffinity="0"/>
                <geom name="col1_l4" type="capsule" fromto="0.00000 0.02800 0 0.00000 0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.10 0.68 0.18 1" contype="0" conaffinity="0"/>
                <geom name="col2_l4" type="capsule" fromto="-0.02800 0.00000 0 -0.02800 0.00000 -0.05920" size="0.0180" mass="0.014875" rgba="0.82 0.18 0.08 1" contype="0" conaffinity="0"/>
                <geom name="col3_l4" type="capsule" fromto="-0.00000 -0.02800 0 -0.00000 -0.02800 -0.05920" size="0.0180" mass="0.014875" rgba="0.08 0.28 0.90 1" contype="0" conaffinity="0"/>
                <geom name="core4" type="cylinder" pos="0 0 -0.02960" size="0.005 0.02842" mass="0.010500" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
                <body name="tip_disc" pos="0 0 -0.059200">
                  <geom name="tip_ring" type="cylinder" pos="0 0 0" size="0.0490 0.0025" mass="0.010" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
                  <body name="tip_frame" pos="0 0 -0.012000">
                    <geom name="tip_bar_x" type="capsule" fromto="-0.07 0 0 0.07 0 0" size="0.004" mass="0.0240" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
                    <geom name="tip_bar_y" type="capsule" fromto="0 -0.07 0 0 0.07 0" size="0.004" mass="0.0240" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
                    <geom name="tip_ball_c" type="sphere" pos="0 0 0" size="0.007" mass="0.0320" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>
                    <geom name="tip_ball_px" type="sphere" pos="0.07 0 0" size="0.005" mass="0.001" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>
                    <geom name="tip_ball_nx" type="sphere" pos="-0.07 0 0" size="0.005" mass="0.001" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>
                    <geom name="tip_ball_py" type="sphere" pos="0 0.07 0" size="0.005" mass="0.001" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>
                    <geom name="tip_ball_ny" type="sphere" pos="0 -0.07 0" size="0.005" mass="0.001" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>
                    <site name="tip" pos="0 0 0" size="0.007" rgba="0.1 0.9 0.3 1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <sensor>
    <framepos name="tip_pos" objtype="site" objname="tip"/>
    <framequat name="tip_quat" objtype="site" objname="tip"/>
    <framelinvel name="tip_vel" objtype="site" objname="tip"/>
  </sensor>
</mujoco>
'''

# ----- Original embedded file: mujoco/soft_robotic_arm/__init__.py -----
_EMBEDDED_FILES['mujoco/soft_robotic_arm/__init__.py'] = r'''"""MuJoCo teaching model and calibrated digital twin of the soft arm."""

from .calibration import RobotCalibration
from .evaluation import (
    CircularTrackingTask,
    TrackingResult,
    evaluate_controller,
    make_reference,
)
from .model import ArmConfig, build_arm_xml
from .simulator import SoftArmSim

__version__ = "0.4.2"


def make_sim(
    *,
    control_hz: float = 100.0,
    seed: int | None = 0,
    **overrides,
) -> SoftArmSim:
    """Construct the barebones four-segment coursework simulator.

    ``step([p1, p2, p3, p4])`` commands Segments 1--4, broadcasting each value
    to its five pouches. ``step(pouch_command)`` with shape ``(4, 5)`` commands
    all twenty pouches independently: rows are S1--S4 and columns are P1--P5.
    The mechanics and pouch-sensor response come from the measured calibration.
    """
    calibration = RobotCalibration.load()
    measured = calibration.simulator_kwargs("parallel", 0.0)
    teaching_defaults = {
        "sensor_noise_psi": measured["sensor_noise_psi"],
        "curvature_coupling": measured["curvature_coupling"],
        "extension_coupling": measured["extension_coupling"],
    }
    teaching_defaults.update(overrides)
    return SoftArmSim(
        cfg=calibration.make_arm_config(),
        control_hz=control_hz,
        seed=seed,
        reservoir_column=None,
        strict_segment_commands=True,
        **teaching_defaults,
    )


def make_calibrated_sim(
    *,
    reservoir_pressure_psi=2.0,
    control_hz: float = 100.0,
    topology: str = "parallel",
    seed: int | None = 0,
    **overrides,
) -> SoftArmSim:
    """Construct the measured three-actuator plant with sealed Segment 1."""
    return RobotCalibration.load().make_sim(
        topology=topology,
        reservoir_pressure_psi=reservoir_pressure_psi,
        control_hz=control_hz,
        seed=seed,
        **overrides,
    )


__all__ = [
    "ArmConfig",
    "CircularTrackingTask",
    "RobotCalibration",
    "SoftArmSim",
    "TrackingResult",
    "build_arm_xml",
    "evaluate_controller",
    "make_calibrated_sim",
    "make_reference",
    "make_sim",
]
'''

# ----- Original embedded file: mujoco/soft_robotic_arm/calibration.py -----
_EMBEDDED_FILES['mujoco/soft_robotic_arm/calibration.py'] = r'''"""Load the physical-robot calibration used by :mod:`simulator`.

``calibration.json`` is the authoritative description of the deployed
robot.  ``SoftArmSim()`` loads it automatically; this class also exposes the
validated values to calibration tools and callers that need to choose the
parallel or coupled reservoir topology explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from importlib.resources import files
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .model import ArmConfig


DEFAULT_CALIBRATION_RESOURCE = files("soft_robotic_arm").joinpath(
    "data", "calibration.json"
)
# Compatibility alias: this may be an importlib ``Traversable`` rather than a
# filesystem Path when the package is imported directly from a wheel.
DEFAULT_CALIBRATION_PATH = DEFAULT_CALIBRATION_RESOURCE
SUPPORTED_TOPOLOGIES = ("parallel", "coupled")
ACTUATOR_KEYS = {
    "delay_s",
    "pressure_gain",
    "pressure_bias_psi",
    "bias_applies_above_zero_only",
}
RESERVOIR_KEYS = {
    "charge_gain",
    "charge_bias_psi",
    "leak_tau_s",
    "fast_relaxation_fraction",
    "fast_relaxation_tau_s",
    "relaxation_delay_s",
    "fast_fraction_by_charge",
    "fast_tau_s_by_charge",
    "curvature_coupling_psi_per_rad",
    "extension_coupling_psi_per_m",
    "equalization",
    "response_tau_s",
    "sensor_noise_psi",
    "force_feedback",
}


def _finite_vector(value: Any, size: int, name: str) -> tuple[float, ...]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(size, float(array))
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and scalar or shape ({size},)")
    return tuple(float(item) for item in array)


def _positive_vector(value: Any, size: int, name: str) -> tuple[float, ...]:
    result = _finite_vector(value, size, name)
    if any(item <= 0.0 for item in result):
        raise ValueError(f"{name} must contain only positive values")
    return result


@dataclass(frozen=True)
class RobotCalibration:
    """Validated measured-robot calibration payload."""

    source: Mapping[str, Any]
    arm_config: Mapping[str, Any]
    actuator: Mapping[str, Any]
    reservoirs: Mapping[str, Mapping[str, Any]]
    validation: Mapping[str, Any]

    @classmethod
    def load(
        cls, path: str | Path | None = None
    ) -> "RobotCalibration":
        """Load and validate the packaged calibration or an explicit JSON file.

        The default uses :mod:`importlib.resources`, so calibration data works
        from an installed wheel as well as a source checkout.
        """
        resource = DEFAULT_CALIBRATION_RESOURCE if path is None else Path(path)
        with resource.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        required = {"source", "arm_config", "actuator", "reservoirs"}
        missing = required.difference(payload)
        if missing:
            raise ValueError(
                f"calibration {resource} is missing keys: {sorted(missing)}"
            )
        unknown_root = set(payload).difference(required | {"validation"})
        if unknown_root:
            raise ValueError(
                f"unknown calibration root keys: {sorted(unknown_root)}"
            )
        calibration = cls(
            source=dict(payload["source"]),
            arm_config=dict(payload["arm_config"]),
            actuator=dict(payload["actuator"]),
            reservoirs={
                str(name): dict(values)
                for name, values in payload["reservoirs"].items()
            },
            validation=dict(payload.get("validation", {})),
        )
        calibration._validate()
        return calibration

    def _validate(self) -> None:
        # ArmConfig performs field/type validation through construction and
        # ignores no keys here: a typo in a calibration must fail loudly.
        valid_arm_fields = set(ArmConfig.__dataclass_fields__)
        unknown = set(self.arm_config).difference(valid_arm_fields)
        if unknown:
            raise ValueError(f"unknown ArmConfig calibration keys: {sorted(unknown)}")
        arm = self.make_arm_config()
        if arm.n_segments != 4 or arm.n_pouches != 5:
            raise ValueError(
                "measured-robot calibration requires four segments and five pouches"
            )
        positive_arm_fields = (
            "length", "col_offset", "col_radius", "mass", "tip_mass",
            "moment_arm", "pressure_gain", "extension_gain",
            "base_stiffness", "base_damping", "axial_stiffness",
            "axial_damping", "p_max", "tau_pneumatic", "timestep",
        )
        for name in positive_arm_fields:
            value = float(getattr(arm, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"arm_config.{name} must be positive and finite")
        if (not np.isfinite(float(arm.stiffness_per_psi))
                or arm.stiffness_per_psi < 0.0):
            raise ValueError(
                "arm_config.stiffness_per_psi must be nonnegative and finite"
            )

        unknown_actuator = set(self.actuator).difference(ACTUATOR_KEYS)
        if unknown_actuator:
            raise ValueError(
                f"unknown actuator calibration keys: {sorted(unknown_actuator)}"
            )

        _positive_vector(
            self.actuator.get("pressure_gain", 1.0), 3,
            "actuator.pressure_gain",
        )
        _finite_vector(
            self.actuator.get("pressure_bias_psi", 0.0), 3,
            "actuator.pressure_bias_psi",
        )
        delay = float(self.actuator.get("delay_s", 0.0))
        if not np.isfinite(delay) or delay < 0.0:
            raise ValueError("actuator.delay_s must be finite and nonnegative")
        if self.actuator.get("bias_applies_above_zero_only", True) is not True:
            raise ValueError(
                "only above-zero actuator pressure bias is supported"
            )

        for topology in SUPPORTED_TOPOLOGIES:
            if topology not in self.reservoirs:
                raise ValueError(f"calibration has no {topology!r} reservoir")
            values = self.reservoirs[topology]
            unknown_reservoir = set(values).difference(RESERVOIR_KEYS)
            if unknown_reservoir:
                raise ValueError(
                    f"unknown {topology} reservoir calibration keys: "
                    f"{sorted(unknown_reservoir)}"
                )
            _positive_vector(values.get("charge_gain", 1.0), 5,
                             f"reservoirs.{topology}.charge_gain")
            _finite_vector(values.get("charge_bias_psi", 0.0), 5,
                           f"reservoirs.{topology}.charge_bias_psi")
            _positive_vector(values.get("leak_tau_s", 1e12), 5,
                             f"reservoirs.{topology}.leak_tau_s")
            has_fast_fraction = "fast_fraction_by_charge" in values
            has_fast_tau = "fast_tau_s_by_charge" in values
            if has_fast_fraction != has_fast_tau:
                raise ValueError(
                    f"reservoirs.{topology} must define both charge-dependent "
                    "fast-relaxation arrays"
                )
            if has_fast_fraction:
                fractions = _finite_vector(
                    values["fast_fraction_by_charge"], 3,
                    f"reservoirs.{topology}.fast_fraction_by_charge",
                )
                if any(not 0.0 <= value <= 1.0 for value in fractions):
                    raise ValueError(
                        f"reservoirs.{topology}.fast_fraction_by_charge "
                        "must lie in [0, 1]"
                    )
            if "fast_tau_s_by_charge" in values:
                _positive_vector(
                    values["fast_tau_s_by_charge"], 3,
                    f"reservoirs.{topology}.fast_tau_s_by_charge",
                )
            static_fraction = float(
                values.get("fast_relaxation_fraction", 0.0)
            )
            if (not np.isfinite(static_fraction)
                    or not 0.0 <= static_fraction <= 1.0):
                raise ValueError(
                    f"reservoirs.{topology}.fast_relaxation_fraction "
                    "must lie in [0, 1]"
                )
            static_tau = float(values.get("fast_relaxation_tau_s", 1.0))
            if not np.isfinite(static_tau) or static_tau <= 0.0:
                raise ValueError(
                    f"reservoirs.{topology}.fast_relaxation_tau_s "
                    "must be positive and finite"
                )
            relaxation_delay = float(values.get("relaxation_delay_s", 0.0))
            if not np.isfinite(relaxation_delay) or relaxation_delay < 0.0:
                raise ValueError(
                    f"reservoirs.{topology}.relaxation_delay_s must be "
                    "nonnegative and finite"
                )
            _finite_vector(values.get("curvature_coupling_psi_per_rad", 0.0), 5,
                           f"reservoirs.{topology}.curvature_coupling_psi_per_rad")
            _finite_vector(values.get("extension_coupling_psi_per_m", 0.0), 5,
                           f"reservoirs.{topology}.extension_coupling_psi_per_m")
            equalization = float(values.get("equalization", 0.0))
            if not np.isfinite(equalization) or not 0.0 <= equalization <= 1.0:
                raise ValueError(
                    f"reservoirs.{topology}.equalization must lie in [0, 1]"
                )
            response_tau = float(values.get("response_tau_s", 0.0))
            if not np.isfinite(response_tau) or response_tau < 0.0:
                raise ValueError(
                    f"reservoirs.{topology}.response_tau_s must be "
                    "nonnegative and finite"
                )
            sensor_noise = float(values.get("sensor_noise_psi", 0.0))
            if not np.isfinite(sensor_noise) or sensor_noise < 0.0:
                raise ValueError(
                    f"reservoirs.{topology}.sensor_noise_psi must be "
                    "nonnegative and finite"
                )
            if not isinstance(values.get("force_feedback", True), bool):
                raise ValueError(
                    f"reservoirs.{topology}.force_feedback must be boolean"
                )
        unknown_topologies = set(self.reservoirs).difference(SUPPORTED_TOPOLOGIES)
        if unknown_topologies:
            raise ValueError(
                f"unknown reservoir topologies: {sorted(unknown_topologies)}"
            )

    def make_arm_config(self) -> ArmConfig:
        return ArmConfig(**dict(self.arm_config))

    def simulator_kwargs(
        self,
        topology: str = "parallel",
        reservoir_pressure_psi: float | np.ndarray = 0.0,
    ) -> dict[str, Any]:
        topology = str(topology).lower()
        if topology not in SUPPORTED_TOPOLOGIES:
            raise ValueError(
                f"topology must be one of {SUPPORTED_TOPOLOGIES}, got {topology!r}"
            )
        reservoir = self.reservoirs[topology]
        kwargs: dict[str, Any] = {
            "sensor_noise_psi": float(reservoir.get("sensor_noise_psi", 0.0)),
            "curvature_coupling": np.asarray(
                reservoir.get("curvature_coupling_psi_per_rad", 0.0),
                dtype=float,
            ),
            "extension_coupling": np.asarray(
                reservoir.get("extension_coupling_psi_per_m", 0.0),
                dtype=float,
            ),
            "actuator_delay_s": float(self.actuator.get("delay_s", 0.0)),
            "actuator_pressure_gain": np.asarray(
                self.actuator.get("pressure_gain", 1.0), dtype=float
            ),
            "actuator_pressure_bias_psi": np.asarray(
                self.actuator.get("pressure_bias_psi", 0.0), dtype=float
            ),
            "reservoir_charge_gain": np.asarray(
                reservoir.get("charge_gain", 1.0), dtype=float
            ),
            "reservoir_charge_bias_psi": np.asarray(
                reservoir.get("charge_bias_psi", 0.0), dtype=float
            ),
            "reservoir_leak_tau_s": np.asarray(
                reservoir.get("leak_tau_s", 1e12), dtype=float
            ),
            "reservoir_fast_relaxation_fraction": float(
                reservoir.get("fast_relaxation_fraction", 0.0)
            ),
            "reservoir_fast_relaxation_tau_s": float(
                reservoir.get("fast_relaxation_tau_s", 1.0)
            ),
            "reservoir_relaxation_delay_s": float(
                reservoir.get("relaxation_delay_s", 0.0)
            ),
            "reservoir_equalization": float(
                reservoir.get("equalization", 0.0)
            ),
            "reservoir_response_tau_s": float(
                reservoir.get("response_tau_s", 0.0)
            ),
            "reservoir_force_feedback": bool(
                reservoir.get("force_feedback", True)
            ),
        }
        nominal_charge = float(np.mean(np.asarray(reservoir_pressure_psi)))
        if "fast_fraction_by_charge" in reservoir:
            kwargs["reservoir_fast_relaxation_fraction"] = float(np.interp(
                nominal_charge,
                (1.0, 2.0, 3.0),
                reservoir["fast_fraction_by_charge"],
            ))
        if "fast_tau_s_by_charge" in reservoir:
            kwargs["reservoir_fast_relaxation_tau_s"] = float(np.interp(
                nominal_charge,
                (1.0, 2.0, 3.0),
                reservoir["fast_tau_s_by_charge"],
            ))
        return kwargs

    def make_sim(
        self,
        *,
        topology: str = "parallel",
        reservoir_pressure_psi: float | np.ndarray = 2.0,
        reservoir_column: int | None = 0,
        control_hz: float = 100.0,
        seed: int | None = 0,
        **overrides: Any,
    ):
        """Construct a ``SoftArmSim`` with the calibrated mechanics/pneumatics."""
        from .simulator import SoftArmSim

        if reservoir_column != 0:
            raise ValueError(
                "the measured calibration requires sealed Segment 1 "
                "(reservoir_column=0)"
            )
        kwargs = self.simulator_kwargs(topology, reservoir_pressure_psi)
        nominal_charge = float(np.mean(np.asarray(reservoir_pressure_psi)))
        kwargs.update(overrides)
        sim = SoftArmSim(
            cfg=self.make_arm_config(),
            control_hz=control_hz,
            seed=seed,
            topology=topology,
            reservoir_column=reservoir_column,
            reservoir_pressure_psi=reservoir_pressure_psi,
            **kwargs,
        )
        sim.uses_robot_calibration = True
        # Segment-1 charge also changes the arm's effective stiffness. In
        # reservoir mode set_pre_inflation does not add pressure to the
        # absolute commands for Segments 2--4.
        sim.set_pre_inflation(nominal_charge)
        return sim
'''

# ----- Original embedded file: mujoco/soft_robotic_arm/evaluation.py -----
_EMBEDDED_FILES['mujoco/soft_robotic_arm/evaluation.py'] = r'''"""Deterministic circular-reference evaluation for student controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Controller(Protocol):
    """Controller interface used by :func:`evaluate_controller`."""

    def compute(
        self,
        t: float,
        obs: Mapping[str, Any],
        ref: NDArray[np.float64],
    ) -> ArrayLike:
        """Return S2--S4 setpoints; ``t`` equals ``obs['time']`` in seconds."""


@dataclass(frozen=True)
class CircularTrackingTask:
    """Shared trajectory and scoring settings for controller comparison.

    ``baseline_psi`` may be one scalar or three values for Segments 2--4. The
    plant settles at that command before its trajectory centre is measured.
    """

    control_hz: float = 100.0
    settle_s: float = 5.0
    track_s: float = 30.0
    radius_m: float = 0.007
    frequency_hz: float = 0.1
    baseline_psi: float | tuple[float, float, float] = (4.5, 4.5, 4.5)
    command_limit_psi: float = 9.0

    def __post_init__(self) -> None:
        positive = {
            "control_hz": self.control_hz,
            "track_s": self.track_s,
            "frequency_hz": self.frequency_hz,
            "command_limit_psi": self.command_limit_psi,
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if not np.isfinite(self.settle_s) or self.settle_s < 0.0:
            raise ValueError("settle_s must be nonnegative and finite")
        if not np.isfinite(self.radius_m) or self.radius_m <= 0.0:
            raise ValueError("radius_m must be positive and finite")
        baseline = np.asarray(self.baseline_psi, dtype=float)
        if baseline.ndim > 1 or baseline.size not in (1, 3):
            raise ValueError("baseline_psi must be scalar or shape (3,)")
        if not np.all(np.isfinite(baseline)) or np.any(baseline < 0.0):
            raise ValueError("baseline_psi must be finite and nonnegative")

    def baseline_command(self, max_pressure: float) -> NDArray[np.float64]:
        """Return the validated three-pressure baseline command."""
        baseline = np.asarray(self.baseline_psi, dtype=float)
        if baseline.ndim == 0:
            baseline = np.full(3, float(baseline))
        else:
            baseline = baseline.reshape(3).copy()
        if np.any(baseline > max_pressure):
            raise ValueError(
                f"baseline_psi must not exceed the model limit {max_pressure:g} psi"
            )
        return baseline

    @property
    def settle_steps(self) -> int:
        return int(round(self.settle_s * self.control_hz))

    @property
    def track_steps(self) -> int:
        return int(round(self.track_s * self.control_hz))


def make_reference(
    home: ArrayLike,
    t: float,
    task: CircularTrackingTask | None = None,
) -> NDArray[np.float64]:
    """Return the task's circular x-y reference with constant z."""
    task = task or CircularTrackingTask()
    centre = np.asarray(home, dtype=float)
    if centre.shape != (3,) or not np.all(np.isfinite(centre)):
        raise ValueError("home must be a finite vector with shape (3,)")
    if not np.isfinite(t):
        raise ValueError("t must be finite")
    # Start on the -x side to preserve the physical experiment convention.
    angle = 2.0 * np.pi * task.frequency_hz * float(t) + np.pi
    ref = centre.copy()
    ref[0] += task.radius_m * np.cos(angle)
    ref[1] += task.radius_m * np.sin(angle)
    return ref


@dataclass(frozen=True)
class TrackingResult:
    """Metrics and sampled signals from one tracking evaluation."""

    rmse_mm: float
    max_error_mm: float
    phase_lag_s: float
    effort_psi: float
    home: NDArray[np.float64]
    times: NDArray[np.float64]
    tips: NDArray[np.float64]
    references: NDArray[np.float64]
    commands: NDArray[np.float64]
    task: CircularTrackingTask

    def as_dict(self) -> dict[str, Any]:
        """Return metrics plus copies of sampled arrays."""
        return {
            "rmse_mm": self.rmse_mm,
            "max_error_mm": self.max_error_mm,
            "phase_lag_s": self.phase_lag_s,
            "effort_psi": self.effort_psi,
            "home": self.home.copy(),
            "times": self.times.copy(),
            "tips": self.tips.copy(),
            "references": self.references.copy(),
            "commands": self.commands.copy(),
        }

    def plot(self, label: str = "Controller"):
        """Plot path, error, and commands; imports Matplotlib only on demand."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - dependency corruption
            raise ImportError(
                "plotting requires Matplotlib; reinstall `soft-robotic-arm`"
            ) from exc

        lateral_error = np.linalg.norm(
            self.tips[:, :2] - self.references[:, :2], axis=1
        ) * 1000.0
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        fig.suptitle(
            f"{label} | RMSE {self.rmse_mm:.1f} mm · "
            f"lag {self.phase_lag_s:.2f} s · effort {self.effort_psi:.2f} psi"
        )

        ax = axes[0]
        ax.plot(
            self.references[:, 0] * 100.0,
            self.references[:, 1] * 100.0,
            "--",
            color="gray",
            lw=1,
            label="Reference",
        )
        ax.plot(self.tips[:, 0] * 100.0, self.tips[:, 1] * 100.0, label="Tip")
        ax.plot(self.home[0] * 100.0, self.home[1] * 100.0, "k+", ms=10)
        ax.set(xlabel="x [cm]", ylabel="y [cm]", title="Tip path in x-y")
        ax.set_aspect("equal")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.plot(self.times, lateral_error, lw=1)
        ax.axhline(
            self.rmse_mm,
            color="tab:orange",
            ls="--",
            label=f"RMSE {self.rmse_mm:.1f} mm",
        )
        ax.set(
            xlabel="Tracking time [s]",
            ylabel="Lateral error [mm]",
            title="Lateral tracking error",
        )
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[2]
        for index, name in enumerate(("S2", "S3", "S4")):
            ax.plot(self.times, self.commands[:, index], lw=1, label=name)
        baseline = self.task.baseline_command(np.inf)
        for value in np.unique(baseline):
            ax.axhline(value, color="gray", ls=":", lw=1)
        ax.set(
            xlabel="Tracking time [s]",
            ylabel="Pressure [psi]",
            title="Commanded pressures",
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig, axes


def _controller_command(
    controller: Controller,
    t: float,
    obs: Mapping[str, Any],
    ref: NDArray[np.float64],
    max_pressure: float,
) -> NDArray[np.float64]:
    command = np.asarray(controller.compute(t, obs, ref), dtype=float)
    if command.shape != (3,):
        raise ValueError(
            "controller.compute(t, obs, ref) must return shape (3,) "
            "for Segments 2, 3, and 4"
        )
    if not np.all(np.isfinite(command)):
        raise ValueError("controller command must contain only finite values")
    return np.clip(command, 0.0, max_pressure)


def _phase_lag_seconds(
    reference: ArrayLike,
    measured: ArrayLike,
    sample_hz: float,
    max_lag_s: float | None = None,
    min_amplitude_ratio: float = 0.01,
) -> float:
    """Estimate lag by cross-correlation; delayed measurements are positive.

    Lag is reported as zero when measured motion is negligible relative to the
    reference, because cross-correlating sensor drift has no physical meaning.
    """
    ref = np.asarray(reference, dtype=float)
    signal = np.asarray(measured, dtype=float)
    if ref.ndim != 1 or signal.shape != ref.shape or ref.size == 0:
        raise ValueError("reference and measured must be nonempty vectors of equal shape")
    if not np.isfinite(sample_hz) or sample_hz <= 0.0:
        raise ValueError("sample_hz must be positive and finite")
    if max_lag_s is not None and (
        not np.isfinite(max_lag_s) or max_lag_s <= 0.0
    ):
        raise ValueError("max_lag_s must be positive and finite")
    if not np.isfinite(min_amplitude_ratio) or min_amplitude_ratio < 0.0:
        raise ValueError("min_amplitude_ratio must be nonnegative and finite")
    ref = ref - np.mean(ref)
    signal = signal - np.mean(signal)
    ref_rms = float(np.sqrt(np.mean(ref**2)))
    signal_rms = float(np.sqrt(np.mean(signal**2)))
    if (
        np.isclose(ref_rms, 0.0)
        or signal_rms < min_amplitude_ratio * ref_rms
    ):
        return 0.0
    correlation = np.correlate(signal, ref, mode="full")
    lags = np.arange(-len(ref) + 1, len(ref))
    if max_lag_s is not None:
        max_lag_samples = int(round(max_lag_s * sample_hz))
        selected = np.abs(lags) <= max_lag_samples
        correlation = correlation[selected]
        lags = lags[selected]
    lag_samples = int(lags[np.argmax(correlation)])
    return float(lag_samples / sample_hz)


def evaluate_controller(
    controller: Controller,
    *,
    task: CircularTrackingTask | None = None,
    sim=None,
) -> TrackingResult:
    """Run the common circular task and return deterministic metrics/signals.

    The simulator first settles at ``task.baseline_psi``. Its resulting tip
    position becomes the circle centre, which avoids scoring initial transient
    motion caused by the charged Segment-1 reservoir. Controller time is the
    monotonic plant clock (and always equals ``obs['time']``); stored result
    times and reference-generation times start at zero for the tracking phase.
    """
    task = task or CircularTrackingTask()
    if sim is None:
        from . import make_calibrated_sim

        sim = make_calibrated_sim(control_hz=task.control_hz, seed=0)
    expected_dt = 1.0 / task.control_hz
    if not np.isclose(sim.control_dt, expected_dt, rtol=0.0, atol=1e-12):
        raise ValueError("sim control rate must equal task.control_hz")

    command_limit = min(float(task.command_limit_psi), float(sim.cfg.p_max))
    baseline = task.baseline_command(command_limit)
    obs = sim.reset()
    for _ in range(task.settle_steps):
        obs = sim.step(baseline)
    home = np.asarray(obs["tip_pos"], dtype=float).copy()

    times = np.arange(task.track_steps, dtype=float) / task.control_hz
    tips = np.empty((task.track_steps, 3), dtype=float)
    refs = np.empty_like(tips)
    commands = np.empty((task.track_steps, 3), dtype=float)
    for index, t in enumerate(times):
        ref = make_reference(home, t, task)
        # Controller time matches the monotonic plant clock used on hardware;
        # ``t`` remains tracking-relative for trajectory generation and plots.
        command = _controller_command(
            controller, float(obs["time"]), obs, ref, command_limit
        )
        obs = sim.step(command)
        tips[index] = obs["tip_pos"]
        refs[index] = ref
        commands[index] = command

    lateral_error_mm = np.linalg.norm(tips[:, :2] - refs[:, :2], axis=1) * 1000.0
    rmse_mm = float(np.sqrt(np.mean(lateral_error_mm**2)))
    max_error_mm = float(np.max(lateral_error_mm))
    effort_psi = float(np.sqrt(np.mean((commands - baseline) ** 2)))

    phase_lag_s = _phase_lag_seconds(
        refs[:, 1],
        tips[:, 1],
        task.control_hz,
        max_lag_s=0.5 / task.frequency_hz,
    )

    return TrackingResult(
        rmse_mm=rmse_mm,
        max_error_mm=max_error_mm,
        phase_lag_s=phase_lag_s,
        effort_psi=effort_psi,
        home=home,
        times=times,
        tips=tips,
        references=refs,
        commands=commands,
        task=task,
    )
'''

# ----- Original embedded file: mujoco/soft_robotic_arm/model.py -----
_EMBEDDED_FILES['mujoco/soft_robotic_arm/model.py'] = r'''"""
Canonical MJCF model generator for the fabric pneumatic soft robotic arm.

Architecture
------------
Think of it as 4 buildings arranged at the corners of a square,
each building having 5 floors:

    N (col 1)
    |
W --+-- E (col 0)   <-- square cross-section, viewed from above
    |
    S (col 3)

  col 0: East  (+x, phi=  0 deg)
  col 1: North (+y, phi= 90 deg)
  col 2: West  (-x, phi=180 deg)
  col 3: South (-y, phi=270 deg)

Each column has 5 floor levels (pouches) stacked vertically.
Pressurising a column elongates that side -> arm bends toward that
column's direction.

The calibrated runtime seals column 0 as the five-pouch reservoir and accepts
three pressure commands for columns 1--3.  The full 4 x 5 pressure matrix is
kept internally for mechanics and calibration replay.
Max pressure:  11.0 psi.

Kinematic chain: 5 nested MuJoCo bodies (one per floor level), each with
  - slide joint  (ext{k})  : axial extension/compression of that level
  - hinge joint  (bx{k})   : bending about X
  - hinge joint  (by{k})   : bending about Y
Total DOF: 15.

The wrapper (simulator.SoftArmSim) maps P -> per-level bending
moments + axial forces written to data.qfrc_applied every physics step.
"""

from dataclasses import dataclass, asdict
import json
import numpy as np


@dataclass
class ArmConfig:
    # --- structure ---
    n_segments: int = 4           # pneumatic columns (the "buildings")
    n_pouches: int = 5            # floor levels per column (the "floors")
    seg_azimuth0_deg: float = 0.0 # azimuth of column 0 [deg]

    # --- geometry (measured/calibrated against the physical robot) ---
    length: float = 0.296         # total arm length at rest [m]
    col_offset: float = 0.028     # column axis distance from arm centre [m]
    col_radius: float = 0.018     # column outer radius [m]
    mass: float = 0.35            # total moving mass: fabric + fittings [kg]
    tip_mass: float = 0.08        # tip OptiTrack marker frame [kg]
    tip_arm: float = 0.07         # marker cross half-length [m]
    hang_down: bool = True        # arm hangs downward from mount plate

    # --- pressure -> wrench mapping ---
    # Bending moment at level k from column s:
    #   M[k] = pressure_gain * moment_arm * P[s,k] * col_direction[s]
    moment_arm: float = 0.028     # = col_offset [m]
    pressure_gain: float = 0.1273999973  # [N/psi] bending force per column/level
    extension_gain: float = 0.0918534967 # [N/psi] axial force per column/level

    # --- passive mechanical properties (at zero pre-inflation) ---
    base_stiffness: float = 0.4168449461  # [N*m/rad] per bending joint
    base_damping: float = 0.3629226883    # [N*m*s/rad]
    axial_stiffness: float = 934.2301025  # [N/m] per level slide
    axial_damping: float = 61.50955915    # [N*s/m]
    # stiffness scales with pre-inflation: k = k0 * (1 + c*P_pre)
    stiffness_per_psi: float = 0.0008948236

    # --- pneumatics ---
    p_max: float = 11.0           # [psi] max pouch pressure
    tau_pneumatic: float = 0.6    # [s] first-order fill/vent time constant

    # --- simulation ---
    timestep: float = 0.001       # [s] physics dt

    # --- derived ---------------------------------------------------------
    @property
    def n_channels(self) -> int:
        return self.n_segments * self.n_pouches

    def level_height(self) -> float:
        """Height of each floor level [m]."""
        return self.length / self.n_pouches

    def col_azimuths(self) -> np.ndarray:
        """Azimuth of each column [rad], shape (n_segments,).
        Default: [0, pi/2, pi, 3pi/2] for East/North/West/South."""
        return np.deg2rad(self.seg_azimuth0_deg
                          + 360.0 / self.n_segments * np.arange(self.n_segments))

    def azimuths(self) -> np.ndarray:
        """Alias for col_azimuths() — API compatibility."""
        return self.col_azimuths()

    def to_json(self, path: str) -> None:
        """Serialise all config fields to a JSON file."""
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "ArmConfig":
        """Load an ArmConfig from a JSON file produced by to_json().

        Unknown keys are rejected so stale parameter files cannot silently
        select a different physical model.
        """
        with open(path) as f:
            data = json.load(f)
        import dataclasses
        valid_keys = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data).difference(valid_keys)
        if unknown:
            raise ValueError(f"unknown ArmConfig keys: {sorted(unknown)}")
        return cls(**data)


def build_arm_xml(cfg: ArmConfig) -> str:
    """Return an MJCF string for the 4-column × 5-level soft arm."""
    h = cfg.level_height()
    n_levels = cfg.n_pouches           # 5 vertical bodies
    link_mass = cfg.mass / n_levels    # mass per level body
    zdir = -1.0 if cfg.hang_down else 1.0

    col_phis = cfg.col_azimuths()      # (4,)
    # One color per column so it's visually obvious which column is which
    col_colors = [
        "0.92 0.55 0.08 1",  # col 0 East  : orange
        "0.10 0.68 0.18 1",  # col 1 North : green
        "0.82 0.18 0.08 1",  # col 2 West  : red
        "0.08 0.28 0.90 1",  # col 3 South : blue
    ]
    disc_r = cfg.col_offset + cfg.col_radius + 0.003  # connector ring radius

    body_xml = ""
    indent = "      "   # 6 spaces, inside mount body

    for k in range(n_levels):
        # Level k's body position is relative to its parent body:
        #   level 0 is at the mount body origin (z=0)
        #   every subsequent level is one step further down (inside previous body)
        offset = 0.0 if k == 0 else zdir * h
        body_xml += f'{indent}<body name="level{k}" pos="0 0 {offset:.6f}">\n'

        # Axial slide DOF
        body_xml += (
            f'{indent}  <joint name="ext{k}" type="slide" axis="0 0 {zdir:g}" '
            f'stiffness="{cfg.axial_stiffness}" damping="{cfg.axial_damping}" '
            f'springref="0" range="-0.005 0.030"/>\n'
        )
        # 2-DOF bending (universal joint)
        body_xml += (
            f'{indent}  <joint name="bx{k}" type="hinge" axis="1 0 0" '
            f'damping="{cfg.base_damping}" stiffness="{cfg.base_stiffness}" springref="0"/>\n'
            f'{indent}  <joint name="by{k}" type="hinge" axis="0 1 0" '
            f'damping="{cfg.base_damping}" stiffness="{cfg.base_stiffness}" springref="0"/>\n'
        )

        # Rigid connector ring at the top of this level (between levels)
        body_xml += (
            f'{indent}  <geom name="ring{k}" type="cylinder" pos="0 0 0" '
            f'size="{disc_r:.4f} 0.0025" mass="0.006" '
            f'rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>\n'
        )

        # 4 column capsules (coloured by segment)
        col_mass = link_mass * 0.85 / cfg.n_segments
        for s, phi in enumerate(col_phis):
            cx = cfg.col_offset * np.cos(phi)
            cy = cfg.col_offset * np.sin(phi)
            body_xml += (
                f'{indent}  <geom name="col{s}_l{k}" type="capsule" '
                f'fromto="{cx:.5f} {cy:.5f} 0 {cx:.5f} {cy:.5f} {zdir * h:.5f}" '
                f'size="{cfg.col_radius:.4f}" mass="{col_mass:.6f}" '
                f'rgba="{col_colors[s]}" contype="0" conaffinity="0"/>\n'
            )

        # Thin central structural core
        body_xml += (
            f'{indent}  <geom name="core{k}" type="cylinder" '
            f'pos="0 0 {zdir * h * 0.5:.5f}" '
            f'size="0.005 {h * 0.48:.5f}" mass="{link_mass * 0.15:.6f}" '
            f'rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>\n'
        )

        indent += "  "   # next body will be nested inside this one

    # ── Tip disc + OptiTrack marker frame ─────────────────────────────────
    a = cfg.tip_arm
    body_xml += (
        f'{indent}<body name="tip_disc" pos="0 0 {zdir * h:.6f}">\n'
        f'{indent}  <geom name="tip_ring" type="cylinder" pos="0 0 0" '
        f'size="{disc_r:.4f} 0.0025" mass="0.010" '
        f'rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>\n'
        f'{indent}  <body name="tip_frame" pos="0 0 {zdir * 0.012:.6f}">\n'
        f'{indent}    <geom name="tip_bar_x" type="capsule" '
        f'fromto="-{a} 0 0 {a} 0 0" size="0.004" '
        f'mass="{cfg.tip_mass * 0.30:.4f}" rgba="0.12 0.12 0.14 1" '
        f'contype="0" conaffinity="0"/>\n'
        f'{indent}    <geom name="tip_bar_y" type="capsule" '
        f'fromto="0 -{a} 0 0 {a} 0" size="0.004" '
        f'mass="{cfg.tip_mass * 0.30:.4f}" rgba="0.12 0.12 0.14 1" '
        f'contype="0" conaffinity="0"/>\n'
        f'{indent}    <geom name="tip_ball_c" type="sphere" pos="0 0 0" '
        f'size="0.007" mass="{cfg.tip_mass * 0.40:.4f}" '
        f'rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>\n'
        f'{indent}    <geom name="tip_ball_px" type="sphere" pos="{a} 0 0" '
        f'size="0.005" mass="0.001" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>\n'
        f'{indent}    <geom name="tip_ball_nx" type="sphere" pos="-{a} 0 0" '
        f'size="0.005" mass="0.001" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>\n'
        f'{indent}    <geom name="tip_ball_py" type="sphere" pos="0 {a} 0" '
        f'size="0.005" mass="0.001" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>\n'
        f'{indent}    <geom name="tip_ball_ny" type="sphere" pos="0 -{a} 0" '
        f'size="0.005" mass="0.001" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>\n'
        f'{indent}    <site name="tip" pos="0 0 0" size="0.007" rgba="0.1 0.9 0.3 1"/>\n'
        f'{indent}  </body>\n'
        f'{indent}</body>\n'
    )

    # Close all level bodies (deepest first)
    for k in range(n_levels, 0, -1):
        ind = "      " + "  " * (k - 1)
        body_xml += f"{ind}</body>\n"

    mount_z = cfg.length + 0.28 if cfg.hang_down else 0.05

    xml = f"""<mujoco model="fabric_soft_arm">
  <option timestep="{cfg.timestep}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.45 0.45 0.48" diffuse="0.7 0.7 0.7" specular="0.1 0.1 0.1"/>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.18 0.20 0.24" rgb2="0.24 0.26 0.30"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.08"/>
    <material name="mount_wood" rgba="0.62 0.48 0.30 1"/>
    <material name="post_metal" rgba="0.14 0.14 0.16 1"/>
  </asset>
  <worldbody>
    <light pos="0.0 -0.8 1.8" dir="0.0 0.5 -1" diffuse="0.6 0.6 0.65" specular="0.2 0.2 0.2"/>
    <light pos="0.6 0.4 1.5" dir="-0.4 -0.3 -1" diffuse="0.4 0.4 0.45" specular="0.1 0.1 0.1"/>
    <geom name="floor" type="plane" size="2.0 2.0 0.05" material="grid"/>
    <body name="mount" pos="0 0 {mount_z:.4f}">
      <!-- Plywood mount plate (~15x15 cm) -->
      <geom name="mount_plate" type="box" size="0.150 0.150 0.009"
            material="mount_wood" contype="0" conaffinity="0"/>
      <!-- 4 aluminium extrusion posts at corners -->
      <geom name="post_fl" type="cylinder" fromto="-0.10 -0.10 0 -0.10 -0.10 0.30"
            size="0.008" material="post_metal" contype="0" conaffinity="0"/>
      <geom name="post_fr" type="cylinder" fromto=" 0.10 -0.10 0  0.10 -0.10 0.30"
            size="0.008" material="post_metal" contype="0" conaffinity="0"/>
      <geom name="post_bl" type="cylinder" fromto="-0.10  0.10 0 -0.10  0.10 0.30"
            size="0.008" material="post_metal" contype="0" conaffinity="0"/>
      <geom name="post_br" type="cylinder" fromto=" 0.10  0.10 0  0.10  0.10 0.30"
            size="0.008" material="post_metal" contype="0" conaffinity="0"/>
      <!-- Top connector disc (mount -> arm) -->
      <geom name="mount_disc" type="cylinder" pos="0 0 -0.003"
            size="{disc_r:.4f} 0.003" mass="0.010"
            rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
{body_xml}    </body>
  </worldbody>
  <sensor>
    <framepos name="tip_pos" objtype="site" objname="tip"/>
    <framequat name="tip_quat" objtype="site" objname="tip"/>
    <framelinvel name="tip_vel" objtype="site" objname="tip"/>
  </sensor>
</mujoco>
"""
    return xml


if __name__ == "__main__":
    import mujoco

    cfg = ArmConfig()
    xml = build_arm_xml(cfg)
    model = mujoco.MjModel.from_xml_string(xml)
    print(f"Model OK: {model.nq} DoF, {model.nbody} bodies, "
          f"{cfg.n_channels} pressure channels ({cfg.n_segments} cols × {cfg.n_pouches} levels)")
    print(f"Arm: length={cfg.length*100:.0f} cm, "
          f"col_offset={cfg.col_offset*100:.1f} cm, "
          f"col_radius={cfg.col_radius*100:.1f} cm, "
          f"p_max={cfg.p_max:.1f} psi")
'''

# ----- Original embedded file: mujoco/soft_robotic_arm/simulator.py -----
_EMBEDDED_FILES['mujoco/soft_robotic_arm/simulator.py'] = r'''"""
SoftArmSim — MuJoCo digital twin of the fabric pneumatic soft arm.

Architecture: one sealed five-pouch Segment-1 reservoir plus three actively
regulated columns (Segments 2--4), across five floor levels.

    P[s, k] = pressure [psi] in column s (0=East, 1=North, 2=West, 3=South)
              at floor level k (0=top, 4=bottom).

Columns are at azimuths [0, 90, 180, 270] deg.  Pressurising column s at
azimuth phi_s elongates that side of the arm, bending the tip toward phi_s.

Usage
-----
    sim = SoftArmSim()                    # calibrated parallel robot, 2 psi charge
    obs = sim.step([3.0, 2.0, 1.0])       # Segment 2, 3, and 4 setpoints
    obs["tip_pos"]           # (3,) tip position [m]
    obs["pouch_pressures"]   # (4, 5) simulated sensor readings [psi]

The packaged calibration supplies all default mechanics, actuator, sensor,
and reservoir parameters. The measured public ``step()`` accepts exactly a
three-vector of absolute pressure setpoints for Segments 2--4. The coursework
simulator accepts either four segment pressures or a 4-by-5 pouch matrix.

Reservoir topology
------------------
The default ``topology="parallel"`` treats the five Segment-1 pouches as
independent sealed reservoirs.  ``topology="coupled"`` selects the calibrated
common-manifold response.  Observations include ``reservoir_pressures`` (5,)
and ``actuator_pressures`` (3,).  The sealed-pouch response is an empirical
deformation/sensor approximation; the calibrated slow charge/leak state may
feed the force law while the instantaneous deformation term is sensor-only.

Design notes
------------
* One control tick = 0.01 s (100 Hz), internally substeps at cfg.timestep (1 ms).
* Pneumatic response: optional static gain/bias and transport delay followed by
  a first-order filter (tau_pneumatic).
* Pressure → wrench, per level k: its 4 columns at azimuths phi_s produce
  bending moment  M[k] = gain * sum_s P[s,k] * (-sin phi_s, cos phi_s)
  applied to level k's bending joints, plus axial force
  f[k] = ext_gain * sum_s P[s,k]  on the level's slide DOF.
* Pre-inflation: scales joint stiffness/damping (symmetric → stiffness modulation).
* Sensor model (parallel topology): measured pressure = actual + curvature
  coupling (arm bending toward col s squeezes its pouches) + extension + noise.
"""

import csv
from collections import deque
from pathlib import Path

import numpy as np
import mujoco

from .model import ArmConfig, build_arm_xml


class SoftArmSim:
    def __init__(self, cfg: ArmConfig | None = None, control_hz: float = 100.0,
                 sensor_noise_psi: float | None = None,
                 curvature_coupling: float | np.ndarray | None = None,
                 extension_coupling: float | np.ndarray | None = None,
                 seed: int | None = 0, topology: str = "parallel",
                 reservoir_column: int | None = None,
                 reservoir_pressure_psi: float | np.ndarray | None = None,
                 actuator_delay_s: float | None = None,
                 actuator_pressure_gain: float | np.ndarray | None = None,
                 actuator_pressure_bias_psi: float | np.ndarray | None = None,
                 reservoir_charge_gain: float | np.ndarray | None = None,
                 reservoir_charge_bias_psi: float | np.ndarray | None = None,
                 reservoir_leak_tau_s: float | np.ndarray | None = None,
                 reservoir_fast_relaxation_fraction: float | np.ndarray | None = None,
                 reservoir_fast_relaxation_tau_s: float | np.ndarray | None = None,
                 reservoir_relaxation_delay_s: float | None = None,
                 reservoir_equalization: float | None = None,
                 reservoir_response_tau_s: float | None = None,
                 reservoir_force_feedback: bool | None = None,
                 strict_segment_commands: bool = False):
        topology = str(topology).lower()
        if topology not in ("parallel", "coupled"):
            raise ValueError("topology must be 'parallel' or 'coupled'")

        # Supplying no ArmConfig means "the physical robot": load every
        # fitted parameter and seal Segment 1.  Explicit ArmConfig instances
        # are reserved for the low-level mechanics fitter and focused tests.
        canonical_runtime = cfg is None
        calibrated: dict = {}
        if canonical_runtime:
            from .calibration import RobotCalibration

            calibration = RobotCalibration.load()
            cfg = calibration.make_arm_config()
            if reservoir_pressure_psi is None:
                reservoir_pressure_psi = 2.0
            if reservoir_column is None:
                reservoir_column = 0
            if reservoir_column != 0:
                raise ValueError(
                    "the robot calibration requires sealed Segment 1 "
                    "(reservoir_column=0)"
                )
            calibrated = calibration.simulator_kwargs(
                topology, reservoir_pressure_psi
            )
        elif reservoir_pressure_psi is None:
            reservoir_pressure_psi = 0.0

        def resolved(value, key: str, raw_default):
            if value is not None:
                return value
            return calibrated.get(key, raw_default)

        sensor_noise_psi = resolved(sensor_noise_psi, "sensor_noise_psi", 0.0)
        curvature_coupling = resolved(
            curvature_coupling, "curvature_coupling", 0.0
        )
        extension_coupling = resolved(
            extension_coupling, "extension_coupling", 0.0
        )
        actuator_delay_s = resolved(actuator_delay_s, "actuator_delay_s", 0.0)
        actuator_pressure_gain = resolved(
            actuator_pressure_gain, "actuator_pressure_gain", 1.0
        )
        actuator_pressure_bias_psi = resolved(
            actuator_pressure_bias_psi, "actuator_pressure_bias_psi", 0.0
        )
        reservoir_charge_gain = resolved(
            reservoir_charge_gain, "reservoir_charge_gain", 1.0
        )
        reservoir_charge_bias_psi = resolved(
            reservoir_charge_bias_psi, "reservoir_charge_bias_psi", 0.0
        )
        reservoir_leak_tau_s = resolved(
            reservoir_leak_tau_s, "reservoir_leak_tau_s", np.inf
        )
        reservoir_fast_relaxation_fraction = resolved(
            reservoir_fast_relaxation_fraction,
            "reservoir_fast_relaxation_fraction",
            0.0,
        )
        reservoir_fast_relaxation_tau_s = resolved(
            reservoir_fast_relaxation_tau_s,
            "reservoir_fast_relaxation_tau_s",
            1.0,
        )
        reservoir_relaxation_delay_s = resolved(
            reservoir_relaxation_delay_s,
            "reservoir_relaxation_delay_s",
            0.0,
        )
        reservoir_equalization = resolved(
            reservoir_equalization, "reservoir_equalization", 0.0
        )
        reservoir_response_tau_s = resolved(
            reservoir_response_tau_s, "reservoir_response_tau_s", 0.0
        )
        reservoir_force_feedback = resolved(
            reservoir_force_feedback, "reservoir_force_feedback", False
        )

        self.cfg = cfg
        self.topology = topology
        self.uses_robot_calibration = canonical_runtime
        self.strict_segment_commands = bool(strict_segment_commands)
        if self.strict_segment_commands and reservoir_column is not None:
            raise ValueError(
                "strict four-segment commands require reservoir_column=None"
            )
        self.control_dt = 1.0 / control_hz
        self.n_sub_steps = max(1, round(self.control_dt / self.cfg.timestep))
        self.sensor_noise = float(sensor_noise_psi)
        if not np.isfinite(self.sensor_noise) or self.sensor_noise < 0.0:
            raise ValueError("sensor_noise_psi must be finite and nonnegative")
        self.curvature_coupling = self._per_pouch_parameter(
            curvature_coupling, "curvature_coupling"
        )
        self.extension_coupling = self._per_pouch_parameter(
            extension_coupling, "extension_coupling"
        )
        self.rng = np.random.default_rng(seed)

        delay = float(actuator_delay_s)
        if not np.isfinite(delay) or delay < 0.0:
            raise ValueError("actuator_delay_s must be finite and nonnegative")
        self.actuator_delay_s = delay
        self.actuator_delay_steps = int(round(delay / self.control_dt))
        self.actuator_pressure_gain = self._per_column_parameter(
            actuator_pressure_gain,
            "actuator_pressure_gain",
            reservoir_column,
            fill=1.0,
        )
        if np.any(self.actuator_pressure_gain <= 0.0):
            raise ValueError("actuator_pressure_gain must be positive")
        self.actuator_pressure_bias = self._per_column_parameter(
            actuator_pressure_bias_psi,
            "actuator_pressure_bias_psi",
            reservoir_column,
            fill=0.0,
        )
        self._actuator_delay_queue: deque[np.ndarray] = deque()
        for _ in range(self.actuator_delay_steps):
            self._actuator_delay_queue.append(
                np.zeros((self.cfg.n_segments, self.cfg.n_pouches))
            )

        self.reservoir_charge_gain = self._per_pouch_parameter(
            reservoir_charge_gain, "reservoir_charge_gain"
        )
        self.reservoir_charge_bias = self._per_pouch_parameter(
            reservoir_charge_bias_psi, "reservoir_charge_bias_psi"
        )
        if np.any(self.reservoir_charge_gain <= 0.0):
            raise ValueError("reservoir_charge_gain must be positive")
        self.reservoir_leak_tau = self._per_pouch_parameter(
            reservoir_leak_tau_s,
            "reservoir_leak_tau_s",
            allow_infinite=True,
        )
        if np.any(self.reservoir_leak_tau <= 0.0):
            raise ValueError("reservoir_leak_tau_s must be positive")
        self.reservoir_fast_relaxation_fraction = self._per_pouch_parameter(
            reservoir_fast_relaxation_fraction,
            "reservoir_fast_relaxation_fraction",
        )
        if np.any((self.reservoir_fast_relaxation_fraction < 0.0)
                  | (self.reservoir_fast_relaxation_fraction > 1.0)):
            raise ValueError(
                "reservoir_fast_relaxation_fraction must lie in [0, 1]"
            )
        self.reservoir_fast_relaxation_tau = self._per_pouch_parameter(
            reservoir_fast_relaxation_tau_s,
            "reservoir_fast_relaxation_tau_s",
            allow_infinite=True,
        )
        if np.any(self.reservoir_fast_relaxation_tau <= 0.0):
            raise ValueError("reservoir_fast_relaxation_tau_s must be positive")
        self.reservoir_relaxation_delay = float(reservoir_relaxation_delay_s)
        if (not np.isfinite(self.reservoir_relaxation_delay)
                or self.reservoir_relaxation_delay < 0.0):
            raise ValueError(
                "reservoir_relaxation_delay_s must be finite and nonnegative"
            )
        self.reservoir_equalization = float(reservoir_equalization)
        if (not np.isfinite(self.reservoir_equalization)
                or not 0.0 <= self.reservoir_equalization <= 1.0):
            raise ValueError("reservoir_equalization must lie in [0, 1]")
        self.reservoir_response_tau = float(reservoir_response_tau_s)
        if (not np.isfinite(self.reservoir_response_tau)
                or self.reservoir_response_tau < 0.0):
            raise ValueError(
                "reservoir_response_tau_s must be finite and nonnegative"
            )
        self.reservoir_force_feedback = bool(reservoir_force_feedback)

        self.model = mujoco.MjModel.from_xml_string(build_arm_xml(self.cfg))
        self.data = mujoco.MjData(self.model)

        cfg = self.cfg

        # ── DOF lookup ────────────────────────────────────────────────────
        def dof(name):
            j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            return self.model.jnt_dofadr[j]

        # One slide DOF per floor level (ext0 … ext4)
        self.ext_dofs = np.array([dof(f"ext{k}") for k in range(cfg.n_pouches)])

        # One (bx, by) hinge pair per floor level (bx0/by0 … bx4/by4)
        self.bend_dofs = np.array(
            [(dof(f"bx{k}"), dof(f"by{k}")) for k in range(cfg.n_pouches)]
        )  # shape (n_pouches, 2)

        self._base_stiffness = self.model.jnt_stiffness.copy()
        self._base_damping = self.model.dof_damping.copy()

        # ── Column bending axes ───────────────────────────────────────────
        # Column s at azimuth phi_s bends the arm about (-sin phi_s, cos phi_s).
        # Pressurising column s produces bending in that direction.
        phis = cfg.col_azimuths()  # (n_segments,)
        self.col_axes = np.stack([-np.sin(phis), np.cos(phis)], axis=1)  # (n_seg, 2)
        if cfg.hang_down:
            self.col_axes = -self.col_axes  # invert bending direction for downward arm

        # p_actual[s, k] = current pouch pressure in column s, floor k [psi]
        self.p_actual = np.zeros((cfg.n_segments, cfg.n_pouches))
        self.p_pre = 0.0

        # The calibrated topology charges one five-pouch column once and seals
        # it while the remaining three columns are actively regulated.
        self.reservoir_column: int | None = None
        self.reservoir_nominal_charge = np.zeros(cfg.n_pouches)
        self.reservoir_charge = np.zeros(cfg.n_pouches)
        self.reservoir_pressure = np.zeros(cfg.n_pouches)
        self._reservoir_reference_offset = np.zeros(cfg.n_pouches)
        self._reservoir_seal_time = 0.0
        if reservoir_column is not None:
            self.set_reservoir_pressure(reservoir_pressure_psi,
                                        column=reservoir_column)
        if canonical_runtime:
            self.set_pre_inflation(
                float(np.mean(np.asarray(reservoir_pressure_psi)))
            )
        mujoco.mj_forward(self.model, self.data)

        # ── Pressure logging ──────────────────────────────────────────────
        self._pressure_log: list[dict] = []   # [{time, p_cmd, p_actual}, ...]
        self._renderer = None

    def _per_pouch_parameter(self, value, name: str,
                             allow_infinite: bool = False) -> np.ndarray:
        """Return a scalar-or-five-value parameter as a validated array."""
        out = np.asarray(value, dtype=float)
        if out.ndim == 0:
            out = np.full(self.cfg.n_pouches, float(out))
        if out.shape != (self.cfg.n_pouches,):
            raise ValueError(
                f"{name} must be scalar or shape ({self.cfg.n_pouches},)"
            )
        valid = ~np.isnan(out) if allow_infinite else np.isfinite(out)
        if not np.all(valid):
            qualifier = "non-NaN" if allow_infinite else "finite"
            raise ValueError(f"{name} must contain only {qualifier} values")
        return out.copy()

    def _per_column_parameter(self, value, name: str,
                              reservoir_column: int | None,
                              fill: float) -> np.ndarray:
        """Expand scalar, four-column, or three-active-column parameters."""
        out = np.asarray(value, dtype=float)
        if out.ndim == 0:
            out = np.full(self.cfg.n_segments, float(out))
        elif out.shape == (self.cfg.n_segments - 1,) and reservoir_column is not None:
            if not 0 <= int(reservoir_column) < self.cfg.n_segments:
                raise ValueError(
                    f"reservoir_column must be in [0, {self.cfg.n_segments - 1}]"
                )
            expanded = np.full(self.cfg.n_segments, fill, dtype=float)
            active = np.arange(self.cfg.n_segments) != int(reservoir_column)
            expanded[active] = out
            out = expanded
        if out.shape != (self.cfg.n_segments,) or not np.all(np.isfinite(out)):
            raise ValueError(
                f"{name} must be finite and scalar, shape "
                f"({self.cfg.n_segments},), or shape ({self.cfg.n_segments - 1},) "
                "when a reservoir column is configured"
            )
        return out.copy()

    # ──────────────────────────────────────────────────────────── API ──────
    def reset(self, clear_log: bool = True) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        self.p_actual[:] = 0.0
        self._actuator_delay_queue.clear()
        for _ in range(self.actuator_delay_steps):
            self._actuator_delay_queue.append(
                np.zeros((self.cfg.n_segments, self.cfg.n_pouches))
            )
        if self.reservoir_column is not None:
            self._reservoir_seal_time = 0.0
            self.p_actual[self.reservoir_column] = self.reservoir_charge
            self.reservoir_pressure[:] = self.reservoir_charge
            self._reservoir_reference_offset = (
                self._deformation_pressure_offset()[self.reservoir_column]
            )
        mujoco.mj_forward(self.model, self.data)
        if clear_log:
            self._pressure_log.clear()
        return self.observe()

    def set_pre_inflation(self, p_pre_psi: float) -> None:
        """Stiffness-modulating pre-inflation applied to every pouch."""
        self.p_pre = float(np.clip(p_pre_psi, 0.0, self.cfg.p_max))
        scale = 1.0 + self.cfg.stiffness_per_psi * self.p_pre
        self.model.jnt_stiffness[:] = self._base_stiffness * scale
        self.model.dof_damping[:] = self._base_damping * np.sqrt(scale)

    @property
    def actuator_columns(self) -> np.ndarray:
        """Indices of actively commanded columns."""
        if self.reservoir_column is None:
            return np.arange(self.cfg.n_segments, dtype=int)
        return np.array([i for i in range(self.cfg.n_segments)
                         if i != self.reservoir_column], dtype=int)

    def set_reservoir_pressure(self, pressure_psi, column: int = 0) -> None:
        """Charge a five-pouch reservoir column and isolate it.

        ``pressure_psi`` may be a scalar or one value per pouch. Once set,
        commands for this column are ignored. Its pouch pressures vary with
        local deformation, approximating a fixed-gas sealed reservoir rather
        than a pressure source that clamps the column at the charge pressure.
        """
        if not 0 <= int(column) < self.cfg.n_segments:
            raise ValueError(
                f"reservoir column must be in [0, {self.cfg.n_segments - 1}]"
            )
        pressure = self._per_pouch_parameter(
            pressure_psi, "reservoir pressure"
        )
        self.reservoir_column = int(column)
        self._reservoir_seal_time = float(self.data.time)
        self.reservoir_nominal_charge = np.clip(
            pressure, 0.0, self.cfg.p_max
        )
        self.reservoir_charge = np.clip(
            self.reservoir_charge_gain * self.reservoir_nominal_charge
            + self.reservoir_charge_bias,
            0.0,
            self.cfg.p_max,
        )
        self._reservoir_reference_offset = (
            self._deformation_pressure_offset()[self.reservoir_column]
        )
        self.p_actual[self.reservoir_column] = self.reservoir_charge
        self.reservoir_pressure[:] = self.reservoir_charge

    def step(self, p_cmd_psi) -> dict:
        """Advance one control tick (100 Hz).

        The coursework interface accepts either one pressure per segment with
        shape ``(4,)`` or one pressure per pouch with shape ``(4, 5)``. Rows
        are Segments S1--S4 and columns are Pouches P1--P5. The measured
        calibration interface requires ``[S2, S3, S4]`` because S1 is sealed.
        """
        cfg = self.cfg
        p_cmd = np.asarray(p_cmd_psi, dtype=float)
        if not np.all(np.isfinite(p_cmd)):
            raise ValueError("pressure command must contain only finite values")

        if self.strict_segment_commands:
            segment_shape = (cfg.n_segments,)
            pouch_shape = (cfg.n_segments, cfg.n_pouches)
            if p_cmd.shape == segment_shape:
                p_cmd = np.tile(p_cmd[:, None], (1, cfg.n_pouches))
            elif p_cmd.shape != pouch_shape:
                raise ValueError(
                    "coursework pressure command must have shape (4,) for "
                    "S1--S4 or (4, 5) for every segment and pouch; "
                    f"got {p_cmd.shape}"
                )
        elif self.uses_robot_calibration:
            expected = (cfg.n_segments - 1,)
            if p_cmd.shape != expected:
                raise ValueError(
                    "calibrated pressure command must have shape (3,) for "
                    f"Segments 2, 3, and 4; got {p_cmd.shape}"
                )
            full = np.zeros((cfg.n_segments, cfg.n_pouches))
            full[self.actuator_columns] = p_cmd[:, None]
            p_cmd = full
        elif p_cmd.ndim == 1:
            if p_cmd.size == cfg.n_channels:
                # flat → reshape
                p_cmd = p_cmd.reshape(cfg.n_segments, cfg.n_pouches)
            elif (self.reservoir_column is not None
                  and p_cmd.size == cfg.n_segments - 1):
                # Three controller outputs -> the non-reservoir columns.
                full = np.zeros((cfg.n_segments, cfg.n_pouches))
                full[self.actuator_columns] = p_cmd[:, None]
                p_cmd = full
            elif p_cmd.size == cfg.n_segments:
                # one value per column → broadcast to all floors
                p_cmd = np.tile(p_cmd[:, None], (1, cfg.n_pouches))
            elif p_cmd.size == cfg.n_pouches:
                # one value per floor → broadcast to all columns
                p_cmd = np.tile(p_cmd[None, :], (cfg.n_segments, 1))

        p_cmd = p_cmd.reshape(cfg.n_segments, cfg.n_pouches)
        if self.reservoir_column is None:
            p_cmd = np.clip(p_cmd + self.p_pre, 0.0, cfg.p_max)
        else:
            p_cmd = np.clip(p_cmd, 0.0, cfg.p_max)

        # Segment 1 is isolated after charging. It is not an
        # actuator and never tracks a tick-by-tick pressure command.
        if self.reservoir_column is not None:
            p_cmd[self.reservoir_column] = self.reservoir_nominal_charge

        # The experiment's desired setpoints passed through regulator gain,
        # offset, transport delay, and first-order chamber dynamics.  The
        # raw calibration paths can explicitly select identity/no-delay.
        p_target = p_cmd.copy()
        active = self.actuator_columns
        active_cmd = p_cmd[active]
        p_target[active] = np.clip(
            self.actuator_pressure_gain[active, None] * active_cmd
            + self.actuator_pressure_bias[active, None] * (active_cmd > 1e-9),
            0.0,
            cfg.p_max,
        )
        if self.actuator_delay_steps:
            self._actuator_delay_queue.append(p_target.copy())
            p_target = self._actuator_delay_queue.popleft()

        alpha = cfg.timestep / max(cfg.tau_pneumatic, cfg.timestep)
        for _ in range(self.n_sub_steps):
            if self.reservoir_column is None:
                self.p_actual += alpha * (p_target - self.p_actual)
            else:
                active = self.actuator_columns
                self.p_actual[active] += alpha * (
                    p_target[active] - self.p_actual[active]
                )
                self._update_sealed_reservoir()
            self._apply_pressure_wrench()
            mujoco.mj_step(self.model, self.data)

        # Synchronize the sealed pressure sample with the state returned by
        # observe(); the last substep advanced q after the in-loop update.
        if self.reservoir_column is not None:
            self._update_sealed_reservoir()

        # Log the commanded and actual pressures for this tick
        logged_cmd = p_cmd.copy()
        if self.reservoir_column is not None:
            # NaN is deliberate: a sealed pouch has no runtime command and a
            # full log must never be replayed as a regulator setpoint for it.
            logged_cmd[self.reservoir_column] = np.nan
        self._pressure_log.append({
            "time": self.data.time,
            "p_cmd": logged_cmd,
            "actuator_cmd": p_cmd[self.actuator_columns].mean(axis=1).copy(),
            "p_actual": self.p_actual.copy(),  # (4, 5) actual after pneumatic lag
        })

        return self.observe()

    def observe(self) -> dict:
        s = self.data.sensordata
        obs = {
            "time": self.data.time,
            "tip_pos": s[0:3].copy(),
            "tip_quat": s[3:7].copy(),
            "tip_vel": s[7:10].copy(),
            "pouch_pressures": self._pouch_sensors(),   # (n_seg, n_pouch)
            "p_actual": self.p_actual.copy(),
            "q": self.data.qpos.copy(),
        }
        obs["segment_pressures"] = obs["pouch_pressures"].mean(axis=1).copy()
        if self.reservoir_column is not None:
            obs["reservoir_pressures"] = (
                obs["pouch_pressures"][self.reservoir_column].copy()
            )
            obs["actuator_pressures"] = (
                obs["pouch_pressures"][self.actuator_columns].mean(axis=1).copy()
            )
            obs["actuator_columns"] = self.actuator_columns.copy()
        return obs

    # ──────────────────────────────────────────── pressure log access ──────
    def clear_pressure_log(self) -> None:
        """Discard recorded commands without changing the simulation state."""
        self._pressure_log.clear()

    def get_pressure_log(self) -> dict:
        """Return the pressure log as numpy arrays.

        Returns dict with:
          time      — (N,)       timestamps [s]
          p_cmd     — (N, 4, 5)  commanded pressures [psi]; the sealed row is
                                  NaN because it has no runtime command
          actuator_cmd — (N, 3) for replayable Segment 2--4 setpoints
          p_actual  — (N, 4, 5)  actual pouch pressures after pneumatic lag [psi]
        """
        if not self._pressure_log:
            empty = lambda *s: np.empty((0, *s))
            return {"time": np.array([]),
                    "p_cmd": empty(self.cfg.n_segments, self.cfg.n_pouches),
                    "actuator_cmd": empty(len(self.actuator_columns)),
                    "p_actual": empty(self.cfg.n_segments, self.cfg.n_pouches)}
        return {
            "time": np.array([r["time"] for r in self._pressure_log]),
            "p_cmd": np.array([r["p_cmd"] for r in self._pressure_log]),
            "actuator_cmd": np.array(
                [r["actuator_cmd"] for r in self._pressure_log]
            ),
            "p_actual": np.array([r["p_actual"] for r in self._pressure_log]),
        }

    def save_pressure_log(self, path: str | Path = "pressure_log.csv",
                          which: str = "p_cmd",
                          relative_time: bool = False) -> Path:
        """Export the pressure log as a flat CSV file.

        Parameters
        ----------
        path : str or Path
            Output file path.
        which : str
            'p_cmd' for per-pouch commanded pressures (default),
            'actuator_cmd' for one setpoint per active column, or 'p_actual'
            for pressures after pneumatic lag. With a reservoir a 'p_cmd' export
            omits sealed Segment 1 so it cannot be replayed as an air command.
        relative_time : bool
            If true, write the first retained sample at t=0. This is useful
            after ``clear_pressure_log()`` has removed a settling interval.

        CSV columns
        -----------
        Calibrated runtime: time plus Segments 2--4 (15 per-pouch values), or
        three values for ``which='actuator_cmd'``. Unsealed mechanics replay
        exports all 20 internal column-level values.
        """
        log = self.get_pressure_log()
        data = log[which]
        times = log["time"].copy()     # (N,)
        n = len(times)
        if relative_time and n:
            times -= times[0]
        header = ["time"]
        if which == "actuator_cmd":
            flat = data.reshape(n, -1)
            header.extend(f"col{s}" for s in self.actuator_columns)
        else:
            if which == "p_cmd" and self.reservoir_column is not None:
                # Export only replayable actuator setpoints.
                data = data[:, self.actuator_columns, :]
                columns = self.actuator_columns
            else:
                columns = np.arange(self.cfg.n_segments)
            flat = data.reshape(n, -1)
            for s in columns:
                for k in range(self.cfg.n_pouches):
                    header.append(f"col{s}_lv{k}")

        path = Path(path)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i in range(n):
                writer.writerow([f"{times[i]:.6f}"] +
                                [f"{v:.4f}" for v in flat[i]])
        print(f"Saved {n} pressure records to {path}")
        return path

    # ────────────────────────────────────────────────────── internals ──────
    def _apply_pressure_wrench(self) -> None:
        """Map (4×5) pouch pressures to generalised forces on 5 level joints."""
        cfg = self.cfg
        qf = self.data.qfrc_applied
        qf[:] = 0.0
        gain = cfg.pressure_gain * cfg.moment_arm

        # m[k] = gain × Σ_s p_actual[s,k] × col_axes[s]  →  shape (n_levels, 2)
        # p_actual.T: (n_pouches, n_segments)  ×  col_axes: (n_segments, 2)
        m = gain * (self.p_actual.T @ self.col_axes)   # (n_pouches, 2)

        for k in range(cfg.n_pouches):
            bx, by = self.bend_dofs[k]
            qf[bx] += m[k, 0]
            qf[by] += m[k, 1]
            # Symmetric inflation → axial extension of this floor level
            qf[self.ext_dofs[k]] += cfg.extension_gain * self.p_actual[:, k].sum()

    def _deformation_pressure_offset(self) -> np.ndarray:
        """Empirical local pressure change caused by pouch deformation."""
        bend = self._level_curvatures()            # (n_levels, 2)
        kappa = (bend @ self.col_axes.T).T         # (n_segments, n_pouches)
        ext = self.data.qpos[self.ext_dofs][None, :]
        return (self.curvature_coupling * kappa
                + self.extension_coupling * ext)

    def _update_sealed_reservoir(self) -> None:
        """Update five isolated reservoir pressures with no regulator input.

        The rigid-link model has no pouch-volume states, so its calibrated
        deformation/pressure coupling is used as a sealed-gas compliance
        approximation. Each pouch remains an independent sensor state. Only
        the slow, dissipative calibrated charge/leak state can optionally feed
        back into qfrc_applied; the instantaneous deformation term cannot
        inject artificial energy into the rigid-link model.
        """
        if self.reservoir_column is None:
            return
        offset = (
            self._deformation_pressure_offset()[self.reservoir_column]
            - self._reservoir_reference_offset
        )
        elapsed = max(
            0.0,
            float(self.data.time)
            - self._reservoir_seal_time
            - self.reservoir_relaxation_delay,
        )
        slow_fraction = np.exp(-elapsed / self.reservoir_leak_tau)
        fast_fraction = np.exp(
            -elapsed / self.reservoir_fast_relaxation_tau
        )
        relaxation = (
            (1.0 - self.reservoir_fast_relaxation_fraction) * slow_fraction
            + self.reservoir_fast_relaxation_fraction * fast_fraction
        )
        leaked_charge = self.reservoir_charge * relaxation
        target = leaked_charge + offset
        if self.reservoir_equalization:
            target = (
                (1.0 - self.reservoir_equalization) * target
                + self.reservoir_equalization * np.mean(target)
            )
        target = np.clip(target, 0.0, self.cfg.p_max)
        if self.reservoir_response_tau <= self.cfg.timestep:
            self.reservoir_pressure[:] = target
        else:
            alpha = self.cfg.timestep / self.reservoir_response_tau
            self.reservoir_pressure += alpha * (
                target - self.reservoir_pressure
            )

        if self.reservoir_force_feedback:
            # Feed the slow, dissipative leak state back into mechanics.  The
            # instantaneous empirical deformation term stays sensor-only so
            # it cannot inject energy into the rigid-link model.
            force_pressure = leaked_charge
            if self.reservoir_equalization:
                force_pressure = (
                    (1.0 - self.reservoir_equalization) * force_pressure
                    + self.reservoir_equalization * np.mean(force_pressure)
                )
            self.p_actual[self.reservoir_column] = np.clip(
                force_pressure, 0.0, self.cfg.p_max
            )

    def _level_curvatures(self) -> np.ndarray:
        """Per-level bending angle about (x, y), shape (n_pouches, 2)."""
        q = self.data.qpos
        out = np.zeros((self.cfg.n_pouches, 2))
        for k in range(self.cfg.n_pouches):
            bx, by = self.bend_dofs[k]
            out[k, 0] = q[bx]
            out[k, 1] = q[by]
        return out

    def _pouch_sensors(self) -> np.ndarray:
        """Simulated pouch pressures, shape (n_segments, n_pouches).

        Unsealed mechanics replay reads actual pressure plus empirical
        curvature and extension terms. The calibrated runtime returns its
        separately updated sealed-pouch signal and chamber pressure for active
        columns.
        """
        if self.reservoir_column is None:
            # Low-level unsealed mechanics/sensor replay.
            p_meas = self.p_actual + self._deformation_pressure_offset()
        else:
            # Reservoir pressures already include deformation. The other
            # three signals are chamber-pressure measurements.
            p_meas = self.p_actual.copy()
            p_meas[self.reservoir_column] = self.reservoir_pressure
        if self.sensor_noise > 0:
            p_meas = p_meas + self.rng.normal(0, self.sensor_noise, p_meas.shape)
        return p_meas

    # ────────────────────────────────────────────────────── rendering ──────
    def render_frame(self, cam_azimuth: float = 135, cam_elevation: float = -20,
                     cam_distance: float = 0.80, width: int = 640, height: int = 480):
        """Render a frame from the given camera pose.

        Defaults give a diagonal view (135°) that shows all 4 column colours,
        at a distance appropriate for the calibrated ~30 cm arm.
        """
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height, width)
        cfg = self.cfg
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = cam_azimuth, cam_elevation, cam_distance
        mount_z = cfg.length + 0.28 if cfg.hang_down else 0.05
        arm_mid_z = mount_z - cfg.length * 0.5 if cfg.hang_down else cfg.length * 0.5
        cam.lookat[:] = [0.0, 0.0, arm_mid_z]
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self) -> None:
        """Release the optional offscreen renderer."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


if __name__ == "__main__":
    sim = SoftArmSim()
    obs = sim.reset()
    print("tip at rest:", np.round(obs["tip_pos"], 4))

    # Segment 2 step while Segment 1 remains sealed at the 2 psi default.
    for _ in range(200):
        obs = sim.step([3.0, 0.0, 0.0])
    print("tip after Segment 2 step:", np.round(obs["tip_pos"], 4))
    print("reservoir sensors [psi]:", np.round(obs["reservoir_pressures"], 2))

    # Equal active commands produce the recorded axial-style response.
    sim.reset()
    for _ in range(200):
        obs = sim.step([3.0, 3.0, 3.0])
    print("tip after symmetric (axial):", np.round(obs["tip_pos"], 4))

    # Save pressure log for replay on physical robot
    log_path = sim.save_pressure_log("output/pressure_log.csv")
    log = sim.get_pressure_log()
    print(f"Logged {len(log['time'])} ticks, "
          f"duration {log['time'][-1]:.2f} s, "
          f"shape p_cmd={log['p_cmd'].shape}")
'''

# ----- Original embedded file: mujoco/soft_robotic_arm/data/calibration.json -----
_EMBEDDED_FILES['mujoco/soft_robotic_arm/data/calibration.json'] = r'''{
  "source": {
    "url": "https://github.com/Jeevan-HM/Soft-Robotic-Arm/tree/main/data/_data_extract",
    "commit": "dcd376e4522874306cab820016e93c8c21a2974e",
    "conditions": 36,
    "topologies": [
      "parallel",
      "coupled"
    ],
    "waveforms": [
      "axial",
      "circular",
      "triangular"
    ],
    "pressure_range_psi": [
      1.0,
      10.0
    ],
    "excitation_frequency_hz": 0.1,
    "calibration_date": "2026-09-22"
  },
  "arm_config": {
    "n_segments": 4,
    "n_pouches": 5,
    "seg_azimuth0_deg": 0.0,
    "length": 0.296,
    "col_offset": 0.028,
    "col_radius": 0.018,
    "mass": 0.35,
    "tip_mass": 0.08,
    "tip_arm": 0.07,
    "hang_down": true,
    "moment_arm": 0.028,
    "pressure_gain": 0.1273999973,
    "extension_gain": 0.0918534967,
    "base_stiffness": 0.4168449461,
    "base_damping": 0.3629226883,
    "axial_stiffness": 934.2301025,
    "axial_damping": 61.50955915,
    "stiffness_per_psi": 0.0008948236,
    "p_max": 11.0,
    "tau_pneumatic": 0.6,
    "timestep": 0.001
  },
  "actuator": {
    "delay_s": 0.5,
    "pressure_gain": [
      1.11956,
      1.0967,
      1.16407
    ],
    "pressure_bias_psi": [
      0.44967,
      0.15251,
      0.29976
    ],
    "bias_applies_above_zero_only": true
  },
  "reservoirs": {
    "parallel": {
      "charge_gain": [
        1.0086,
        1.0225,
        1.0034,
        1.0309,
        1.0311
      ],
      "charge_bias_psi": [
        0.6143,
        0.4036,
        0.0401,
        0.2495,
        -0.1262
      ],
      "leak_tau_s": [
        3928.0,
        3812.0,
        2531.0,
        3744.0,
        2691.0
      ],
      "curvature_coupling_psi_per_rad": [
        -3.111,
        -3.333,
        -1.903,
        -1.261,
        0.228
      ],
      "extension_coupling_psi_per_m": [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "equalization": 0.0,
      "relaxation_delay_s": 1.5,
      "response_tau_s": 0.0,
      "sensor_noise_psi": 0.002,
      "force_feedback": true
    },
    "coupled": {
      "charge_gain": [
        1.03746,
        1.04121,
        1.04095,
        1.026,
        1.02687
      ],
      "charge_bias_psi": [
        -0.23327,
        -0.24095,
        -0.23663,
        -0.2306,
        -0.23485
      ],
      "leak_tau_s": [
        5780.0,
        5780.0,
        5780.0,
        5780.0,
        5780.0
      ],
      "fast_fraction_by_charge": [
        0.11496,
        0.08465,
        0.05899
      ],
      "fast_tau_s_by_charge": [
        12.75,
        16.61,
        18.46
      ],
      "curvature_coupling_psi_per_rad": [
        -3.332,
        -3.008,
        -2.424,
        -1.887,
        -1.546
      ],
      "extension_coupling_psi_per_m": [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "equalization": 0.9,
      "relaxation_delay_s": 1.5,
      "response_tau_s": 0.0,
      "sensor_noise_psi": 0.002,
      "force_feedback": true
    }
  },
  "validation": {
    "mechanics_optimizer": {
      "algorithm": "bounded differential evolution",
      "seed": 4,
      "evaluations": 168,
      "fit_conditions": 6,
      "unselected_conditions": 30,
      "fit_objective": 0.263591
    },
    "mechanics_replay_all_36_conditions": {
      "window_s_after_isolation": [
        60.0,
        70.0
      ],
      "calibrated_lateral_rmse_mm": 3.0289,
      "calibrated_axial_rmse_mm": 1.0722,
      "calibrated_median_lateral_amplitude_ratio": 0.9308,
      "unselected_condition_lateral_rmse_mm": 3.1900,
      "unselected_condition_axial_rmse_mm": 1.0712,
      "proper_global_frame_rotation_determinant": 1.0
    },
    "end_to_end_all_36_conditions": {
      "active_pressure_rmse_psi": 0.4355,
      "reservoir_pressure_rmse_psi": 0.0927,
      "lateral_rmse_mm": 3.3426,
      "axial_rmse_mm": 1.1702,
      "median_lateral_amplitude_ratio": 0.8862,
      "unselected_condition_lateral_rmse_mm": 3.4786,
      "unselected_condition_axial_rmse_mm": 1.1699
    },
    "late_cycle_end_to_end_all_36_conditions": {
      "window_s_after_isolation": [
        160.0,
        170.0
      ],
      "active_pressure_rmse_psi": 0.4498,
      "reservoir_pressure_rmse_psi": 0.0890,
      "lateral_rmse_mm": 3.2496,
      "axial_rmse_mm": 1.1266,
      "median_lateral_amplitude_ratio": 0.9179,
      "unselected_condition_lateral_rmse_mm": 3.4054,
      "unselected_condition_axial_rmse_mm": 1.1355
    },
    "coupled_reservoir_relaxation": {
      "cycle_median_r_squared": 0.977,
      "cycle_median_rmse_psi": 0.005,
      "phase_locked_inter_pouch_correlation": 0.997,
      "common_mode_variance_fraction": 0.99620
    }
  }
}
'''

# ----- Original embedded file: mujoco/soft_robotic_arm-0.4.2.dist-info/METADATA -----
_EMBEDDED_FILES['mujoco/soft_robotic_arm-0.4.2.dist-info/METADATA'] = r'''Metadata-Version: 2.1
Name: soft-robotic-arm
Version: 0.4.2
'''


# %% SECTION 5 — Geometry, references, observations, safety and pressure limits
# ----- Original embedded file: course-project/src/course_project/__init__.py -----
_EMBEDDED_FILES['course-project/src/course_project/__init__.py'] = r'''"""Simulation-first recurrent control for a multisegment soft arm."""

from course_project.experiment import (
    SimulationExperimentConfig,
    build_pid_controller,
    build_policy_encoder,
    build_tracking_environment,
)

__version__ = "0.1.0"

__all__ = [
    "SimulationExperimentConfig",
    "build_pid_controller",
    "build_policy_encoder",
    "build_tracking_environment",
]
'''

# ----- Original embedded file: course-project/src/course_project/__main__.py -----
_EMBEDDED_FILES['course-project/src/course_project/__main__.py'] = r'''"""Run the project CLI with ``python -m course_project``."""

from course_project.cli import main

raise SystemExit(main())
'''

# ----- Original embedded file: course-project/src/course_project/cli.py -----
_EMBEDDED_FILES['course-project/src/course_project/cli.py'] = r'''"""Command-line entry points for simulation, training, and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

from course_project.evaluation import rollout
from course_project.experiment import (
    RecurrentPolicyController,
    SimulationExperimentConfig,
    build_pid_controller,
    build_policy_encoder,
    build_tracking_environment,
)

_MODES = ("calibrated_three", "segments_four", "pouches_twenty")
_REFERENCES = ("sine", "multisine", "quintic", "complex")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=_json_default))


def _add_simulation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=_MODES, default="calibrated_three")
    parser.add_argument("--control-hz", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-time", type=float, default=3.0)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--reference", choices=_REFERENCES, default="multisine")
    parser.add_argument("--amplitude-deg", type=float, default=4.0)
    parser.add_argument("--frequency-hz", type=float, default=0.08)
    parser.add_argument("--fill-rate", type=float, default=6.0)
    parser.add_argument("--vent-rate", type=float, default=8.0)


def _simulation_config(arguments: argparse.Namespace) -> SimulationExperimentConfig:
    return SimulationExperimentConfig(
        action_mode=arguments.mode,
        control_hz=arguments.control_hz,
        seed=arguments.seed,
        settle_time_s=arguments.settle_time,
        episode_duration_s=arguments.duration,
        reference_kind=arguments.reference,
        amplitude_deg=arguments.amplitude_deg,
        frequency_hz=arguments.frequency_hz,
        fill_rate_psi_s=arguments.fill_rate,
        vent_rate_psi_s=arguments.vent_rate,
    )


def _add_visual_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plot", type=Path, help="save tracking, error and pressure plots")
    parser.add_argument("--video", type=Path, help="save an actual arm-evaluation MP4")
    parser.add_argument("--video-fps", type=float, default=10.0)


def _visual_rollout(env, controller, config, arguments):
    artifacts: dict[str, Any] = {}
    with ExitStack() as resources:
        recorder = None
        if arguments.video is not None:
            from course_project.visualization import RolloutVideoRecorder

            recorder = resources.enter_context(
                RolloutVideoRecorder(
                    arguments.video,
                    control_hz=config.control_hz,
                    fps=arguments.video_fps,
                )
            )
        result = rollout(
            env,
            controller,
            duration_s=config.episode_duration_s,
            on_sample=None if recorder is None else recorder.on_sample,
        )
        if recorder is not None:
            artifacts["video"] = arguments.video.expanduser().resolve()
            artifacts["video_frames"] = recorder.frame_count
            artifacts["video_fps"] = arguments.video_fps
    return result, artifacts


def _doctor(arguments: argparse.Namespace) -> int:
    config = _simulation_config(arguments)
    env = build_tracking_environment(config)
    try:
        observation = env.reset()
        encoder = build_policy_encoder(env)
        result = env.step(env.plant.neutral_action)
        _print_json(
            {
                "status": "ok",
                "soft_robotic_arm_version": version("soft-robotic-arm"),
                "action_mode": env.plant.mode,
                "action_size": env.action_size,
                "policy_observation_size": encoder.observation_dim,
                "neutral_action_psi": env.plant.neutral_action,
                "reset_bend_deg": np.rad2deg(observation.bend_angle),
                "one_step_bend_deg": np.rad2deg(result.observation.bend_angle),
                "control_hz": config.control_hz,
                "preview_times_s": result.observation.reference_preview.times
                - result.observation.time,
            }
        )
    finally:
        env.close()
    return 0


def _pid(arguments: argparse.Namespace) -> int:
    config = _simulation_config(arguments)
    env = build_tracking_environment(config)
    try:
        controller = build_pid_controller(env)
        result, artifacts = _visual_rollout(env, controller, config, arguments)
        if arguments.plot is not None:
            from course_project.visualization import save_rollout_plot

            artifacts["plot"] = save_rollout_plot(
                result, arguments.plot, title="PID benchmark evaluation"
            )
        _print_json(
            {
                "controller": "constrained_pid",
                "action_mode": config.action_mode,
                "reference": config.reference_kind,
                "total_reward": result.total_reward,
                "terminated": result.terminated,
                "truncated": result.truncated,
                "metrics": result.metrics.as_dict(),
                "artifacts": artifacts,
            }
        )
    finally:
        env.close()
    return 0


def _import_training_stack():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on installation.
        raise RuntimeError(
            "Training requires the optional dependency: uv sync --extra train"
        ) from error

    from course_project.rl import (
        EpisodicSequenceReplay,
        RecurrentSAC,
        RecurrentSACConfig,
        TrainConfig,
        train,
    )

    return (
        torch,
        EpisodicSequenceReplay,
        RecurrentSAC,
        RecurrentSACConfig,
        TrainConfig,
        train,
    )


def _train(arguments: argparse.Namespace) -> int:
    if arguments.algorithm == "ppo":
        return _train_ppo(arguments)
    (
        torch,
        replay_type,
        agent_type,
        agent_config_type,
        train_config_type,
        train_function,
    ) = _import_training_stack()
    from course_project.rl.devices import resolve_device

    device = resolve_device(arguments.device)
    simulation_config = _simulation_config(arguments)
    nominal_env = build_tracking_environment(simulation_config)
    encoder = build_policy_encoder(nominal_env)
    randomization_metadata: dict[str, Any] | None = None
    if arguments.domain_randomization:
        from course_project.randomization import (
            DomainRandomizationConfig,
            build_randomized_tracking_environment,
        )

        nominal_env.close()
        randomization_config = DomainRandomizationConfig(seed=arguments.seed)
        env = build_randomized_tracking_environment(simulation_config, randomization_config)
        randomization_metadata = asdict(randomization_config)
    else:
        env = nominal_env
    torch.manual_seed(arguments.seed)
    replay = replay_type(
        encoder.observation_dim,
        encoder.action_size,
        capacity=arguments.replay_capacity,
        seed=arguments.seed,
    )
    agent_config = agent_config_type(
        observation_dim=encoder.observation_dim,
        action_dim=encoder.action_size,
        hidden_dim=arguments.hidden_dim,
        gamma=arguments.gamma,
        burn_in=arguments.burn_in,
        unroll_length=arguments.unroll,
        device=device,
    )
    agent = agent_type(agent_config)
    max_episode_steps = int(
        np.ceil(simulation_config.episode_duration_s * simulation_config.control_hz)
    )
    training_config = train_config_type(
        total_steps=arguments.steps,
        batch_size=32 if arguments.batch_size is None else arguments.batch_size,
        random_steps=arguments.random_steps,
        update_after=arguments.update_after,
        updates_per_step=arguments.updates_per_step,
        update_every=arguments.update_every,
        max_episode_steps=max_episode_steps,
        seed=arguments.seed,
    )
    episode_number = 0
    progress = None

    def report(event: str, payload: dict[str, Any]) -> None:
        nonlocal episode_number
        if progress is not None:
            progress(event, payload)
        if event != "episode":
            return
        episode_number += 1
        print(
            f"episode={episode_number} step={payload['step']} "
            f"length={payload['length']} return={payload['return']:.4f}",
            file=sys.stderr,
        )

    try:
        print(f"algorithm=sac device={device}", file=sys.stderr)
        if arguments.progress_dir is not None:
            from course_project.progress import TrainingProgressLogger

            progress = TrainingProgressLogger(
                arguments.progress_dir,
                metadata={
                    "algorithm": "sac",
                    "simulation_config": asdict(simulation_config),
                    "training_config": asdict(training_config),
                    "device": str(agent.device),
                },
            )
        result = train_function(
            agent,
            env,
            replay,
            training_config,
            observation_encoder=encoder.encode,
            action_adapter=encoder.denormalize_action,
            callback=report,
            on_step=None if progress is None else progress.on_step,
        )
        if progress is not None:
            progress.finish(result)
        checkpoint = Path(arguments.checkpoint or "runs/recurrent_sac.pt").expanduser().resolve()
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        extra = {
            "algorithm": "sac",
            "simulation_config": asdict(simulation_config),
            "domain_randomization": randomization_metadata,
            "encoding_manifest": encoder.manifest(),
            "training_config": asdict(training_config),
            "progress_dir": (
                None
                if arguments.progress_dir is None
                else str(arguments.progress_dir.expanduser().resolve())
            ),
            "training_result": {
                "total_steps": result.total_steps,
                "updates": result.updates,
                "episode_returns": result.episode_returns,
                "episode_lengths": result.episode_lengths,
                "final_metrics": result.final_metrics,
            },
        }
        agent.save_checkpoint(
            checkpoint,
            replay=replay if arguments.save_replay else None,
            extra=extra,
        )
        _print_json(
            {
                "algorithm": "sac",
                "checkpoint": checkpoint,
                "device": str(agent.device),
                "progress_dir": extra["progress_dir"],
                "environment_steps": agent.environment_steps,
                "updates": result.updates,
                "episodes": len(result.episode_lengths),
                "last_episode_return": (
                    None if not result.episode_returns else result.episode_returns[-1]
                ),
                "final_metrics": result.final_metrics,
            }
        )
        if result.updates == 0:
            print(
                "No gradient update occurred. Increase --steps or shorten --duration "
                "so at least one complete episode enters replay.",
                file=sys.stderr,
            )
    finally:
        env.close()
    return 0


def _train_ppo(arguments: argparse.Namespace) -> int:
    from course_project.rl.devices import resolve_device

    try:
        from course_project.rl.ppo import (
            ObservationHistory,
            PPOConfig,
            save_ppo_checkpoint,
            train_ppo,
        )
    except ImportError as error:
        raise RuntimeError(
            "PPO requires the training dependencies: uv sync --extra train"
        ) from error

    checkpoint = Path(arguments.checkpoint or "runs/ppo.zip").expanduser().resolve()
    if checkpoint.suffix.lower() != ".zip":
        raise ValueError("PPO checkpoints use .zip; choose a new path such as runs/ppo.zip")
    device = resolve_device(arguments.device)
    config = PPOConfig(
        rollout_steps=arguments.rollout_steps,
        batch_size=64 if arguments.batch_size is None else arguments.batch_size,
        epochs=arguments.ppo_epochs,
        learning_rate=arguments.learning_rate,
        gamma=arguments.gamma,
        gae_lambda=arguments.gae_lambda,
        entropy_coef=arguments.entropy_coef,
        hidden_dim=arguments.hidden_dim,
        history_steps=arguments.history_steps,
        history_stride=arguments.history_stride,
        sde_sample_freq=arguments.sde_sample_freq,
        log_std_init=arguments.initial_log_std,
        device=device,
        seed=arguments.seed,
    )
    simulation_config = _simulation_config(arguments)
    env = build_tracking_environment(simulation_config)
    randomization_metadata = None
    progress = None
    try:
        encoder = build_policy_encoder(env)
        if arguments.domain_randomization:
            from course_project.randomization import (
                DomainRandomizationConfig,
                build_randomized_tracking_environment,
            )

            env.close()
            randomization_config = DomainRandomizationConfig(seed=arguments.seed)
            env = build_randomized_tracking_environment(simulation_config, randomization_config)
            randomization_metadata = asdict(randomization_config)
        training_config = {**asdict(config), "total_steps": arguments.steps, "random_steps": 0}
        if arguments.progress_dir is not None:
            from course_project.progress import TrainingProgressLogger

            progress = TrainingProgressLogger(
                arguments.progress_dir,
                metadata={
                    "algorithm": "ppo",
                    "simulation_config": asdict(simulation_config),
                    "training_config": training_config,
                    "device": device,
                },
            )
        episode_number = 0

        def report(event: str, payload: dict[str, Any]) -> None:
            nonlocal episode_number
            if progress is not None:
                progress(event, payload)
            if event == "episode":
                episode_number += 1
                print(
                    f"episode={episode_number} step={payload['step']} "
                    f"length={payload['length']} return={payload['return']:.4f}",
                    file=sys.stderr,
                )

        print(f"algorithm=ppo device={device}", file=sys.stderr)
        model, result = train_ppo(
            env,
            encoder,
            arguments.steps,
            config,
            callback=report,
            on_step=None if progress is None else progress.on_step,
        )
        if progress is not None:
            progress.finish(result)
        metadata = {
            "algorithm": "ppo",
            "simulation_config": asdict(simulation_config),
            "domain_randomization": randomization_metadata,
            "encoding_manifest": encoder.manifest(),
            "history_manifest": ObservationHistory(
                encoder, config.history_steps, config.history_stride
            ).manifest(),
            "ppo_config": asdict(config),
            "training_config": training_config,
            "progress_dir": None if progress is None else str(progress.output_dir),
            "training_result": asdict(result),
        }
        saved_path = save_ppo_checkpoint(model, checkpoint, metadata)
        _print_json(
            {
                "algorithm": "ppo",
                "checkpoint": saved_path,
                "device": str(model.device),
                "requested_steps": arguments.steps,
                "environment_steps": result.total_steps,
                "updates": result.updates,
                "episodes": len(result.episode_lengths),
                "last_episode_return": None
                if not result.episode_returns
                else result.episode_returns[-1],
                "progress_dir": metadata["progress_dir"],
                "final_metrics": result.final_metrics,
            }
        )
    finally:
        env.close()
    return 0


def _is_ppo_checkpoint(path: Path) -> bool:
    # Native PyTorch SAC checkpoints also use ZIP; the suffix alone is unsafe.
    try:
        with ZipFile(path) as archive:
            return {"data", "policy.pth", "_stable_baselines3_version"}.issubset(archive.namelist())
    except (BadZipFile, OSError):
        return False


def _load_checkpoint_state(path: Path, device: str):
    torch, *_ = _import_training_stack()
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # pragma: no cover - older supported PyTorch.
        return torch.load(path, map_location=device)


def _evaluate(arguments: argparse.Namespace) -> int:
    from course_project.rl.devices import resolve_device

    checkpoint = Path(arguments.checkpoint).expanduser().resolve()
    device = resolve_device(arguments.device)
    ppo_model = None
    if _is_ppo_checkpoint(checkpoint):
        try:
            from course_project.rl.ppo import PPOConfig, PPOPolicyController, load_ppo_checkpoint
        except ImportError as error:
            raise RuntimeError("PPO requires: uv sync --extra train") from error

        ppo_model, extra = load_ppo_checkpoint(checkpoint, device=device)
        algorithm = "ppo"
    else:
        _, _, agent_type, agent_config_type, _, _ = _import_training_stack()
        state = _load_checkpoint_state(checkpoint, "cpu")
        extra = dict(state.get("extra", {}))
        algorithm = "sac"
    saved_simulation = dict(extra.get("simulation_config", {}))
    if saved_simulation:
        simulation_config = SimulationExperimentConfig(**saved_simulation)
    else:
        simulation_config = SimulationExperimentConfig()
    overrides: dict[str, Any] = {}
    if arguments.mode is not None:
        overrides["action_mode"] = arguments.mode
    if arguments.seed is not None:
        overrides["seed"] = arguments.seed
    if arguments.duration is not None:
        overrides["episode_duration_s"] = arguments.duration
    if arguments.reference is not None:
        overrides["reference_kind"] = arguments.reference
    if arguments.amplitude_deg is not None:
        overrides["amplitude_deg"] = arguments.amplitude_deg
    if arguments.frequency_hz is not None:
        overrides["frequency_hz"] = arguments.frequency_hz
    simulation_config = replace(simulation_config, **overrides)
    if arguments.compare_pid and arguments.plot is None:
        raise ValueError("--compare-pid requires --plot")

    env = build_tracking_environment(simulation_config)
    try:
        encoder = build_policy_encoder(env)
        expected_manifest = extra.get("encoding_manifest")
        if expected_manifest is not None and expected_manifest != encoder.manifest():
            raise ValueError("evaluation environment does not match the checkpoint policy contract")
        if ppo_model is not None:
            ppo_config = PPOConfig(**{**extra["ppo_config"], "device": device})
            controller = PPOPolicyController(ppo_model, encoder, ppo_config)
            neural_device = str(ppo_model.device)
        else:
            saved_agent_config = dict(state["config"])
            saved_agent_config["device"] = device
            agent = agent_type(agent_config_type(**saved_agent_config))
            agent.load_checkpoint(checkpoint, restore_rng=False)
            controller = RecurrentPolicyController(agent, encoder)
            neural_device = str(agent.device)
        result, artifacts = _visual_rollout(env, controller, simulation_config, arguments)
        if arguments.plot is not None:
            from course_project.visualization import save_rollout_plot

            comparison = None
            if arguments.compare_pid:
                comparison_env = build_tracking_environment(simulation_config)
                try:
                    comparison = rollout(
                        comparison_env,
                        build_pid_controller(comparison_env),
                        steps=len(result.samples),
                    )
                finally:
                    comparison_env.close()
                if len(comparison.samples) != len(result.samples):
                    artifacts["pid_comparison_note"] = (
                        "PID ended before the matched horizon; its comparison was omitted"
                    )
                    comparison = None
            artifacts["plot"] = save_rollout_plot(
                result,
                arguments.plot,
                title=f"Frozen {algorithm.upper()} checkpoint evaluation",
                comparison=comparison,
            )
        _print_json(
            {
                "algorithm": algorithm,
                "controller": "ppo" if algorithm == "ppo" else "recurrent_sac",
                "checkpoint": checkpoint,
                "device": neural_device,
                "action_mode": simulation_config.action_mode,
                "reference": simulation_config.reference_kind,
                "total_reward": result.total_reward,
                "terminated": result.terminated,
                "truncated": result.truncated,
                "metrics": result.metrics.as_dict(),
                "artifacts": artifacts,
            }
        )
    finally:
        env.close()
    return 0


def _plot_training(arguments: argparse.Namespace) -> int:
    from course_project.progress import plot_checkpoint_progress

    path = plot_checkpoint_progress(arguments.checkpoint, arguments.output_dir)
    _print_json({"training_plot": path})
    return 0


def _dashboard(arguments: argparse.Namespace) -> int:
    from course_project.dashboard import serve_dashboard

    serve_dashboard(
        arguments.progress_dir, port=arguments.port, open_browser=arguments.open_browser
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="course-project",
        description="Simulation-first recurrent control of the pneumatic soft arm.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check the simulator wiring")
    _add_simulation_arguments(doctor)
    doctor.set_defaults(handler=_doctor)

    pid = subparsers.add_parser("pid", help="run the constrained PID baseline")
    _add_simulation_arguments(pid)
    _add_visual_arguments(pid)
    pid.set_defaults(handler=_pid)

    train_parser = subparsers.add_parser("train", help="train PPO or recurrent SAC")
    _add_simulation_arguments(train_parser)
    train_parser.add_argument("--algorithm", choices=("sac", "ppo"), default="sac")
    train_parser.add_argument("--steps", type=int, default=50_000)
    train_parser.add_argument(
        "--batch-size", type=int, help="minibatch size: PPO 64, SAC 32 by default"
    )
    train_parser.add_argument("--random-steps", type=int, default=5_000)
    train_parser.add_argument("--update-after", type=int, default=2_000)
    train_parser.add_argument("--updates-per-step", type=int, default=1)
    train_parser.add_argument(
        "--update-every",
        type=int,
        default=4,
        help="perform learner updates every N simulator steps",
    )
    train_parser.add_argument("--replay-capacity", type=int, default=100_000)
    train_parser.add_argument("--hidden-dim", type=int, default=128)
    train_parser.add_argument("--gamma", type=float, default=0.997)
    train_parser.add_argument("--burn-in", type=int, default=128)
    train_parser.add_argument("--unroll", type=int, default=128)
    train_parser.add_argument(
        "--rollout-steps", type=int, default=2048, help="PPO samples per update"
    )
    train_parser.add_argument("--ppo-epochs", type=int, default=10)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate")
    train_parser.add_argument("--gae-lambda", type=float, default=0.995, help="PPO advantage trace")
    train_parser.add_argument("--entropy-coef", type=float, default=0.0, help="PPO entropy weight")
    train_parser.add_argument(
        "--history-steps", type=int, default=16, help="PPO observation history"
    )
    train_parser.add_argument(
        "--history-stride", type=int, default=10, help="PPO history tick spacing"
    )
    train_parser.add_argument(
        "--sde-sample-freq", type=int, default=50, help="PPO exploration refresh ticks"
    )
    train_parser.add_argument(
        "--initial-log-std", type=float, default=-1.0, help="PPO initial exploration"
    )
    train_parser.add_argument(
        "--device",
        default="auto",
        help="auto (default): CUDA, then Metal, then CPU; or cpu/mps/cuda",
    )
    train_parser.add_argument("--checkpoint", help="PPO: runs/ppo.zip; SAC: runs/recurrent_sac.pt")
    train_parser.add_argument(
        "--progress-dir", type=Path, help="save fresh logs, episode plots and live dashboard data"
    )
    train_parser.add_argument(
        "--domain-randomization",
        action="store_true",
        help="rebuild the simulator with a modest randomized domain each episode",
    )
    train_parser.add_argument(
        "--no-save-replay",
        dest="save_replay",
        action="store_false",
        help="omit replay contents from the checkpoint",
    )
    train_parser.set_defaults(handler=_train, save_replay=True)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a frozen PPO or SAC policy")
    evaluate.add_argument("checkpoint")
    evaluate.add_argument("--mode", choices=_MODES)
    evaluate.add_argument("--seed", type=int)
    evaluate.add_argument("--duration", type=float)
    evaluate.add_argument("--reference", choices=_REFERENCES)
    evaluate.add_argument("--amplitude-deg", type=float)
    evaluate.add_argument("--frequency-hz", type=float)
    evaluate.add_argument(
        "--device",
        default="auto",
        help="auto (default): CUDA, then Metal, then CPU; or cpu/mps/cuda",
    )
    _add_visual_arguments(evaluate)
    evaluate.add_argument("--compare-pid", action="store_true", help="add matched PID to --plot")
    evaluate.set_defaults(handler=_evaluate)
    plot_training = subparsers.add_parser(
        "plot-training", help="plot recorded episode history from an existing checkpoint"
    )
    plot_training.add_argument("checkpoint", type=Path)
    plot_training.add_argument("--output-dir", type=Path, required=True)
    plot_training.set_defaults(handler=_plot_training)
    dashboard = subparsers.add_parser("dashboard", help="watch training in a local browser")
    dashboard.add_argument("progress_dir", type=Path)
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument("--no-open", dest="open_browser", action="store_false")
    dashboard.set_defaults(handler=_dashboard, open_browser=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return int(arguments.handler(arguments))
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
'''

# ----- Original embedded file: course-project/src/course_project/controllers/__init__.py -----
_EMBEDDED_FILES['course-project/src/course_project/controllers/__init__.py'] = r'''"""Classical controller baselines."""

from .pid import (
    ConstrainedPIDController,
    PIDConfig,
    PIDStep,
    action_basis,
)

__all__ = [
    "ConstrainedPIDController",
    "PIDConfig",
    "PIDStep",
    "action_basis",
]
'''

# ----- Original embedded file: course-project/src/course_project/controllers/pid.py -----
_EMBEDDED_FILES['course-project/src/course_project/controllers/pid.py'] = r'''"""Constrained signed-angle PID baseline.

The controller emits absolute pressure commands.  A scalar bending effort is
mapped onto opposing segments (and, optionally, all twenty pouches), then sent
through the same deterministic pressure projector used by learned policies.
Back-calculation keeps the integral state from winding up when pressure, slew,
or coupled-pressure constraints alter the requested action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from course_project.plants import ActionMode, action_size, default_neutral_action


def action_basis(
    mode: ActionMode | str,
    *,
    plane: Literal["yz", "xz"] = "yz",
    pouch_profile: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Map positive signed-angle effort to the selected action layout.

    For the default ``yz`` plane, positive effort raises S2 and lowers S4.
    This matches the project convention that positive bending points toward
    S2.  In the ``xz`` plane, positive effort raises S1 and lowers S3.  S1 is
    sealed in ``calibrated_three``, so that mode can create positive-x effort
    only by lowering S3 relative to its neutral command.
    """

    mode = str(mode).lower()
    segment_basis = (
        np.array([0.0, 1.0, 0.0, -1.0])
        if plane == "yz"
        else np.array([1.0, 0.0, -1.0, 0.0])
    )
    if plane not in ("yz", "xz"):
        raise ValueError("plane must be 'yz' or 'xz'")
    if mode == "calibrated_three":
        return segment_basis[1:].copy()  # active segments S2, S3, S4
    if mode == "segments_four":
        return segment_basis
    if mode == "pouches_twenty":
        profile = (
            np.ones(5, dtype=float)
            if pouch_profile is None
            else np.asarray(pouch_profile, dtype=float)
        )
        if profile.shape != (5,) or not np.all(np.isfinite(profile)):
            raise ValueError("pouch_profile must contain five finite values")
        mean = float(np.mean(profile))
        if mean <= 0.0:
            raise ValueError("pouch_profile must have a positive mean")
        profile = profile / mean
        return (segment_basis[:, None] * profile[None, :]).reshape(-1)
    raise ValueError(
        "mode must be 'calibrated_three', 'segments_four', or 'pouches_twenty'"
    )


@dataclass(slots=True)
class PIDConfig:
    """Tunable gains, command allocation, and anti-windup settings."""

    action_mode: ActionMode = "calibrated_three"
    plane: Literal["yz", "xz"] = "yz"
    kp: float = 25.0
    ki: float = 2.0
    kd: float = 1.0
    anti_windup_gain: float = 5.0
    integral_limit: float = 0.5
    derivative_filter_tau_s: float = 0.02
    neutral_pressure_psi: float | None = None
    neutral_action: ArrayLike | None = None
    min_pressure_psi: float | ArrayLike = 0.0
    max_pressure_psi: float | ArrayLike = 9.0
    pouch_profile: ArrayLike = field(
        default_factory=lambda: np.ones(5, dtype=float)
    )

    def __post_init__(self) -> None:
        for name in ("kp", "ki", "kd", "anti_windup_gain"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, value)
        self.integral_limit = float(self.integral_limit)
        self.derivative_filter_tau_s = float(self.derivative_filter_tau_s)
        if not np.isfinite(self.integral_limit) or self.integral_limit < 0.0:
            raise ValueError("integral_limit must be finite and nonnegative")
        if (
            not np.isfinite(self.derivative_filter_tau_s)
            or self.derivative_filter_tau_s < 0.0
        ):
            raise ValueError("derivative_filter_tau_s must be finite and nonnegative")
        if self.neutral_pressure_psi is not None:
            self.neutral_pressure_psi = float(self.neutral_pressure_psi)
            if (
                not np.isfinite(self.neutral_pressure_psi)
                or self.neutral_pressure_psi < 0.0
            ):
                raise ValueError(
                    "neutral_pressure_psi must be finite and nonnegative"
                )


@dataclass(frozen=True, slots=True)
class PIDStep:
    """One controller update, including the pre-projection request."""

    action: NDArray[np.float64]
    desired_action: NDArray[np.float64]
    effort: float
    achieved_effort: float
    error: float
    error_rate: float
    integral: float
    projection_activity: float
    projection_result: Any | None = field(default=None, repr=False, compare=False)


def _vector(value: float | ArrayLike, size: int, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(size, float(array))
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and broadcastable to shape ({size},)")
    return array.copy()


class ConstrainedPIDController:
    """PID controller with action allocation and projection-aware anti-windup."""

    def __init__(self, config: PIDConfig | None = None) -> None:
        self.config = config or PIDConfig()
        self.size = action_size(self.config.action_mode)
        self.basis = action_basis(
            self.config.action_mode,
            plane=self.config.plane,
            pouch_profile=self.config.pouch_profile,
        )
        self.neutral_action = (
            default_neutral_action(
                self.config.action_mode, self.config.neutral_pressure_psi
            )
            if self.config.neutral_action is None
            else _vector(self.config.neutral_action, self.size, "neutral_action")
        )
        self.lower_bounds = _vector(
            self.config.min_pressure_psi, self.size, "min_pressure_psi"
        )
        self.upper_bounds = _vector(
            self.config.max_pressure_psi, self.size, "max_pressure_psi"
        )
        if np.any(self.lower_bounds > self.upper_bounds):
            raise ValueError("minimum pressure exceeds maximum pressure")
        if np.any(self.neutral_action < self.lower_bounds) or np.any(
            self.neutral_action > self.upper_bounds
        ):
            raise ValueError("neutral action lies outside the pressure bounds")
        if float(np.dot(self.basis, self.basis)) <= 0.0:
            raise ValueError("the selected action basis cannot control this plane")
        self.integral = 0.0
        self._filtered_error_rate = 0.0
        self._previous_error: float | None = None
        self.last_step: PIDStep | None = None

    def reset(self) -> None:
        self.integral = 0.0
        self._filtered_error_rate = 0.0
        self._previous_error = None
        self.last_step = None

    @staticmethod
    def _sample_values(reference: Any) -> tuple[float, float]:
        if np.isscalar(reference):
            return float(reference), 0.0
        for position_name in ("position", "value", "angle"):
            if hasattr(reference, position_name):
                position = float(getattr(reference, position_name))
                velocity = float(getattr(reference, "velocity", 0.0))
                return position, velocity
        values = np.asarray(reference, dtype=float).reshape(-1)
        if values.size not in (1, 2):
            raise TypeError("reference must be scalar or expose position and velocity")
        return float(values[0]), float(values[1]) if values.size == 2 else 0.0

    @staticmethod
    def _project(
        projector: Any,
        desired: NDArray[np.float64],
        previous: NDArray[np.float64],
        dt: float,
    ) -> tuple[NDArray[np.float64], Any]:
        if hasattr(projector, "project"):
            result = projector.project(desired, previous, dt)
        else:
            result = projector(desired, previous, dt)
        applied = getattr(result, "applied", result)
        action = np.asarray(applied, dtype=float)
        if action.shape != desired.shape or not np.all(np.isfinite(action)):
            raise ValueError("projector returned an invalid pressure action")
        return action.copy(), result

    def update(
        self,
        measured_angle: float,
        target_angle: float,
        *,
        dt: float,
        measured_rate: float = 0.0,
        target_rate: float = 0.0,
        previous_action: ArrayLike | None = None,
        projector: Any | None = None,
    ) -> PIDStep:
        """Compute and constrain one absolute-pressure action.

        ``target_angle`` should be the target for the state that will result
        after this action (normally the reference at ``t + dt``).
        """

        dt = float(dt)
        values = np.array(
            [measured_angle, target_angle, measured_rate, target_rate, dt], dtype=float
        )
        if not np.all(np.isfinite(values)) or dt <= 0.0:
            raise ValueError("angles, rates, and positive dt must be finite")

        error = float(target_angle - measured_angle)
        supplied_error_rate = float(target_rate - measured_rate)
        if self._previous_error is None:
            finite_difference_rate = supplied_error_rate
        else:
            finite_difference_rate = (error - self._previous_error) / dt
        # Prefer measured/reference rates when callers provide them; the finite
        # difference remains a useful fallback for angle-only observations.
        raw_error_rate = (
            supplied_error_rate
            if measured_rate != 0.0 or target_rate != 0.0
            else finite_difference_rate
        )
        tau = self.config.derivative_filter_tau_s
        alpha = 1.0 if tau == 0.0 else dt / (tau + dt)
        self._filtered_error_rate += alpha * (
            raw_error_rate - self._filtered_error_rate
        )

        candidate_integral = np.clip(
            self.integral + error * dt,
            -self.config.integral_limit,
            self.config.integral_limit,
        )
        effort = (
            self.config.kp * error
            + self.config.ki * candidate_integral
            + self.config.kd * self._filtered_error_rate
        )
        desired = self.neutral_action + self.basis * effort
        previous = (
            self.neutral_action
            if previous_action is None
            else _vector(previous_action, self.size, "previous_action")
        )
        projection_result: Any | None = None
        if projector is None:
            action = np.clip(desired, self.lower_bounds, self.upper_bounds)
        else:
            action, projection_result = self._project(
                projector, desired, previous, dt
            )
            action = np.clip(action, self.lower_bounds, self.upper_bounds)

        denominator = float(np.dot(self.basis, self.basis))
        achieved_effort = float(
            np.dot(self.basis, action - self.neutral_action) / denominator
        )
        if self.config.ki > 0.0:
            candidate_integral += (
                self.config.anti_windup_gain
                * (achieved_effort - effort)
                * dt
                / self.config.ki
            )
        self.integral = float(
            np.clip(
                candidate_integral,
                -self.config.integral_limit,
                self.config.integral_limit,
            )
        )
        correction = action - desired
        span = np.maximum(self.upper_bounds - self.lower_bounds, 1e-12)
        activity = float(np.max(np.abs(correction) / span))
        self._previous_error = error
        step = PIDStep(
            action=action.copy(),
            desired_action=desired.copy(),
            effort=float(effort),
            achieved_effort=achieved_effort,
            error=error,
            error_rate=float(self._filtered_error_rate),
            integral=self.integral,
            projection_activity=activity,
            projection_result=projection_result,
        )
        self.last_step = step
        return step

    def compute(
        self,
        observation: Any,
        reference: Any | None = None,
        *,
        dt: float | None = None,
        previous_action: ArrayLike | None = None,
        projector: Any | None = None,
    ) -> NDArray[np.float64]:
        """Convenience adapter for :class:`course_project.env.TrackingObservation`."""

        angle = float(
            getattr(observation, "bend_angle", getattr(observation, "angle", np.nan))
        )
        angle_rate = float(
            getattr(
                observation,
                "bend_rate",
                getattr(observation, "angular_velocity", 0.0),
            )
        )
        if reference is None:
            reference = getattr(
                observation,
                "next_reference",
                getattr(observation, "reference", None),
            )
        if reference is None:
            raise ValueError("a reference sample is required")
        target, target_rate = self._sample_values(reference)
        resolved_dt = dt if dt is not None else getattr(observation, "dt", None)
        if resolved_dt is None:
            raise ValueError("dt is required")
        if previous_action is None:
            previous_action = getattr(observation, "previous_action", None)
        return self.update(
            angle,
            target,
            dt=float(resolved_dt),
            measured_rate=angle_rate,
            target_rate=target_rate,
            previous_action=previous_action,
            projector=projector,
        ).action


__all__ = [
    "ConstrainedPIDController",
    "PIDConfig",
    "PIDStep",
    "action_basis",
]
'''

# ----- Original embedded file: course-project/src/course_project/dashboard.py -----
_EMBEDDED_FILES['course-project/src/course_project/dashboard.py'] = r'''"""Read-only local browser viewer for recorded controller training progress."""

from __future__ import annotations

import json
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def _waiting_state(error: str | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "schema_version": 1,
        "status": "waiting",
        "updated_at": None,
        "step": 0,
        "total_steps": None,
        "episode": 0,
        "phase": "random exploration",
        "episode_rmse_deg": None,
        "tracking": [],
        "episodes": [],
    }
    if error:
        state["error"] = error
    return state


def _read_state(progress_dir: Path) -> dict[str, Any]:
    """Read one atomic logger snapshot; never expose other directory contents."""
    try:
        snapshot = (progress_dir / "live.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return _waiting_state()
    except (OSError, UnicodeError):
        return _waiting_state("The progress snapshot could not be read yet.")
    try:
        state = json.loads(
            snapshot,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("unsupported progress snapshot")
        # JSON numeric exponents can overflow to infinity even without a NaN token.
        json.dumps(state, allow_nan=False)
        return state
    except (ValueError, TypeError):
        return _waiting_state("Waiting for a valid progress snapshot.")


class _DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, progress_dir: Path, page: bytes, **kwargs: Any) -> None:
        self.progress_dir = progress_dir
        self.page = page
        super().__init__(*args, **kwargs)

    def _respond(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self._respond(200, self.page, "text/html; charset=utf-8")
        elif path == "/api/state":
            body = json.dumps(_read_state(self.progress_dir), allow_nan=False).encode("utf-8")
            self._respond(200, body, "application/json; charset=utf-8")
        elif path == "/favicon.ico":
            self._respond(204, b"", "image/x-icon")
        else:
            self._respond(404, b"Not found\n", "text/plain; charset=utf-8")

    def do_HEAD(self) -> None:
        self.do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        # One-second polling should not flood the training terminal.
        pass


def _create_server(progress_dir: Path, port: int) -> ThreadingHTTPServer:
    if not 0 <= port <= 65535:
        raise ValueError("dashboard port must be between 0 and 65535")
    page = files("course_project").joinpath("dashboard.html").read_bytes()
    handler = partial(
        _DashboardHandler,
        progress_dir=progress_dir.expanduser().resolve(),
        page=page,
    )
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def serve_dashboard(progress_dir: Path, port: int = 8765, open_browser: bool = True) -> None:
    """Serve progress on loopback until Ctrl-C, without modifying training files.

    Starting before the progress folder exists is supported. After training
    finishes, the final snapshot remains visible until this viewer is stopped.
    """
    server = _create_server(Path(progress_dir), port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Live controller dashboard: {url}", flush=True)
    print("Leave this running while training; press Ctrl-C to close the viewer.", flush=True)
    try:
        if open_browser:
            webbrowser.open(url)
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
'''

# ----- Original embedded file: course-project/src/course_project/encoding.py -----
_EMBEDDED_FILES['course-project/src/course_project/encoding.py'] = r'''"""Stable policy observation and action encoding.

The learned policy only sees signals that can also be supplied by a later
hardware adapter.  Simulator-only state such as MuJoCo generalized coordinates
is intentionally excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _vector(value: ArrayLike, size: int, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(size, float(array))
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and broadcastable to ({size},)")
    return array.copy()


@dataclass(frozen=True, slots=True)
class PolicyEncodingConfig:
    """Fixed physical scales exported with every trained policy."""

    angle_scale_rad: float = float(np.deg2rad(5.0))
    angular_rate_scale_rad_s: float = float(np.deg2rad(10.0))
    out_of_plane_scale_rad: float = float(np.deg2rad(5.0))
    normalized_clip: float = 5.0
    include_out_of_plane: bool = True
    include_supply_pressure: bool = True

    def __post_init__(self) -> None:
        for name in (
            "angle_scale_rad",
            "angular_rate_scale_rad_s",
            "out_of_plane_scale_rad",
            "normalized_clip",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")


class PolicyObservationEncoder:
    """Encode tracking state and map normalized actions to pressure setpoints.

    The observation order is deterministic and available through
    :attr:`observation_names`, so a frozen actor can validate its deployment
    contract before it is allowed to command a plant.
    """

    def __init__(
        self,
        action_size: int,
        lower_pressure_bounds: ArrayLike,
        upper_pressure_bounds: ArrayLike,
        *,
        preview_count: int,
        neutral_pressure_action: ArrayLike | None = None,
        config: PolicyEncodingConfig | None = None,
    ) -> None:
        if action_size <= 0:
            raise ValueError("action_size must be positive")
        if preview_count <= 0:
            raise ValueError("preview_count must be positive")
        self.action_size = int(action_size)
        self.preview_count = int(preview_count)
        self.config = config or PolicyEncodingConfig()
        self.lower = _vector(
            lower_pressure_bounds, self.action_size, "lower_pressure_bounds"
        )
        self.upper = _vector(
            upper_pressure_bounds, self.action_size, "upper_pressure_bounds"
        )
        if np.any(self.lower >= self.upper):
            raise ValueError("each lower pressure bound must be below its upper bound")
        self._midpoint = 0.5 * (self.lower + self.upper)
        self._half_span = 0.5 * (self.upper - self.lower)
        self.neutral = (
            self._midpoint.copy()
            if neutral_pressure_action is None
            else _vector(
                neutral_pressure_action,
                self.action_size,
                "neutral_pressure_action",
            )
        )
        if np.any(self.neutral <= self.lower) or np.any(self.neutral >= self.upper):
            raise ValueError(
                "neutral_pressure_action must lie strictly inside the pressure bounds"
            )
        self._lower_span = self.neutral - self.lower
        self._upper_span = self.upper - self.neutral

        names = ["reference_now"]
        names.extend(f"reference_preview_{index}" for index in range(self.preview_count))
        names.extend(("bend_angle", "tracking_error", "bend_rate"))
        if self.config.include_out_of_plane:
            names.append("out_of_plane_angle")
        names.extend(f"measured_pressure_{index}" for index in range(self.action_size))
        if self.config.include_supply_pressure:
            names.append("supply_or_reservoir_pressure")
        names.extend(f"previous_applied_pressure_{index}" for index in range(self.action_size))
        self.observation_names = tuple(names)

    @property
    def observation_dim(self) -> int:
        return len(self.observation_names)

    def normalize_action(self, pressure_action: ArrayLike) -> NDArray[np.float32]:
        """Map an in-bounds physical pressure command to ``[-1, 1]``."""

        pressure = _vector(pressure_action, self.action_size, "pressure_action")
        tolerance = 1e-9
        if np.any(pressure < self.lower - tolerance) or np.any(
            pressure > self.upper + tolerance
        ):
            raise ValueError("pressure_action is outside the configured bounds")
        normalized = np.where(
            pressure >= self.neutral,
            (pressure - self.neutral) / self._upper_span,
            (pressure - self.neutral) / self._lower_span,
        )
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)

    def denormalize_action(self, normalized_action: ArrayLike) -> NDArray[np.float64]:
        """Map a policy action to physical psi before deterministic projection."""

        action = _vector(normalized_action, self.action_size, "normalized_action")
        if np.any(action < -1.000001) or np.any(action > 1.000001):
            raise ValueError("normalized_action must lie in [-1, 1]")
        action = np.clip(action, -1.0, 1.0)
        return np.where(
            action >= 0.0,
            self.neutral + action * self._upper_span,
            self.neutral + action * self._lower_span,
        )

    def _measured_pressures(self, observation: Any) -> NDArray[np.float64]:
        plant = observation.plant
        if self.action_size == 3 and plant.actuator_pressures is not None:
            measured = np.asarray(plant.actuator_pressures, dtype=float)
        elif self.action_size == 4:
            measured = np.asarray(plant.segment_pressures, dtype=float)
        elif self.action_size == 20:
            measured = np.asarray(plant.pouch_pressures, dtype=float).reshape(-1)
        else:
            raise ValueError(
                "cannot infer measured-pressure layout for action size "
                f"{self.action_size}"
            )
        return _vector(measured, self.action_size, "measured pressures")

    def _normalize_pressure(self, pressure: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(
            pressure >= self.neutral,
            (pressure - self.neutral) / self._upper_span,
            (pressure - self.neutral) / self._lower_span,
        )

    def encode(self, observation: Any) -> NDArray[np.float32]:
        """Return the fixed-order, dimensionless policy observation."""

        preview = np.asarray(observation.reference_preview.positions, dtype=float)
        if preview.shape != (self.preview_count,) or not np.all(np.isfinite(preview)):
            raise ValueError(
                f"reference preview must contain {self.preview_count} finite values"
            )
        angle_scale = self.config.angle_scale_rad
        values: list[NDArray[np.float64]] = [
            np.asarray(
                [float(observation.reference.position), *preview.tolist()], dtype=float
            )
            / angle_scale,
            np.asarray(
                [
                    float(observation.bend_angle) / angle_scale,
                    float(observation.tracking_error) / angle_scale,
                    float(observation.bend_rate)
                    / self.config.angular_rate_scale_rad_s,
                ],
                dtype=float,
            ),
        ]
        if self.config.include_out_of_plane:
            values.append(
                np.asarray(
                    [
                        float(observation.out_of_plane_angle)
                        / self.config.out_of_plane_scale_rad
                    ],
                    dtype=float,
                )
            )

        measured = self._measured_pressures(observation)
        values.append(self._normalize_pressure(measured))
        if self.config.include_supply_pressure:
            reservoir = observation.plant.reservoir_pressures
            if reservoir is None:
                supply = float(np.max(self.upper))
            else:
                reservoir_array = np.asarray(reservoir, dtype=float)
                if reservoir_array.size == 0 or not np.all(np.isfinite(reservoir_array)):
                    raise ValueError("reservoir pressures must be finite and nonempty")
                supply = float(np.mean(reservoir_array))
            global_midpoint = 0.5 * (float(np.min(self.lower)) + float(np.max(self.upper)))
            global_half_span = 0.5 * (
                float(np.max(self.upper)) - float(np.min(self.lower))
            )
            values.append(np.asarray([(supply - global_midpoint) / global_half_span]))

        previous = _vector(
            observation.previous_action, self.action_size, "previous_action"
        )
        values.append(self._normalize_pressure(previous))
        encoded = np.concatenate(values)
        if encoded.shape != (self.observation_dim,) or not np.all(np.isfinite(encoded)):
            raise ValueError("encoded policy observation is invalid")
        return np.clip(
            encoded,
            -self.config.normalized_clip,
            self.config.normalized_clip,
        ).astype(np.float32)

    def manifest(self) -> dict[str, Any]:
        """Serializable observation/action contract for checkpoints and export."""

        return {
            "observation_names": list(self.observation_names),
            "action_size": self.action_size,
            "preview_count": self.preview_count,
            "lower_pressure_bounds_psi": self.lower.tolist(),
            "upper_pressure_bounds_psi": self.upper.tolist(),
            "neutral_pressure_action_psi": self.neutral.tolist(),
            "angle_scale_rad": self.config.angle_scale_rad,
            "angular_rate_scale_rad_s": self.config.angular_rate_scale_rad_s,
            "out_of_plane_scale_rad": self.config.out_of_plane_scale_rad,
            "normalized_clip": self.config.normalized_clip,
            "include_out_of_plane": self.config.include_out_of_plane,
            "include_supply_pressure": self.config.include_supply_pressure,
        }


__all__ = ["PolicyEncodingConfig", "PolicyObservationEncoder"]
'''

# ----- Original embedded file: course-project/src/course_project/env.py -----
_EMBEDDED_FILES['course-project/src/course_project/env.py'] = r'''"""Sampled-data signed-angle tracking environment.

The environment deliberately has no Gym dependency.  Its ``StepResult`` can
still be unpacked as ``observation, reward, terminated, truncated, info``.
Actions are absolute pressure commands; projection and the independent safety
supervisor are applied before the simulator advances.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from course_project.geometry import (
    BendAngles,
    Plane,
    bend_angles_from_chord,
    bend_angles_from_quaternion,
)
from course_project.plants import ArmObservation, SoftArmPlant
from course_project.projection import PressureProjector
from course_project.references import Reference, ReferencePreview, ReferenceSample
from course_project.safety import SafetySupervisor


@dataclass(slots=True)
class RewardConfig:
    """Weights for a negative-cost tracking reward."""

    angle_error: float = 1.0
    out_of_plane: float = 0.1
    pressure_rate: float = 1e-3
    projection: float = 0.1
    fault: float = 10.0

    def __post_init__(self) -> None:
        for name in (
            "angle_error",
            "out_of_plane",
            "pressure_rate",
            "projection",
            "fault",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"reward weight {name} must be finite and nonnegative")
            setattr(self, name, value)


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    angle_error: float
    out_of_plane: float
    pressure_rate: float
    projection: float
    fault: float

    @property
    def total(self) -> float:
        return -float(
            self.angle_error
            + self.out_of_plane
            + self.pressure_rate
            + self.projection
            + self.fault
        )


@dataclass(slots=True)
class AngleTrackingConfig:
    """Geometry, preview, reward, and episode options."""

    plane: Plane = "yz"
    angle_mode: Literal["orientation", "chord"] = "orientation"
    base_position: ArrayLike = field(
        # The packaged simulator's mount is at z=0.576 m and the arm hangs
        # toward -z.  Keep this configurable for alternate XML models.
        default_factory=lambda: np.array([0.0, 0.0, 0.576], dtype=float)
    )
    longitudinal_axis: ArrayLike = (0.0, 0.0, -1.0)
    preview_steps: int | None = None
    preview_offsets_s: ArrayLike | None = None
    max_duration_s: float | None = None
    max_abs_out_of_plane: float | None = None
    terminate_on_fault: bool = True
    default_fill_rate_psi_s: float = 1e6
    default_vent_rate_psi_s: float = 1e6
    total_pressure_cap_psi: float | None = None
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        if self.plane not in ("yz", "xz"):
            raise ValueError("plane must be 'yz' or 'xz'")
        if self.angle_mode not in ("orientation", "chord"):
            raise ValueError("angle_mode must be 'orientation' or 'chord'")
        self.base_position = np.asarray(self.base_position, dtype=float)
        self.longitudinal_axis = np.asarray(self.longitudinal_axis, dtype=float)
        if self.base_position.shape != (3,) or not np.all(
            np.isfinite(self.base_position)
        ):
            raise ValueError("base_position must contain three finite values")
        if self.longitudinal_axis.shape != (3,) or not np.all(
            np.isfinite(self.longitudinal_axis)
        ) or np.linalg.norm(self.longitudinal_axis) == 0.0:
            raise ValueError("longitudinal_axis must be a finite nonzero 3-vector")
        if self.preview_steps is not None and (
            not isinstance(self.preview_steps, int) or self.preview_steps < 1
        ):
            raise ValueError("preview_steps must be a positive integer")
        if self.preview_offsets_s is not None:
            offsets = np.asarray(self.preview_offsets_s, dtype=float)
            if (
                offsets.ndim != 1
                or offsets.size == 0
                or not np.all(np.isfinite(offsets))
                or np.any(offsets <= 0.0)
                or np.any(np.diff(offsets) <= 0.0)
            ):
                raise ValueError(
                    "preview_offsets_s must be a strictly increasing sequence "
                    "of positive finite times"
                )
            self.preview_offsets_s = offsets.copy()
        if self.preview_steps is not None and self.preview_offsets_s is not None:
            raise ValueError(
                "set only one of preview_steps or preview_offsets_s"
            )
        if self.max_duration_s is not None:
            self.max_duration_s = float(self.max_duration_s)
            if not np.isfinite(self.max_duration_s) or self.max_duration_s <= 0.0:
                raise ValueError("max_duration_s must be finite and positive")
        if self.max_abs_out_of_plane is not None:
            self.max_abs_out_of_plane = float(self.max_abs_out_of_plane)
            if (
                not np.isfinite(self.max_abs_out_of_plane)
                or self.max_abs_out_of_plane < 0.0
            ):
                raise ValueError("max_abs_out_of_plane must be finite and nonnegative")
        for name in ("default_fill_rate_psi_s", "default_vent_rate_psi_s"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, value)

    @property
    def preview_count(self) -> int:
        """Number of future reference positions exposed to a policy."""

        if self.preview_offsets_s is not None:
            return int(np.asarray(self.preview_offsets_s).size)
        if self.preview_steps is not None:
            return self.preview_steps
        return 3

    def resolved_preview_offsets(self, dt: float) -> NDArray[np.float64]:
        """Resolve configured look-ahead horizons to seconds."""

        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if self.preview_offsets_s is not None:
            return np.asarray(self.preview_offsets_s, dtype=float).copy()
        if self.preview_steps is not None:
            return dt * np.arange(1, self.preview_steps + 1, dtype=float)
        return np.array([0.05, 0.10, 0.20], dtype=float)


@dataclass(frozen=True, slots=True)
class TrackingObservation:
    """Controller-facing state and correctly aligned reference information."""

    plant: ArmObservation
    bend_angle: float
    out_of_plane_angle: float
    bend_rate: float
    out_of_plane_rate: float
    reference: ReferenceSample
    next_reference: ReferenceSample
    reference_preview: ReferencePreview
    previous_action: NDArray[np.float64]
    dt: float

    @property
    def time(self) -> float:
        return self.plant.time

    @property
    def angle(self) -> float:
        return self.bend_angle

    @property
    def angular_velocity(self) -> float:
        return self.bend_rate

    @property
    def target(self) -> float:
        return self.reference.position

    @property
    def next_target(self) -> float:
        return self.next_reference.position

    @property
    def tracking_error(self) -> float:
        return self.reference.position - self.bend_angle

    def as_vector(self, *, include_pouch_pressures: bool = True) -> NDArray[np.float64]:
        """Flatten the state for a policy without imposing normalization."""

        components = [
            np.array(
                [
                    self.bend_angle,
                    self.bend_rate,
                    self.out_of_plane_angle,
                    self.out_of_plane_rate,
                    self.reference.position,
                    self.reference.velocity,
                ],
                dtype=float,
            ),
            self.reference_preview.positions,
            self.reference_preview.velocities,
            self.previous_action,
        ]
        if include_pouch_pressures:
            components.append(self.plant.pouch_pressures.reshape(-1))
        return np.concatenate(components)


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: TrackingObservation
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping[str, Any]

    def __iter__(self):
        yield self.observation
        yield self.reward
        yield self.terminated
        yield self.truncated
        yield self.info


class AngleTrackingEnv:
    """Closed-loop environment shared by PID and learned controllers."""

    def __init__(
        self,
        plant: SoftArmPlant,
        reference: Reference,
        *,
        projector: Any | None = None,
        safety: Any | None = None,
        config: AngleTrackingConfig | None = None,
    ) -> None:
        self.plant = plant
        self.reference_signal = reference
        self.config = config or AngleTrackingConfig()
        lower, upper = plant.pressure_bounds
        self.projector = projector or PressureProjector(
            lower_bounds=lower,
            upper_bounds=upper,
            fill_rates=self.config.default_fill_rate_psi_s,
            vent_rates=self.config.default_vent_rate_psi_s,
            total_pressure_cap=self.config.total_pressure_cap_psi,
        )
        self.safety = safety
        self.dt = plant.dt
        self._home_quaternion: NDArray[np.float64] | None = None
        self._neutral_bend = 0.0
        self._neutral_oop = 0.0
        self._previous_angles: BendAngles | None = None
        self._observation: TrackingObservation | None = None
        self._last_action = plant.neutral_action.copy()
        self._fault_count = 0
        self._was_latched = False

    @property
    def observation(self) -> TrackingObservation:
        if self._observation is None:
            raise RuntimeError("call reset() before using the environment")
        return self._observation

    @property
    def action_size(self) -> int:
        return self.plant.action_size

    @property
    def fault_count(self) -> int:
        return self._fault_count

    def _angles(self, observation: ArmObservation) -> BendAngles:
        if self.config.angle_mode == "orientation":
            return bend_angles_from_quaternion(
                observation.tip_quaternion,
                plane=self.config.plane,
                longitudinal_axis=self.config.longitudinal_axis,
                reference_quaternion=self._home_quaternion,
            )
        return bend_angles_from_chord(
            self.config.base_position,
            observation.tip_position,
            plane=self.config.plane,
            neutral_bend=self._neutral_bend,
            neutral_out_of_plane=self._neutral_oop,
        )

    def _make_observation(
        self, plant_observation: ArmObservation, angles: BendAngles
    ) -> TrackingObservation:
        if self._previous_angles is None:
            bend_rate = 0.0
            oop_rate = 0.0
        else:
            bend_rate = (angles.bend - self._previous_angles.bend) / self.dt
            oop_rate = (
                angles.out_of_plane - self._previous_angles.out_of_plane
            ) / self.dt
        time = plant_observation.time
        # With no override the policy sees short-, medium-, and longer-horizon
        # intent at 50/100/200 ms. ``preview_steps`` retains the former
        # consecutive-tick behavior for existing callers.
        offsets = self.config.resolved_preview_offsets(self.dt)
        state = TrackingObservation(
            plant=plant_observation,
            bend_angle=angles.bend,
            out_of_plane_angle=angles.out_of_plane,
            bend_rate=float(bend_rate),
            out_of_plane_rate=float(oop_rate),
            reference=self.reference_signal.sample(time),
            next_reference=self.reference_signal.sample(time + self.dt),
            reference_preview=self.reference_signal.preview(time, offsets),
            previous_action=self._last_action.copy(),
            dt=self.dt,
        )
        self._previous_angles = angles
        return state

    def reset(self) -> TrackingObservation:
        plant_observation = self.plant.reset()
        if self.safety is not None and hasattr(self.safety, "reset"):
            self.safety.reset()
        self._last_action = self.plant.neutral_action.copy()
        self._fault_count = 0
        self._was_latched = False
        self._previous_angles = None
        if self.config.angle_mode == "orientation":
            self._home_quaternion = plant_observation.tip_quaternion.copy()
            self._neutral_bend = 0.0
            self._neutral_oop = 0.0
        else:
            self._home_quaternion = None
            neutral = bend_angles_from_chord(
                self.config.base_position,
                plant_observation.tip_position,
                plane=self.config.plane,
            )
            self._neutral_bend = neutral.bend
            self._neutral_oop = neutral.out_of_plane
        angles = self._angles(plant_observation)
        self._observation = self._make_observation(plant_observation, angles)
        return self._observation

    def _projection_activity(self, projection: Any) -> float:
        activity = getattr(projection, "activity", None)
        if activity is None:
            desired = np.asarray(projection.applied, dtype=float)
            correction = np.asarray(getattr(projection, "correction", 0.0), dtype=float)
            return float(np.mean(np.abs(correction) > 1e-10)) if desired.size else 0.0
        if hasattr(activity, "fraction"):
            return float(activity.fraction)
        array = np.asarray(activity)
        return float(np.mean(array))

    def _measured_action_pressures(
        self, observation: ArmObservation
    ) -> NDArray[np.float64]:
        if self.plant.mode == "calibrated_three":
            if observation.actuator_pressures is not None:
                return observation.actuator_pressures.copy()
            return observation.segment_pressures[1:].copy()
        if self.plant.mode == "segments_four":
            return observation.segment_pressures.copy()
        return observation.pouch_pressures.reshape(-1).copy()

    def _apply_safety(
        self,
        action: NDArray[np.float64],
        observation: TrackingObservation,
    ) -> tuple[NDArray[np.float64], Any | None]:
        if self.safety is None:
            return action, None
        recheck_options = (
            {"allow_same_timestamp": True}
            if isinstance(self.safety, SafetySupervisor) else {}
        )
        result = self.safety.apply(
            action,
            timestamp=observation.time,
            bend=observation.bend_angle,
            out_of_plane=observation.out_of_plane_angle,
            pressures=self._measured_action_pressures(observation.plant),
            **recheck_options,
        )
        applied = np.asarray(result.applied_command, dtype=float)
        if applied.shape != (self.action_size,) or not np.all(np.isfinite(applied)):
            raise ValueError("safety supervisor returned an invalid fallback action")
        self._record_safety_status(result.status)
        return applied.copy(), result

    def _record_safety_status(self, status: Any) -> None:
        latched = bool(status.latched)
        if latched and not self._was_latched:
            self._fault_count += 1
        self._was_latched = latched

    def _reward(
        self,
        observation: TrackingObservation,
        action_delta: NDArray[np.float64],
        projection_activity: float,
        faulted: bool,
    ) -> RewardBreakdown:
        weights = self.config.reward
        error = observation.reference.position - observation.bend_angle
        return RewardBreakdown(
            angle_error=weights.angle_error * error * error,
            out_of_plane=(
                weights.out_of_plane * observation.out_of_plane_angle**2
            ),
            pressure_rate=(
                weights.pressure_rate
                * float(np.mean((action_delta / self.dt) ** 2))
            ),
            projection=weights.projection * float(projection_activity),
            fault=weights.fault * float(faulted),
        )

    def step(self, desired_action: ArrayLike) -> StepResult:
        """Project and apply one action, scoring the resulting ``t + dt`` state."""

        current = self.observation
        desired = np.asarray(desired_action, dtype=float)
        if desired.shape != (self.action_size,) or not np.all(np.isfinite(desired)):
            raise ValueError(
                f"desired action must be finite with shape ({self.action_size},)"
            )
        projection = self.projector.project(desired, self._last_action, self.dt)
        projected = np.asarray(projection.applied, dtype=float)
        applied, safety_result = self._apply_safety(projected, current)
        action_delta = applied - self._last_action
        plant_observation = self.plant.step(applied)
        self._last_action = applied.copy()
        angles = self._angles(plant_observation)
        next_observation = self._make_observation(plant_observation, angles)
        self._observation = next_observation

        # An action can move a safe current state beyond the safety envelope.
        # Check that resulting state now, including on the final episode tick.
        post_step_safety = None
        if self.safety is not None and hasattr(self.safety, "check"):
            post_step_safety = self.safety.check(
                timestamp=next_observation.time,
                bend=next_observation.bend_angle,
                out_of_plane=next_observation.out_of_plane_angle,
                pressures=self._measured_action_pressures(next_observation.plant),
            )
            self._record_safety_status(post_step_safety)

        activity = self._projection_activity(projection)
        faulted = bool(
            (safety_result is not None and safety_result.status.latched)
            or (post_step_safety is not None and post_step_safety.latched)
        )
        reward_parts = self._reward(
            next_observation, action_delta, activity, faulted
        )
        oop_terminated = bool(
            self.config.max_abs_out_of_plane is not None
            and abs(next_observation.out_of_plane_angle)
            > self.config.max_abs_out_of_plane
        )
        terminated = oop_terminated or (
            self.config.terminate_on_fault and faulted
        )
        truncated = bool(
            self.config.max_duration_s is not None
            and next_observation.time + 1e-12 >= self.config.max_duration_s
        )
        info: dict[str, Any] = {
            "desired_action": desired.copy(),
            "projected_action": projected.copy(),
            "applied_action": applied.copy(),
            "projection": projection,
            "projection_activity": activity,
            "safety": safety_result,
            "post_step_safety": post_step_safety,
            "faulted": faulted,
            "fault_count": self._fault_count,
            "reward_breakdown": reward_parts,
            "reference_time": next_observation.time,
        }
        return StepResult(
            observation=next_observation,
            reward=reward_parts.total,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    def close(self) -> None:
        self.plant.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


SoftArmTrackingEnv = AngleTrackingEnv


__all__ = [
    "AngleTrackingConfig",
    "AngleTrackingEnv",
    "RewardBreakdown",
    "RewardConfig",
    "SoftArmTrackingEnv",
    "StepResult",
    "TrackingObservation",
]
'''

# ----- Original embedded file: course-project/src/course_project/evaluation.py -----
_EMBEDDED_FILES['course-project/src/course_project/evaluation.py'] = r'''"""Rollout collection and controller-comparison metrics."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from course_project.env import AngleTrackingEnv, TrackingObservation


@dataclass(frozen=True, slots=True)
class RolloutSample:
    time: float
    bend_angle: float
    reference_angle: float
    out_of_plane_angle: float
    desired_action: NDArray[np.float64]
    applied_action: NDArray[np.float64]
    projection_activity: float
    faulted: bool
    fault_count: int
    reward: float

    @property
    def error(self) -> float:
        return self.reference_angle - self.bend_angle


@dataclass(frozen=True, slots=True)
class RolloutMetrics:
    """Scalar summaries used for PID/RL comparisons.

    Angle fields are radians. ``pressure_variation_psi`` is the mean absolute
    per-channel command change between control samples; ``total_pressure_variation_psi``
    is their sum across all transitions and channels.
    """

    angle_rmse_rad: float
    angle_max_error_rad: float
    pressure_variation_psi: float
    total_pressure_variation_psi: float
    projection_activity: float
    projection_step_fraction: float
    out_of_plane_max_rad: float
    fault_count: int
    sample_count: int
    duration_s: float

    @property
    def angle_rmse_deg(self) -> float:
        return float(np.rad2deg(self.angle_rmse_rad))

    @property
    def angle_max_error_deg(self) -> float:
        return float(np.rad2deg(self.angle_max_error_rad))

    @property
    def out_of_plane_max_deg(self) -> float:
        return float(np.rad2deg(self.out_of_plane_max_rad))

    # Concise aliases for reporting code.
    @property
    def rmse(self) -> float:
        return self.angle_rmse_rad

    @property
    def max_error(self) -> float:
        return self.angle_max_error_rad

    @property
    def oop_max(self) -> float:
        return self.out_of_plane_max_rad

    @property
    def faults(self) -> int:
        return self.fault_count

    def as_dict(self) -> dict[str, float | int]:
        return {
            "angle_rmse_rad": self.angle_rmse_rad,
            "angle_rmse_deg": self.angle_rmse_deg,
            "angle_max_error_rad": self.angle_max_error_rad,
            "angle_max_error_deg": self.angle_max_error_deg,
            "pressure_variation_psi": self.pressure_variation_psi,
            "total_pressure_variation_psi": self.total_pressure_variation_psi,
            "projection_activity": self.projection_activity,
            "projection_step_fraction": self.projection_step_fraction,
            "out_of_plane_max_rad": self.out_of_plane_max_rad,
            "out_of_plane_max_deg": self.out_of_plane_max_deg,
            "fault_count": self.fault_count,
            "sample_count": self.sample_count,
            "duration_s": self.duration_s,
        }


@dataclass(frozen=True, slots=True)
class RolloutResult:
    samples: tuple[RolloutSample, ...]
    metrics: RolloutMetrics
    total_reward: float
    terminated: bool
    truncated: bool
    final_observation: TrackingObservation


def compute_rollout_metrics(
    samples: Sequence[RolloutSample],
    *,
    initial_action: ArrayLike | None = None,
) -> RolloutMetrics:
    """Compute all proposal-facing metrics from aligned rollout samples."""

    if not samples:
        raise ValueError("at least one rollout sample is required")
    errors = np.asarray([sample.error for sample in samples], dtype=float)
    oop = np.asarray([sample.out_of_plane_angle for sample in samples], dtype=float)
    activity = np.asarray([sample.projection_activity for sample in samples], dtype=float)
    actions = np.stack([sample.applied_action for sample in samples])
    if initial_action is None:
        differences = np.diff(actions, axis=0)
    else:
        initial = np.asarray(initial_action, dtype=float)
        if initial.shape != actions.shape[1:]:
            raise ValueError("initial_action shape does not match rollout actions")
        differences = np.diff(np.concatenate((initial[None, ...], actions), axis=0), axis=0)
    if differences.size:
        abs_differences = np.abs(differences)
        mean_variation = float(np.mean(abs_differences))
        total_variation = float(np.sum(abs_differences))
    else:
        mean_variation = 0.0
        total_variation = 0.0
    times = np.asarray([sample.time for sample in samples], dtype=float)
    # Environment timestamps are episode-relative and the first logged sample
    # follows one control tick, so duration runs from reset at t=0 to the final
    # sample (rather than from the first sample to the last).
    duration = float(times[-1])
    return RolloutMetrics(
        angle_rmse_rad=float(np.sqrt(np.mean(errors**2))),
        angle_max_error_rad=float(np.max(np.abs(errors))),
        pressure_variation_psi=mean_variation,
        total_pressure_variation_psi=total_variation,
        projection_activity=float(np.mean(activity)),
        projection_step_fraction=float(np.mean(activity > 0.0)),
        out_of_plane_max_rad=float(np.max(np.abs(oop))),
        fault_count=max(sample.fault_count for sample in samples),
        sample_count=len(samples),
        duration_s=duration,
    )


def _controller_action(
    controller: Any,
    observation: TrackingObservation,
    env: AngleTrackingEnv,
) -> NDArray[np.float64]:
    compute = getattr(controller, "compute", controller)
    if not callable(compute):
        raise TypeError("controller must be callable or provide compute(observation)")
    try:
        parameters = inspect.signature(compute).parameters
    except (TypeError, ValueError):
        parameters = {}
    kwargs: dict[str, Any] = {}
    if "projector" in parameters:
        kwargs["projector"] = env.projector
    action = np.asarray(compute(observation, **kwargs), dtype=float)
    # A constrained PID projects internally to update its integral.  Send its
    # original request to the environment so projection is logged exactly once
    # in the authoritative plant path.
    last_step = getattr(controller, "last_step", None)
    if last_step is not None and hasattr(last_step, "desired_action"):
        return np.asarray(last_step.desired_action, dtype=float).copy()
    return action


def rollout(
    env: AngleTrackingEnv,
    controller: Any,
    *,
    duration_s: float | None = None,
    steps: int | None = None,
    reset: bool = True,
    on_sample: Callable[[AngleTrackingEnv, RolloutSample], None] | None = None,
) -> RolloutResult:
    """Run a deterministic sampled-data rollout and compute aligned metrics."""

    if (duration_s is None) == (steps is None):
        raise ValueError("provide exactly one of duration_s or steps")
    if duration_s is not None:
        duration_s = float(duration_s)
        if not np.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        step_count = int(np.ceil(duration_s / env.dt - 1e-12))
    else:
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError("steps must be a positive integer")
        step_count = steps

    if reset:
        observation = env.reset()
        reset_controller = getattr(controller, "reset", None)
        if callable(reset_controller):
            reset_controller()
    else:
        observation = env.observation
    initial_action = observation.previous_action.copy()
    samples: list[RolloutSample] = []
    total_reward = 0.0
    terminated = False
    truncated = False
    for _ in range(step_count):
        desired = _controller_action(controller, observation, env)
        result = env.step(desired)
        observation = result.observation
        total_reward += result.reward
        samples.append(
            RolloutSample(
                time=observation.time,
                bend_angle=observation.bend_angle,
                reference_angle=observation.reference.position,
                out_of_plane_angle=observation.out_of_plane_angle,
                desired_action=np.asarray(result.info["desired_action"], dtype=float).copy(),
                applied_action=np.asarray(result.info["applied_action"], dtype=float).copy(),
                projection_activity=float(result.info["projection_activity"]),
                faulted=bool(result.info["faulted"]),
                fault_count=int(result.info["fault_count"]),
                reward=float(result.reward),
            )
        )
        if on_sample is not None:
            on_sample(env, samples[-1])
        terminated = result.terminated
        truncated = result.truncated
        if terminated or truncated:
            break
    if not samples:
        raise RuntimeError("rollout produced no samples")
    return RolloutResult(
        samples=tuple(samples),
        metrics=compute_rollout_metrics(samples, initial_action=initial_action),
        total_reward=float(total_reward),
        terminated=terminated,
        truncated=truncated,
        final_observation=observation,
    )


evaluate_controller = rollout


__all__ = [
    "RolloutMetrics",
    "RolloutResult",
    "RolloutSample",
    "compute_rollout_metrics",
    "evaluate_controller",
    "rollout",
]
'''

# ----- Original embedded file: course-project/src/course_project/experiment.py -----
_EMBEDDED_FILES['course-project/src/course_project/experiment.py'] = r'''"""Opinionated, simulation-first wiring for the course project.

The lower-level modules are intentionally reusable.  This module supplies one
documented experiment setup that follows the proposal: signed bend tracking at
100 Hz, a recurrent-policy observation contract, deterministic pressure
projection, an independent safety envelope, and a matched PID baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from course_project.controllers import ConstrainedPIDController, PIDConfig
from course_project.encoding import PolicyObservationEncoder
from course_project.env import (
    AngleTrackingConfig,
    AngleTrackingEnv,
    RewardConfig,
    TrackingObservation,
)
from course_project.plants import ActionMode, SoftArmPlant, SoftArmPlantConfig
from course_project.projection import PressureProjector
from course_project.references import (
    ComplexWaveformReference,
    QuinticReference,
    Reference,
    SineReference,
    SmoothMultiSineReference,
)
from course_project.safety import SafetyConfig, SafetySupervisor

ReferenceKind = Literal["sine", "multisine", "quintic", "complex"]


@dataclass(frozen=True, slots=True)
class SimulationExperimentConfig:
    """Reproducible nominal simulation and task settings.

    The pressure slew and safety values are conservative simulation defaults,
    not commissioned hardware limits.  They are deliberately exposed here so
    hardware-specific values can replace them later without changing the
    learned-policy interface.
    """

    action_mode: ActionMode = "calibrated_three"
    control_hz: float = 100.0
    seed: int = 0
    settle_time_s: float = 3.0
    episode_duration_s: float = 20.0
    reference_kind: ReferenceKind = "multisine"
    amplitude_deg: float = 4.0
    frequency_hz: float = 0.08
    fill_rate_psi_s: float = 6.0
    vent_rate_psi_s: float = 8.0
    max_abs_bend_deg: float = 20.0
    max_abs_out_of_plane_deg: float = 12.0

    def __post_init__(self) -> None:
        positive = (
            "control_hz",
            "episode_duration_s",
            "max_abs_bend_deg",
            "max_abs_out_of_plane_deg",
        )
        nonnegative = (
            "settle_time_s",
            "amplitude_deg",
            "frequency_hz",
            "fill_rate_psi_s",
            "vent_rate_psi_s",
        )
        for name in positive:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        for name in nonnegative:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.reference_kind not in ("sine", "multisine", "quintic", "complex"):
            raise ValueError("unknown reference_kind")


def build_reference(config: SimulationExperimentConfig) -> Reference:
    """Create the configured held-out or training reference in radians."""

    amplitude = float(np.deg2rad(config.amplitude_deg))
    if config.reference_kind == "sine":
        return SineReference(amplitude, config.frequency_hz)
    if config.reference_kind == "quintic":
        return QuinticReference(
            start=0.0,
            end=amplitude,
            duration=max(1.0, 0.6 * config.episode_duration_s),
            start_time=0.1 * config.episode_duration_s,
        )
    if config.reference_kind == "complex":
        return ComplexWaveformReference(
            amplitude=amplitude,
            frequency_hz=config.frequency_hz,
            duration=config.episode_duration_s,
            seed=config.seed + 17,
        )

    # The absolute weights sum to one, so ``amplitude_deg`` remains the
    # maximum possible excursion even when all components align.
    weights = np.array([0.45, 0.35, 0.20])
    center_frequency = max(config.frequency_hz, 1e-6)
    frequencies = center_frequency * np.array([0.625, 1.125, 1.75])
    return SmoothMultiSineReference.from_seed(
        amplitudes=amplitude * weights,
        frequencies_hz=frequencies,
        seed=config.seed + 17,
    )


def build_tracking_environment(
    config: SimulationExperimentConfig | None = None,
    *,
    simulator: Any | None = None,
) -> AngleTrackingEnv:
    """Build the proposal-aligned nominal environment."""

    resolved = config or SimulationExperimentConfig()
    plant = SoftArmPlant(
        SoftArmPlantConfig(
            action_mode=resolved.action_mode,
            control_hz=resolved.control_hz,
            seed=resolved.seed,
            settle_time_s=resolved.settle_time_s,
        ),
        simulator=simulator,
    )
    lower, upper = plant.pressure_bounds
    measured_lower, measured_upper = plant.measured_pressure_bounds
    projector = PressureProjector(
        lower_bounds=lower,
        upper_bounds=upper,
        fill_rates=resolved.fill_rate_psi_s,
        vent_rates=resolved.vent_rate_psi_s,
    )
    safety = SafetySupervisor(
        SafetyConfig(
            max_abs_bend=float(np.deg2rad(resolved.max_abs_bend_deg)),
            max_abs_out_of_plane=float(np.deg2rad(resolved.max_abs_out_of_plane_deg)),
            pressure_lower_bounds=measured_lower,
            pressure_upper_bounds=measured_upper,
            command_pressure_lower_bounds=lower,
            command_pressure_upper_bounds=upper,
            fallback_command=plant.neutral_action,
            max_timestamp_gap=2.5 * plant.dt,
            # The calibrated simulator includes 0.002 psi sensor noise, so a
            # measured value infinitesimally below zero is not a hard fault.
            pressure_tolerance=0.05,
        )
    )
    return AngleTrackingEnv(
        plant,
        build_reference(resolved),
        projector=projector,
        safety=safety,
        config=AngleTrackingConfig(
            plane="yz",
            angle_mode="orientation",
            max_duration_s=resolved.episode_duration_s,
            max_abs_out_of_plane=float(np.deg2rad(resolved.max_abs_out_of_plane_deg)),
            reward=RewardConfig(
                angle_error=100.0,
                out_of_plane=25.0,
                pressure_rate=2e-4,
                projection=0.05,
                fault=25.0,
            ),
        ),
    )


def build_policy_encoder(env: AngleTrackingEnv) -> PolicyObservationEncoder:
    """Build the fixed policy contract from a configured environment."""

    lower, upper = env.plant.pressure_bounds
    return PolicyObservationEncoder(
        env.action_size,
        lower,
        upper,
        preview_count=env.config.preview_count,
        neutral_pressure_action=env.plant.neutral_action,
    )


def build_pid_controller(env: AngleTrackingEnv) -> ConstrainedPIDController:
    """Build the matched constrained PID benchmark for ``env``."""

    lower, upper = env.plant.pressure_bounds
    return ConstrainedPIDController(
        PIDConfig(
            action_mode=env.plant.mode,
            plane=env.config.plane,
            neutral_action=env.plant.neutral_action,
            min_pressure_psi=lower,
            max_pressure_psi=upper,
        )
    )


class RecurrentPolicyController:
    """Deterministic evaluation adapter for a trained recurrent actor."""

    def __init__(self, agent: Any, encoder: PolicyObservationEncoder) -> None:
        if agent.config.observation_dim != encoder.observation_dim:
            raise ValueError("agent and encoder observation dimensions differ")
        if agent.config.action_dim != encoder.action_size:
            raise ValueError("agent and encoder action dimensions differ")
        self.agent = agent
        self.encoder = encoder

    def reset(self) -> None:
        self.agent.reset_hidden()

    def compute(self, observation: TrackingObservation) -> NDArray[np.float64]:
        normalized = self.agent.act(self.encoder.encode(observation), deterministic=True)
        return self.encoder.denormalize_action(normalized)


__all__ = [
    "RecurrentPolicyController",
    "ReferenceKind",
    "SimulationExperimentConfig",
    "build_pid_controller",
    "build_policy_encoder",
    "build_reference",
    "build_tracking_environment",
]
'''

# ----- Original embedded file: course-project/src/course_project/geometry.py -----
_EMBEDDED_FILES['course-project/src/course_project/geometry.py'] = r'''"""Geometry helpers for reducing arm pose to signed bending angles.

The default convention matches the simulated hanging arm: the arm is
nominally aligned with ``-z`` and bending toward ``+y`` (segment S2) is
positive.  All angles are returned in radians.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

Plane = Literal["yz", "xz"]
QuaternionOrder = Literal["wxyz", "xyzw"]


@dataclass(frozen=True, slots=True)
class BendAngles:
    """Signed in-plane and out-of-plane angles for a unit direction vector."""

    bend: float
    out_of_plane: float
    direction: tuple[float, float, float]


def _vector3(value: npt.ArrayLike, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _unit_vector(value: npt.ArrayLike, name: str) -> np.ndarray:
    vector = _vector3(value, name)
    norm = float(np.linalg.norm(vector))
    if norm <= np.finfo(float).eps:
        raise ValueError(f"{name} must have nonzero length")
    return vector / norm


def _rotation_matrix(
    quaternion: npt.ArrayLike,
    quaternion_order: QuaternionOrder,
) -> np.ndarray:
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("quaternion must contain only finite values")
    norm = float(np.linalg.norm(q))
    if norm <= np.finfo(float).eps:
        raise ValueError("quaternion must have nonzero norm")
    q = q / norm

    if quaternion_order == "wxyz":
        w, x, y, z = q
    elif quaternion_order == "xyzw":
        x, y, z, w = q
    else:
        raise ValueError("quaternion_order must be 'wxyz' or 'xyzw'")

    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _wrap_to_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _angles_from_direction(
    direction: npt.ArrayLike,
    *,
    plane: Plane,
    neutral_bend: float,
    neutral_out_of_plane: float,
) -> BendAngles:
    if plane not in ("yz", "xz"):
        raise ValueError("plane must be 'yz' or 'xz'")
    if not np.isfinite(neutral_bend) or not np.isfinite(neutral_out_of_plane):
        raise ValueError("neutral angle offsets must be finite")

    unit = _unit_vector(direction, "direction")
    if plane == "yz":
        lateral, orthogonal = unit[1], unit[0]
    else:
        lateral, orthogonal = unit[0], unit[1]

    # The simulated arm hangs along -z, so -direction_z is the positive axial
    # component.  This maps a straight hanging arm to zero rather than pi.
    bend = _wrap_to_pi(float(np.arctan2(lateral, -unit[2])) - neutral_bend)
    out_of_plane = float(
        np.arctan2(orthogonal, np.hypot(lateral, unit[2]))
        - neutral_out_of_plane
    )
    return BendAngles(
        bend=bend,
        out_of_plane=out_of_plane,
        direction=(float(unit[0]), float(unit[1]), float(unit[2])),
    )


def bend_angles_from_quaternion(
    quaternion: npt.ArrayLike,
    *,
    plane: Plane = "yz",
    neutral_bend: float = 0.0,
    neutral_out_of_plane: float = 0.0,
    quaternion_order: QuaternionOrder = "wxyz",
    longitudinal_axis: npt.ArrayLike = (0.0, 0.0, -1.0),
    reference_quaternion: npt.ArrayLike | None = None,
) -> BendAngles:
    """Estimate bend from the orientation of the arm's longitudinal axis.

    ``quaternion`` describes the distal frame.  If ``reference_quaternion`` is
    supplied, the distal orientation is first expressed in that reference
    frame (normally the arm-base frame).  MuJoCo uses the default ``wxyz``
    quaternion order.
    """

    distal_rotation = _rotation_matrix(quaternion, quaternion_order)
    if reference_quaternion is None:
        relative_rotation = distal_rotation
    else:
        reference_rotation = _rotation_matrix(
            reference_quaternion, quaternion_order
        )
        relative_rotation = reference_rotation.T @ distal_rotation

    axis = _unit_vector(longitudinal_axis, "longitudinal_axis")
    direction = relative_rotation @ axis
    return _angles_from_direction(
        direction,
        plane=plane,
        neutral_bend=neutral_bend,
        neutral_out_of_plane=neutral_out_of_plane,
    )


def bend_angles_from_chord(
    base_position: npt.ArrayLike,
    tip_position: npt.ArrayLike,
    *,
    plane: Plane = "yz",
    neutral_bend: float = 0.0,
    neutral_out_of_plane: float = 0.0,
) -> BendAngles:
    """Estimate bend from the base-to-tip chord direction."""

    base = _vector3(base_position, "base_position")
    tip = _vector3(tip_position, "tip_position")
    return _angles_from_direction(
        tip - base,
        plane=plane,
        neutral_bend=neutral_bend,
        neutral_out_of_plane=neutral_out_of_plane,
    )


# Readable aliases for callers that prefer the quantity before the source.
quaternion_bend_angles = bend_angles_from_quaternion
chord_bend_angles = bend_angles_from_chord


__all__ = [
    "BendAngles",
    "Plane",
    "QuaternionOrder",
    "bend_angles_from_chord",
    "bend_angles_from_quaternion",
    "chord_bend_angles",
    "quaternion_bend_angles",
]
'''

# ----- Original embedded file: course-project/src/course_project/plants/__init__.py -----
_EMBEDDED_FILES['course-project/src/course_project/plants/__init__.py'] = r'''"""Plant interfaces for the soft-arm control experiments."""

from .soft_arm import (
    ActionMode,
    ArmObservation,
    SoftArmPlant,
    SoftArmPlantConfig,
    action_size,
    default_neutral_action,
)

__all__ = [
    "ActionMode",
    "ArmObservation",
    "SoftArmPlant",
    "SoftArmPlantConfig",
    "action_size",
    "default_neutral_action",
]
'''

# ----- Original embedded file: course-project/src/course_project/plants/soft_arm.py -----
_EMBEDDED_FILES['course-project/src/course_project/plants/soft_arm.py'] = r'''"""A small, mode-independent interface to :mod:`soft_robotic_arm`.

The simulator exposes two related plants.  The calibrated plant has a sealed
S1 reservoir and accepts three segment commands, while the coursework plant
can accept four segment commands or twenty independent pouch commands.  This
module keeps that difference at the plant boundary so controllers and
evaluation code can use one observation type.

All actions passed through this interface are **absolute pressures in psi**.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ActionMode: TypeAlias = Literal[
    "calibrated_three", "segments_four", "pouches_twenty"
]

_ACTION_SIZES: dict[str, int] = {
    "calibrated_three": 3,
    "segments_four": 4,
    "pouches_twenty": 20,
}


def _normalise_mode(mode: str) -> ActionMode:
    value = str(mode).strip().lower()
    aliases = {
        "calibrated": "calibrated_three",
        "three": "calibrated_three",
        "3": "calibrated_three",
        "segments": "segments_four",
        "four": "segments_four",
        "4": "segments_four",
        "pouches": "pouches_twenty",
        "twenty": "pouches_twenty",
        "20": "pouches_twenty",
    }
    value = aliases.get(value, value)
    if value not in _ACTION_SIZES:
        choices = ", ".join(_ACTION_SIZES)
        raise ValueError(f"unknown action mode {mode!r}; expected one of {choices}")
    return value  # type: ignore[return-value]


def action_size(mode: ActionMode | str) -> int:
    """Return the flat controller action size for ``mode``."""

    return _ACTION_SIZES[_normalise_mode(mode)]


def default_neutral_action(
    mode: ActionMode | str, pressure_psi: float | None = None
) -> NDArray[np.float64]:
    """Return the nominal absolute-pressure command for an action mode.

    The calibrated plant's sealed 2 psi S1 reservoir is balanced by the fitted
    ``[S2, S3, S4] = [4.5, 1.8, 4.5]`` operating point.  The fully actuated
    teaching plants use a symmetric 4.5 psi midpoint, leaving equal authority
    to fill or vent.  Passing ``pressure_psi`` explicitly retains the useful
    uniform-pressure override.
    """

    resolved_mode = _normalise_mode(mode)
    if pressure_psi is None:
        if resolved_mode == "calibrated_three":
            return np.array([4.5, 1.8, 4.5], dtype=float)
        return np.full(action_size(resolved_mode), 4.5, dtype=float)
    pressure = float(pressure_psi)
    if not np.isfinite(pressure) or pressure < 0.0:
        raise ValueError("neutral pressure must be finite and nonnegative")
    return np.full(action_size(resolved_mode), pressure, dtype=float)


@dataclass(frozen=True, slots=True)
class ArmObservation:
    """Common plant observation, independent of the command layout.

    Quaternion samples use MuJoCo's ``[w, x, y, z]`` convention.  ``time`` is
    zeroed after the neutral settling/calibration phase, so the first returned
    sample of an episode is at ``t=0``.
    """

    time: float
    tip_position: NDArray[np.float64]
    tip_quaternion: NDArray[np.float64]
    tip_velocity: NDArray[np.float64]
    pouch_pressures: NDArray[np.float64]
    segment_pressures: NDArray[np.float64]
    reservoir_pressures: NDArray[np.float64] | None = None
    actuator_pressures: NDArray[np.float64] | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def tip_pos(self) -> NDArray[np.float64]:
        """Compatibility alias matching the upstream observation key."""

        return self.tip_position

    @property
    def tip_quat(self) -> NDArray[np.float64]:
        """Compatibility alias matching the upstream observation key."""

        return self.tip_quaternion

    @property
    def tip_vel(self) -> NDArray[np.float64]:
        """Compatibility alias matching the upstream observation key."""

        return self.tip_velocity

    @property
    def measured_pressures(self) -> NDArray[np.float64]:
        """All twenty measured pouch pressures, arranged ``(S, P)``."""

        return self.pouch_pressures

    @property
    def tip_pose(self) -> NDArray[np.float64]:
        """Position followed by the ``wxyz`` orientation quaternion."""

        return np.concatenate((self.tip_position, self.tip_quaternion))

    def __getitem__(self, key: str) -> Any:
        """Offer the familiar dictionary keys without giving up typed fields."""

        aliases = {
            "tip_pos": "tip_position",
            "tip_quat": "tip_quaternion",
            "tip_vel": "tip_velocity",
        }
        name = aliases.get(key, key)
        if hasattr(self, name):
            return getattr(self, name)
        return self.raw[key]


@dataclass(slots=True)
class SoftArmPlantConfig:
    """Configuration for :class:`SoftArmPlant`."""

    action_mode: ActionMode = "calibrated_three"
    control_hz: float = 100.0
    seed: int | None = 0
    neutral_pressure_psi: float | None = None
    neutral_action: ArrayLike | None = None
    settle_time_s: float = 1.0
    reservoir_pressure_psi: float = 2.0
    topology: Literal["parallel", "coupled"] = "parallel"
    min_pressure_psi: float = 0.0
    max_pressure_psi: float = 9.0
    simulator_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.action_mode = _normalise_mode(self.action_mode)
        self.control_hz = float(self.control_hz)
        self.settle_time_s = float(self.settle_time_s)
        self.min_pressure_psi = float(self.min_pressure_psi)
        self.max_pressure_psi = float(self.max_pressure_psi)
        if not np.isfinite(self.control_hz) or self.control_hz <= 0.0:
            raise ValueError("control_hz must be positive and finite")
        if not np.isfinite(self.settle_time_s) or self.settle_time_s < 0.0:
            raise ValueError("settle_time_s must be finite and nonnegative")
        if (
            not np.isfinite(self.min_pressure_psi)
            or not np.isfinite(self.max_pressure_psi)
            or self.min_pressure_psi > self.max_pressure_psi
        ):
            raise ValueError("invalid pressure limits")
        if self.neutral_pressure_psi is not None:
            self.neutral_pressure_psi = float(self.neutral_pressure_psi)
            if (
                not np.isfinite(self.neutral_pressure_psi)
                or self.neutral_pressure_psi < 0.0
            ):
                raise ValueError(
                    "neutral_pressure_psi must be finite and nonnegative"
                )


class SoftArmPlant:
    """Uniform adapter around the calibrated and coursework simulators."""

    def __init__(
        self,
        config: SoftArmPlantConfig | None = None,
        *,
        simulator: Any | None = None,
        simulator_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or SoftArmPlantConfig()
        self.mode: ActionMode = _normalise_mode(self.config.action_mode)
        self.dt = 1.0 / self.config.control_hz
        self._simulator_factory = simulator_factory
        self.sim = simulator if simulator is not None else self._make_simulator()
        self._validate_simulator_timestep()
        self.neutral_action = self._validate_action(
            default_neutral_action(self.mode, self.config.neutral_pressure_psi)
            if self.config.neutral_action is None
            else self.config.neutral_action,
            clip=False,
        )
        self._time_origin = 0.0
        self.home_observation: ArmObservation | None = None
        self.last_observation: ArmObservation | None = None
        self.last_action = self.neutral_action.copy()

    @property
    def action_size(self) -> int:
        return action_size(self.mode)

    @property
    def action_shape(self) -> tuple[int, ...]:
        """The controller-facing action shape (always flat)."""

        return (self.action_size,)

    @property
    def pressure_bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Command limits, accounting for calibrated regulator gain and bias.

        A 9 psi setpoint is not a 9 psi chamber pressure in the calibrated
        plant. Invert its live regulator parameters before projecting actions
        so the commanded steady-state chamber pressure stays inside the
        configured physical limit. Sensor noise remains independently checked.
        """

        lower, upper = self.measured_pressure_bounds
        if self.mode == "calibrated_three":
            gain = self._active_calibration_parameter("actuator_pressure_gain", 1.0)
            bias = self._active_calibration_parameter("actuator_pressure_bias", 0.0)
            if np.any(gain <= 0.0):
                raise ValueError("actuator pressure gain must be positive")
            # The simulator applies bias only above zero and clips at zero.
            upper = np.minimum(upper, np.maximum(0.0, (upper - bias) / gain))
            if np.any(lower > upper):
                raise ValueError("calibrated pressure envelope has no feasible commands")
        return lower, upper

    @property
    def measured_pressure_bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Physical chamber/sensor bounds, distinct from regulator setpoints."""

        return (
            np.full(self.action_size, self.config.min_pressure_psi),
            np.full(self.action_size, self.config.max_pressure_psi),
        )

    def _active_calibration_parameter(self, name: str, default: float) -> NDArray[np.float64]:
        value = np.asarray(getattr(self.sim, name, default), dtype=float)
        if value.shape == (4,):
            columns = np.asarray(getattr(self.sim, "actuator_columns", [1, 2, 3]))
            value = value[columns]
        try:
            value = np.broadcast_to(value, (3,))
        except ValueError as error:
            raise ValueError(f"{name} must describe the three active columns") from error
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must contain only finite values")
        return value.copy()

    def _validate_simulator_timestep(self) -> None:
        """Reject rates that upstream rounding cannot execute exactly."""

        if hasattr(self.sim, "n_sub_steps") and hasattr(self.sim, "model"):
            actual_dt = float(self.sim.n_sub_steps) * float(self.sim.model.opt.timestep)
        elif hasattr(self.sim, "dt"):
            actual_dt = float(self.sim.dt)
        elif hasattr(self.sim, "control_dt"):
            actual_dt = float(self.sim.control_dt)
        else:
            return
        if not np.isfinite(actual_dt) or not np.isclose(
            actual_dt, self.dt, rtol=1e-10, atol=1e-12
        ):
            raise ValueError(
                f"simulator timestep {actual_dt:g} s does not match the requested "
                f"control timestep {self.dt:g} s; choose an exactly supported control_hz"
            )

    def _make_simulator(self) -> Any:
        if self._simulator_factory is not None:
            return self._simulator_factory(
                mode=self.mode,
                control_hz=self.config.control_hz,
                seed=self.config.seed,
            )

        from soft_robotic_arm import make_calibrated_sim, make_sim

        overrides = dict(self.config.simulator_overrides)
        if self.mode == "calibrated_three":
            return make_calibrated_sim(
                reservoir_pressure_psi=self.config.reservoir_pressure_psi,
                control_hz=self.config.control_hz,
                topology=self.config.topology,
                seed=self.config.seed,
                **overrides,
            )
        return make_sim(
            control_hz=self.config.control_hz,
            seed=self.config.seed,
            **overrides,
        )

    def _validate_action(
        self, action: ArrayLike, *, clip: bool = False
    ) -> NDArray[np.float64]:
        command = np.asarray(action, dtype=float)
        if self.mode == "pouches_twenty" and command.shape == (4, 5):
            command = command.reshape(-1)
        if command.shape != self.action_shape:
            raise ValueError(
                f"{self.mode} action must have shape {self.action_shape}; "
                f"got {command.shape}"
            )
        if not np.all(np.isfinite(command)):
            raise ValueError("pressure action must contain only finite values")
        lower, upper = self.pressure_bounds
        if clip:
            command = np.clip(command, lower, upper)
        elif np.any(command < lower) or np.any(command > upper):
            raise ValueError(
                "absolute pressure action is outside the configured bounds "
                f"[{self.config.min_pressure_psi}, {self.config.max_pressure_psi}] psi"
            )
        return command.copy()

    def _simulator_action(self, flat_action: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.mode == "pouches_twenty":
            return flat_action.reshape(4, 5)
        return flat_action

    @staticmethod
    def _array(raw: Mapping[str, Any], key: str, shape: tuple[int, ...]) -> NDArray[np.float64]:
        value = np.asarray(raw[key], dtype=float)
        if value.shape != shape:
            raise ValueError(f"simulator observation {key!r} has shape {value.shape}, expected {shape}")
        return value.copy()

    def _convert_observation(self, raw: Mapping[str, Any]) -> ArmObservation:
        pouches = self._array(raw, "pouch_pressures", (4, 5))
        segments = np.asarray(raw.get("segment_pressures", pouches.mean(axis=1)), dtype=float)
        reservoir_raw = raw.get("reservoir_pressures")
        actuator_raw = raw.get("actuator_pressures")
        return ArmObservation(
            time=float(raw["time"]) - self._time_origin,
            tip_position=self._array(raw, "tip_pos", (3,)),
            tip_quaternion=self._array(raw, "tip_quat", (4,)),
            tip_velocity=self._array(raw, "tip_vel", (3,)),
            pouch_pressures=pouches,
            segment_pressures=np.asarray(segments, dtype=float).copy(),
            reservoir_pressures=(
                None if reservoir_raw is None else np.asarray(reservoir_raw, dtype=float).copy()
            ),
            actuator_pressures=(
                None if actuator_raw is None else np.asarray(actuator_raw, dtype=float).copy()
            ),
            raw=dict(raw),
        )

    def reset(
        self,
        *,
        settle_time_s: float | None = None,
        neutral_action: ArrayLike | None = None,
    ) -> ArmObservation:
        """Reset, settle at neutral pressure, and record the zero-angle pose."""

        settle = self.config.settle_time_s if settle_time_s is None else float(settle_time_s)
        if not np.isfinite(settle) or settle < 0.0:
            raise ValueError("settle_time_s must be finite and nonnegative")
        neutral = self.neutral_action if neutral_action is None else self._validate_action(neutral_action)
        raw = self.sim.reset()
        for _ in range(int(np.ceil(settle / self.dt - 1e-12))):
            raw = self.sim.step(self._simulator_action(neutral))
        self._time_origin = float(raw["time"])
        observation = self._convert_observation(raw)
        self.home_observation = observation
        self.last_observation = observation
        self.last_action = neutral.copy()
        return observation

    def step(self, action: ArrayLike) -> ArmObservation:
        """Apply one finite, in-bounds absolute-pressure command."""

        command = self._validate_action(action)
        raw = self.sim.step(self._simulator_action(command))
        observation = self._convert_observation(raw)
        self.last_action = command
        self.last_observation = observation
        return observation

    def observe(self) -> ArmObservation:
        observation = self._convert_observation(self.sim.observe())
        self.last_observation = observation
        return observation

    def render_frame(self, *args: Any, **kwargs: Any) -> Any:
        return self.sim.render_frame(*args, **kwargs)

    def close(self) -> None:
        close = getattr(self.sim, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "ActionMode",
    "ArmObservation",
    "SoftArmPlant",
    "SoftArmPlantConfig",
    "action_size",
    "default_neutral_action",
]
'''

# ----- Original embedded file: course-project/src/course_project/progress.py -----
_EMBEDDED_FILES['course-project/src/course_project/progress.py'] = r'''"""Recorded training progress, distinct from held-out controller accuracy.

The callback records observations from the existing training loop. It does not
change learning, replay, the simulated plant, or evaluation. Matplotlib and
PyTorch are imported only by the functions that need them.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _dump_json(value: Any) -> str:
    return json.dumps(value, default=_json_default, allow_nan=False, sort_keys=True)


def _result_dict(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    if is_dataclass(result) and not isinstance(result, type):
        return asdict(result)
    return {
        key: getattr(result, key)
        for key in (
            "total_steps",
            "updates",
            "episode_returns",
            "episode_lengths",
            "final_metrics",
        )
    }


def _episode_arrays(result: Mapping[str, Any]) -> tuple[list[float], list[int]]:
    returns = [float(value) for value in result.get("episode_returns", [])]
    lengths = [int(value) for value in result.get("episode_lengths", [])]
    if len(returns) != len(lengths):
        raise ValueError("episode returns and lengths must have the same length")
    if any(length <= 0 for length in lengths):
        raise ValueError("episode lengths must be positive")
    if not np.all(np.isfinite(returns)):
        raise ValueError("episode returns must be finite")
    return returns, lengths


def _plot_progress(
    path: Path,
    episodes: list[dict[str, Any]],
    updates: list[dict[str, Any]],
    *,
    checkpoint_only: bool = False,
    algorithm: str = "sac",
) -> None:
    # Use an explicit Agg canvas without changing another application's backend.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ppo_keys = {"policy_gradient_loss", "value_loss", "entropy_loss", "approx_kl"}
    is_ppo = algorithm == "ppo" or any(
        ppo_keys.intersection(record["metrics"]) for record in updates
    )
    figure = Figure(figsize=(12, 4.8 if checkpoint_only else 8), constrained_layout=True)
    FigureCanvasAgg(figure)
    if checkpoint_only:
        reward_axis, length_axis = figure.subplots(1, 2)
    else:
        axes = figure.subplots(2, 2)
        reward_axis, length_axis, loss_axis, alpha_axis = axes.flat
    figure.suptitle(
        "Training progress — training reward is not held-out tracking accuracy",
        fontsize=13,
    )
    reward_axis.set_title("Episode reward, normalized for episode length")
    reward_axis.set_ylabel("Training reward / control step")
    length_axis.set_title("Collected episode lengths")
    length_axis.set_ylabel("Episode length (control steps)")
    for axis in (reward_axis, length_axis):
        axis.set_xlabel("Cumulative collected environment steps")
        axis.grid(alpha=0.25)
    if episodes:
        steps = np.cumsum([episode["length"] for episode in episodes])
        normalized = [episode["return"] / episode["length"] for episode in episodes]
        reward_axis.plot(steps, normalized, "o-", color="#2464a5", label="Recorded episodes")
        length_axis.plot(
            steps,
            [episode["length"] for episode in episodes],
            "o-",
            color="#7950a2",
        )
        partial = [index for index, episode in enumerate(episodes) if episode.get("partial")]
        if partial:
            reward_axis.scatter(
                steps[partial],
                np.asarray(normalized)[partial],
                marker="s",
                s=65,
                color="#d87924",
                label="Training-budget boundary (partial episode)",
                zorder=3,
            )
        reward_axis.legend(fontsize=8)
    else:
        for axis in (reward_axis, length_axis):
            axis.text(
                0.5, 0.5, "No completed episode recorded yet", ha="center", transform=axis.transAxes
            )

    if checkpoint_only:
        figure.supxlabel(
            (
                "Per-update loss history was not recorded in this checkpoint."
                if is_ppo
                else "Per-update loss and alpha history was not recorded in this checkpoint."
            ),
            fontsize=9,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)
        figure.clear()
        return

    loss_axis.set_title(f"{'PPO' if is_ppo else 'SAC'} update losses (not tracking error)")
    loss_axis.set_ylabel("Training loss (dimensionless)")
    alpha_axis.set_title("PPO entropy loss" if is_ppo else "SAC entropy coefficient")
    alpha_axis.set_ylabel("Entropy loss (dimensionless)" if is_ppo else "Alpha (dimensionless)")
    for axis in (loss_axis, alpha_axis):
        axis.set_xlabel("Environment step at learning update")
        axis.grid(alpha=0.25)
    loss_keys = (
        (("policy_gradient_loss", "Policy"), ("value_loss", "Value"))
        if is_ppo
        else (
            ("actor_loss", "Actor"),
            ("critic1_loss", "Critic 1"),
            ("critic2_loss", "Critic 2"),
        )
    )
    for key, label in loss_keys:
        values = [(record["step"], record["metrics"].get(key)) for record in updates]
        values = [
            (step, float(value))
            for step, value in values
            if value is not None and np.isfinite(value)
        ]
        if values:
            loss_axis.plot(*zip(*values, strict=True), marker=".", label=label)
    entropy_key = "entropy_loss" if is_ppo else "alpha"
    alpha_values = [
        (record["step"], float(record["metrics"][entropy_key]))
        for record in updates
        if record["metrics"].get(entropy_key) is not None
        and np.isfinite(record["metrics"][entropy_key])
    ]
    if alpha_values:
        alpha_axis.plot(*zip(*alpha_values, strict=True), marker=".", color="#248652")
    if loss_axis.lines:
        loss_axis.legend(fontsize=8)
    missing_message = "No learning-update metrics recorded yet"
    for axis in (loss_axis, alpha_axis):
        if not axis.lines:
            axis.text(0.5, 0.5, missing_message, ha="center", transform=axis.transAxes)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    figure.clear()


class TrainingProgressLogger:
    """Flush actual callback events and refresh a plot after every episode.

    ``finish(result)`` adds a final partial episode that the training loop records
    in ``TrainingResult`` but does not emit as an episode callback. Repeated
    finish calls do not duplicate it. Use a fresh output directory per run.
    """

    def __init__(
        self,
        output_dir: str | Path,
        metadata: Mapping[str, Any],
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "events.jsonl"
        self.plot_path = self.output_dir / "training-progress.png"
        self.summary_path = self.output_dir / "training-summary.json"
        self.live_path = self.output_dir / "live.json"
        if self.events_path.exists() and self.events_path.stat().st_size:
            raise FileExistsError(
                f"Progress already exists at {self.events_path}; choose a fresh output directory"
            )
        self.metadata = dict(metadata)
        self.algorithm = str(self.metadata.get("algorithm", "sac")).lower()
        self.episodes: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self._finished = False
        self._clock = clock
        self._wall_clock = wall_clock
        self._last_publish_clock: float | None = None
        self._step = 0
        self._episode_number = 1
        self._next_episode_pending = False
        self._tracking: deque[dict[str, float]] = deque(maxlen=600)
        self._last_tracking_point: dict[str, float] | None = None
        self._last_observation_time: float | None = None
        self._last_sample_time: float | None = None
        self._error_rms_deg = 0.0
        self._error_count = 0
        config = self.metadata.get("training_config")
        config = config if isinstance(config, Mapping) else {}
        self._total_steps = config.get("total_steps")
        self._random_steps = int(config.get("random_steps", 0))
        self._append("metadata", self.metadata)
        self._publish_live(force=True)

    def _publish_live(self, *, force: bool = False) -> None:
        """Replace the snapshot atomically; readers never see half-written JSON."""
        now = self._clock()
        if (
            not force
            and self._last_publish_clock is not None
            and now - self._last_publish_clock < 1.0
        ):
            return
        rmse = self._error_rms_deg if self._error_count else None
        state = {
            "schema_version": 1,
            "status": "finished" if self._finished else "training",
            "updated_at": self._wall_clock(),
            "step": self._step,
            "total_steps": self._total_steps,
            "episode": self._episode_number,
            "algorithm": self.algorithm,
            "phase": (
                "random exploration"
                if self._random_steps > 0 and self._step <= self._random_steps
                else "policy exploration"
            ),
            "episode_rmse_deg": rmse,
            "tracking": list(self._tracking),
            "episodes": self.episodes,
        }
        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.output_dir,
                prefix=".live-",
                suffix=".json.tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write(_dump_json(state) + "\n")
            os.replace(temporary_path, self.live_path)
            self._last_publish_clock = now
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def on_step(self, step: int, observation: Any) -> None:
        """Observe raw simulator state without changing the environment or learner.

        The live trace samples about 10 Hz and keeps the latest 30 simulated
        seconds. RMSE uses every valid control step, not just plotted samples.
        Generic environments without angle-tracking observations still report
        step progress, but do not fabricate an angle trace.
        """
        if self._finished:
            raise RuntimeError("Cannot append training steps after finish")
        first_step = self._step == 0 and int(step) > 0
        self._step = int(step)
        try:
            time_s = float(observation.time)
            actual_deg = math.degrees(float(observation.bend_angle))
            reference = getattr(observation, "reference", None)
            target = getattr(reference, "position", None)
            if target is None:
                target = getattr(reference, "target", getattr(observation, "target", None))
            target_deg = math.degrees(float(target))
            error_deg = target_deg - actual_deg
        except (AttributeError, TypeError, ValueError, OverflowError):
            self._publish_live(force=first_step)
            return
        if not all(math.isfinite(value) for value in (time_s, target_deg, actual_deg, error_deg)):
            self._publish_live(force=first_step)
            return
        if self._next_episode_pending or (
            self._last_observation_time is not None and time_s < self._last_observation_time
        ):
            self._tracking.clear()
            self._last_sample_time = None
            self._last_tracking_point = None
            self._error_rms_deg = 0.0
            self._error_count = 0
            self._episode_number = max(self._episode_number + 1, len(self.episodes) + 1)
            self._next_episode_pending = False
        self._last_observation_time = time_s
        self._error_count += 1
        # Weighted hypot computes the RMS without overflowing error squares.
        self._error_rms_deg = math.hypot(
            self._error_rms_deg * math.sqrt((self._error_count - 1) / self._error_count),
            error_deg / math.sqrt(self._error_count),
        )
        self._last_tracking_point = {
            "time_s": time_s,
            "target_deg": target_deg,
            "actual_deg": actual_deg,
        }
        if self._last_sample_time is None or time_s - self._last_sample_time >= 0.1 - 1e-9:
            self._tracking.append(self._last_tracking_point)
            self._last_sample_time = time_s
        while self._tracking and self._tracking[0]["time_s"] < time_s - 30.0:
            self._tracking.popleft()
        self._publish_live(force=first_step)

    def _append(self, event: str, payload: Mapping[str, Any]) -> None:
        line = _dump_json({"event": event, "payload": dict(payload)})
        # Closing each append flushes the record, preserving it after interruption.
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def __call__(self, event: str, payload: Mapping[str, Any]) -> None:
        if self._finished:
            raise RuntimeError("Cannot append training events after finish")
        payload = dict(payload)
        self._append(event, payload)
        if event == "update":
            self.updates.append(
                {"step": int(payload["step"]), "metrics": dict(payload.get("metrics") or {})}
            )
        elif event == "episode":
            episode = {
                "step": int(payload["step"]),
                "return": float(payload["return"]),
                "length": int(payload["length"]),
                "partial": False,
            }
            _episode_arrays(
                {"episode_returns": [episode["return"]], "episode_lengths": [episode["length"]]}
            )
            self.episodes.append(episode)
            self._step = episode["step"]
            self._episode_number = max(self._episode_number, len(self.episodes))
            self._next_episode_pending = True
            _plot_progress(self.plot_path, self.episodes, self.updates, algorithm=self.algorithm)
        self._publish_live()

    def finish(self, result: Any) -> Path:
        """Save the training result and render its complete, recorded history."""
        result_dict = _result_dict(result)
        returns, lengths = _episode_arrays(result_dict)
        if len(self.episodes) > len(returns):
            raise ValueError(
                "More episode callbacks were recorded than the training result contains"
            )
        for episode, value, length in zip(self.episodes, returns, lengths, strict=False):
            if episode["length"] != length or not np.isclose(episode["return"], value):
                raise ValueError("Episode callbacks do not match the training result")
        for index in range(len(self.episodes), len(returns)):
            episode = {
                "step": int(sum(lengths[: index + 1])),
                "return": returns[index],
                "length": lengths[index],
                "partial": True,
            }
            self.episodes.append(episode)
            self._append("episode", {**episode, "source": "training_result_budget_boundary"})
        summary = {
            "metadata": self.metadata,
            "training_result": result_dict,
            "episodes": self.episodes,
            "recorded_update_count": len(self.updates),
            "interpretation": "Training reward is not held-out tracking accuracy.",
        }
        if not self._finished:
            self._append("finish", {"total_steps": result_dict.get("total_steps", 0)})
        self.summary_path.write_text(_dump_json(summary) + "\n", encoding="utf-8")
        _plot_progress(self.plot_path, self.episodes, self.updates, algorithm=self.algorithm)
        self._step = int(result_dict.get("total_steps", self._step))
        if self.episodes:
            self._episode_number = len(self.episodes)
        if self._last_tracking_point is not None and (
            not self._tracking or self._tracking[-1] != self._last_tracking_point
        ):
            self._tracking.append(self._last_tracking_point)
        self._finished = True
        self._publish_live(force=True)
        return self.plot_path


def plot_checkpoint_progress(checkpoint_path: str | Path, output_dir: str | Path) -> Path:
    """Plot episode history from a trusted local checkpoint, not invented losses.

    Checkpoints can contain Python serialization: only load files you trust.
    Saved checkpoints contain final update metrics but no metric time series;
    their two-panel plot explicitly notes that limitation.
    """
    from zipfile import ZipFile, is_zipfile

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    is_ppo = False
    if is_zipfile(checkpoint_path):
        with ZipFile(checkpoint_path) as archive:
            is_ppo = {"data", "policy.pth", "_stable_baselines3_version"}.issubset(
                archive.namelist()
            )
    if is_ppo:
        from .rl.ppo import load_ppo_checkpoint

        _, metadata = load_ppo_checkpoint(checkpoint_path, device="cpu")
        result = metadata.get("training_result")
    else:
        import torch

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        result = checkpoint.get("extra", {}).get("training_result")
    if not isinstance(result, Mapping):
        history_name = "training_result" if is_ppo else "extra.training_result"
        raise TypeError(f"Checkpoint has no {history_name} episode history")
    returns, lengths = _episode_arrays(result)
    episodes = [
        {"return": value, "length": length, "partial": False}
        for value, length in zip(returns, lengths, strict=True)
    ]
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "training-progress.png"
    algorithm = "ppo" if is_ppo else "sac"
    _plot_progress(path, episodes, [], checkpoint_only=True, algorithm=algorithm)
    summary = {
        "source_checkpoint": str(checkpoint_path),
        "algorithm": algorithm,
        "training_result": dict(result),
        "recorded_update_history_available": False,
        "partial_episode_status_available": False,
        "interpretation": "Training reward is not held-out tracking accuracy.",
    }
    (output_dir / "training-summary.json").write_text(_dump_json(summary) + "\n", encoding="utf-8")
    return path


__all__ = ["TrainingProgressLogger", "plot_checkpoint_progress"]
'''

# ----- Original embedded file: course-project/src/course_project/projection.py -----
_EMBEDDED_FILES['course-project/src/course_project/projection.py'] = r'''"""Projection of desired pouch pressures onto actuator constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class ProjectionActivity:
    """Diagnostics showing which constraints changed the requested command."""

    lower_bound: np.ndarray
    upper_bound: np.ndarray
    fill_slew: np.ndarray
    vent_slew: np.ndarray
    total_pressure: bool
    projected: np.ndarray

    @property
    def any(self) -> bool:
        return bool(np.any(self.projected))

    @property
    def fraction(self) -> float:
        return float(np.mean(self.projected))


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Applied pressure and differences from the prior and desired commands."""

    applied: np.ndarray
    delta: np.ndarray
    correction: np.ndarray
    activity: ProjectionActivity

    @property
    def command(self) -> np.ndarray:
        """Alias for ``applied``."""

        return self.applied


@dataclass(slots=True)
class PressureProjector:
    """Euclidean projection onto pressure, slew, and optional sum constraints.

    ``fill_rates`` and ``vent_rates`` are nonnegative magnitudes in pressure
    units per second.  Arrays may have any channel layout, including ``(4, 5)``
    for all pouches.  Scalar configuration values are broadcast to the shape of
    the command supplied to :meth:`project`.
    """

    lower_bounds: npt.ArrayLike
    upper_bounds: npt.ArrayLike
    fill_rates: npt.ArrayLike
    vent_rates: npt.ArrayLike
    total_pressure_cap: float | None = None

    def __post_init__(self) -> None:
        lower, upper, fill, vent = np.broadcast_arrays(
            np.asarray(self.lower_bounds, dtype=float),
            np.asarray(self.upper_bounds, dtype=float),
            np.asarray(self.fill_rates, dtype=float),
            np.asarray(self.vent_rates, dtype=float),
        )
        if not all(np.all(np.isfinite(array)) for array in (lower, upper, fill, vent)):
            raise ValueError("pressure bounds and slew rates must be finite")
        if np.any(lower > upper):
            raise ValueError("every lower bound must be at most its upper bound")
        if np.any(fill < 0.0) or np.any(vent < 0.0):
            raise ValueError("fill_rates and vent_rates must be nonnegative")

        self.lower_bounds = np.array(lower, copy=True)
        self.upper_bounds = np.array(upper, copy=True)
        self.fill_rates = np.array(fill, copy=True)
        self.vent_rates = np.array(vent, copy=True)

        if self.total_pressure_cap is not None:
            cap = float(self.total_pressure_cap)
            if not np.isfinite(cap):
                raise ValueError("total_pressure_cap must be finite")
            if cap < 0.0:
                raise ValueError("total_pressure_cap must be nonnegative")
            if lower.ndim > 0 and cap < float(np.sum(lower)):
                raise ValueError("total_pressure_cap is below the sum of lower bounds")
            self.total_pressure_cap = cap

    def _configuration_for_shape(
        self, shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        arrays: list[np.ndarray] = []
        for name in ("lower_bounds", "upper_bounds", "fill_rates", "vent_rates"):
            value = np.asarray(getattr(self, name), dtype=float)
            try:
                broadcast = np.broadcast_to(value, shape)
            except ValueError as error:
                raise ValueError(
                    f"{name} with shape {value.shape} cannot be broadcast to command shape {shape}"
                ) from error
            arrays.append(np.array(broadcast, copy=True))
        return arrays[0], arrays[1], arrays[2], arrays[3]

    def project(
        self,
        desired: npt.ArrayLike,
        previous: npt.ArrayLike,
        dt: float,
    ) -> ProjectionResult:
        """Project ``desired`` and return the feasible command and diagnostics.

        ``delta`` is ``applied - previous`` (the physical command step), while
        ``correction`` is ``applied - desired`` (the projection intervention).
        """

        desired_array = np.asarray(desired, dtype=float)
        previous_array = np.asarray(previous, dtype=float)
        if desired_array.shape != previous_array.shape:
            raise ValueError("desired and previous commands must have the same shape")
        if desired_array.size == 0:
            raise ValueError("pressure commands must contain at least one channel")
        if not np.all(np.isfinite(desired_array)):
            raise ValueError("desired command must contain only finite values")
        if not np.all(np.isfinite(previous_array)):
            raise ValueError("previous command must contain only finite values")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")

        lower, upper, fill, vent = self._configuration_for_shape(desired_array.shape)
        if np.any(previous_array < lower) or np.any(previous_array > upper):
            raise ValueError("previous command must satisfy the static pressure bounds")

        slew_lower = previous_array - vent * dt
        slew_upper = previous_array + fill * dt
        effective_lower = np.maximum(lower, slew_lower)
        effective_upper = np.minimum(upper, slew_upper)
        if np.any(effective_lower > effective_upper):
            raise ValueError("static and slew constraints have no feasible intersection")

        unconstrained_sum_solution = np.clip(
            desired_array, effective_lower, effective_upper
        )
        total_pressure_active = False
        applied = unconstrained_sum_solution
        if self.total_pressure_cap is not None:
            cap = self.total_pressure_cap
            minimum_total = float(np.sum(effective_lower))
            if minimum_total > cap + 1e-12:
                raise ValueError(
                    "total_pressure_cap is infeasible at this step under the vent slew limit"
                )
            if float(np.sum(unconstrained_sum_solution)) > cap + 1e-12:
                total_pressure_active = True
                applied = _project_box_with_sum_cap(
                    desired_array, effective_lower, effective_upper, cap
                )

        correction = applied - desired_array
        tolerance = 1e-10
        projected = np.abs(correction) > tolerance
        activity = ProjectionActivity(
            lower_bound=desired_array < lower - tolerance,
            upper_bound=desired_array > upper + tolerance,
            fill_slew=desired_array > slew_upper + tolerance,
            vent_slew=desired_array < slew_lower - tolerance,
            total_pressure=total_pressure_active,
            projected=projected,
        )
        return ProjectionResult(
            applied=np.array(applied, copy=True),
            delta=np.array(applied - previous_array, copy=True),
            correction=np.array(correction, copy=True),
            activity=activity,
        )


def _project_box_with_sum_cap(
    desired: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    cap: float,
) -> np.ndarray:
    """Project onto ``lower <= x <= upper`` and ``sum(x) <= cap``."""

    low_multiplier = 0.0
    high_multiplier = max(0.0, float(np.max(desired - lower)))
    # Keep the feasible (high) side of the bracket so floating-point error does
    # not return a command just above the total-pressure cap.
    for _ in range(100):
        multiplier = 0.5 * (low_multiplier + high_multiplier)
        candidate = np.clip(desired - multiplier, lower, upper)
        if float(np.sum(candidate)) > cap:
            low_multiplier = multiplier
        else:
            high_multiplier = multiplier
    return np.clip(desired - high_multiplier, lower, upper)


__all__ = ["PressureProjector", "ProjectionActivity", "ProjectionResult"]
'''

# ----- Original embedded file: course-project/src/course_project/randomization.py -----
_EMBEDDED_FILES['course-project/src/course_project/randomization.py'] = r'''"""Episode-level domain randomization for simulation training.

Nominal evaluation should remain deterministic, so this module is deliberately
opt-in.  :class:`RandomizedTrackingEnvironment` rebuilds the upstream
``soft_robotic_arm`` simulator on every reset, then delegates the task wiring
to :func:`course_project.experiment.build_tracking_environment`.

The upstream package is imported only while an episode is being built.  This
keeps configuration, sampling, and unit tests usable without importing MuJoCo.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Self

import numpy as np

from course_project.experiment import (
    SimulationExperimentConfig,
    build_tracking_environment,
)
from course_project.plants import ActionMode

Range = tuple[float, float]
EnvironmentBuilder = Callable[..., Any]
SimulatorBuilder = Callable[[SimulationExperimentConfig, "DomainParameters"], Any]

_ACTION_MODES = frozenset(
    {"calibrated_three", "segments_four", "pouches_twenty"}
)


def _validate_range(
    name: str,
    value: Range,
    *,
    strictly_positive: bool = False,
) -> Range:
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    lower, upper = (float(value[0]), float(value[1]))
    minimum = 0.0 if strictly_positive else -np.inf
    if (
        not np.isfinite(lower)
        or not np.isfinite(upper)
        or lower > upper
        or lower <= minimum
    ):
        qualifier = "positive finite" if strictly_positive else "finite"
        raise ValueError(
            f"{name} must be an ordered pair of {qualifier} values"
        )
    return lower, upper


@dataclass(frozen=True, slots=True)
class DomainRandomizationConfig:
    """Modest multiplicative ranges around the measured simulator.

    ``reservoir_pressure_psi`` is the sealed Segment-1 precharge used only by
    ``calibrated_three``.  The other modes have four fully commanded segments,
    so their sampled :class:`DomainParameters` report ``None`` for that field.
    """

    seed: int = 0
    payload_scale: Range = (0.90, 1.10)
    stiffness_scale: Range = (0.90, 1.10)
    pneumatic_response_scale: Range = (0.85, 1.15)
    sensor_noise_psi: Range = (0.001, 0.004)
    reservoir_pressure_psi: Range = (1.80, 2.20)

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed", int(self.seed))
        for name in (
            "payload_scale",
            "stiffness_scale",
            "pneumatic_response_scale",
            "reservoir_pressure_psi",
        ):
            object.__setattr__(
                self,
                name,
                _validate_range(
                    name,
                    getattr(self, name),
                    strictly_positive=True,
                ),
            )
        noise = _validate_range("sensor_noise_psi", self.sensor_noise_psi)
        if noise[0] < 0.0:
            raise ValueError("sensor_noise_psi cannot be negative")
        object.__setattr__(self, "sensor_noise_psi", noise)


@dataclass(frozen=True, slots=True)
class DomainParameters:
    """One fully resolved, reproducible randomized simulation domain."""

    action_mode: ActionMode
    simulator_seed: int
    payload_scale: float
    stiffness_scale: float
    pneumatic_response_scale: float
    sensor_noise_psi: float
    reservoir_pressure_psi: float | None

    def as_dict(self) -> dict[str, str | int | float | None]:
        """Return a JSON-friendly copy suitable for episode metadata."""

        return dict(asdict(self))


def sample_domain_parameters(
    config: DomainRandomizationConfig,
    action_mode: ActionMode,
    rng: np.random.Generator,
) -> DomainParameters:
    """Draw one domain from ``rng`` in a stable, documented order."""

    if action_mode not in _ACTION_MODES:
        choices = ", ".join(sorted(_ACTION_MODES))
        raise ValueError(
            f"unknown action mode {action_mode!r}; expected one of {choices}"
        )

    def uniform(bounds: Range) -> float:
        return float(rng.uniform(bounds[0], bounds[1]))

    # Always draw the common parameters in the same order.  This makes the
    # common mechanics identical across action-mode comparisons for a seed.
    payload_scale = uniform(config.payload_scale)
    stiffness_scale = uniform(config.stiffness_scale)
    pneumatic_scale = uniform(config.pneumatic_response_scale)
    sensor_noise = uniform(config.sensor_noise_psi)
    reservoir_pressure = (
        uniform(config.reservoir_pressure_psi)
        if action_mode == "calibrated_three"
        else None
    )
    simulator_seed = int(rng.integers(0, np.iinfo(np.int32).max))
    return DomainParameters(
        action_mode=action_mode,
        simulator_seed=simulator_seed,
        payload_scale=payload_scale,
        stiffness_scale=stiffness_scale,
        pneumatic_response_scale=pneumatic_scale,
        sensor_noise_psi=sensor_noise,
        reservoir_pressure_psi=reservoir_pressure,
    )


def _build_randomized_simulator(
    experiment: SimulationExperimentConfig,
    parameters: DomainParameters,
) -> Any:
    """Construct one randomized upstream simulator.

    The calibrated factory does not accept a replacement mechanical config,
    so the construction below mirrors its public implementation using the
    package's public ``RobotCalibration``, ``SoftArmSim``, and ``ArmConfig``
    APIs.  This lets mass and stiffness vary without mutating shared state.
    """

    from soft_robotic_arm import RobotCalibration, SoftArmSim

    calibration = RobotCalibration.load()
    arm = calibration.make_arm_config()
    arm.tip_mass *= parameters.payload_scale
    arm.base_stiffness *= parameters.stiffness_scale
    arm.axial_stiffness *= parameters.stiffness_scale
    arm.tau_pneumatic *= parameters.pneumatic_response_scale

    if parameters.action_mode == "calibrated_three":
        reservoir_pressure = parameters.reservoir_pressure_psi
        if reservoir_pressure is None:  # Defensive: sampled modes guarantee it.
            raise ValueError(
                "calibrated_three requires a sampled reservoir pressure"
            )
        kwargs = calibration.simulator_kwargs("parallel", reservoir_pressure)
        kwargs["sensor_noise_psi"] = parameters.sensor_noise_psi
        kwargs["actuator_delay_s"] = (
            float(kwargs["actuator_delay_s"])
            * parameters.pneumatic_response_scale
        )
        simulator = SoftArmSim(
            cfg=arm,
            control_hz=experiment.control_hz,
            seed=parameters.simulator_seed,
            topology="parallel",
            reservoir_column=0,
            reservoir_pressure_psi=reservoir_pressure,
            **kwargs,
        )
        simulator.uses_robot_calibration = True
        simulator.set_pre_inflation(reservoir_pressure)
        return simulator

    # Match ``soft_robotic_arm.make_sim`` for the fully actuated layouts while
    # replacing only the explicitly randomized properties.
    measured = calibration.simulator_kwargs("parallel", 0.0)
    return SoftArmSim(
        cfg=arm,
        control_hz=experiment.control_hz,
        seed=parameters.simulator_seed,
        reservoir_column=None,
        strict_segment_commands=True,
        sensor_noise_psi=parameters.sensor_noise_psi,
        curvature_coupling=measured["curvature_coupling"],
        extension_coupling=measured["extension_coupling"],
    )


class RandomizedTrackingEnvironment:
    """Gym-like episode wrapper for randomized recurrent-policy training.

    Calling ``reset(seed=x)`` restarts the domain-sampling stream, which makes
    that reset and every following unseeded reset reproducible.  ``reset``
    returns ``(observation, info)`` so it can be consumed directly by
    :func:`course_project.rl.train.train`.
    """

    def __init__(
        self,
        experiment: SimulationExperimentConfig | None = None,
        randomization: DomainRandomizationConfig | None = None,
        *,
        environment_builder: EnvironmentBuilder | None = None,
        simulator_builder: SimulatorBuilder | None = None,
    ) -> None:
        self.experiment = experiment or SimulationExperimentConfig()
        self.randomization = randomization or DomainRandomizationConfig(
            seed=self.experiment.seed
        )
        self._environment_builder = (
            build_tracking_environment
            if environment_builder is None
            else environment_builder
        )
        self._simulator_builder = (
            _build_randomized_simulator
            if simulator_builder is None
            else simulator_builder
        )
        self._rng = np.random.default_rng(self.randomization.seed)
        self._environment: Any | None = None
        self._last_parameters: DomainParameters | None = None

    @property
    def environment(self) -> Any:
        if self._environment is None:
            raise RuntimeError("call reset() before using the environment")
        return self._environment

    @property
    def last_parameters(self) -> DomainParameters | None:
        return self._last_parameters

    @property
    def action_size(self) -> int:
        return int(self.environment.action_size)

    @property
    def plant(self) -> Any:
        return self.environment.plant

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Close the prior episode, sample a domain, and build a fresh one."""

        if options:
            unknown = ", ".join(sorted(str(key) for key in options))
            raise ValueError(f"reset options are not supported: {unknown}")
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        self.close()
        parameters = sample_domain_parameters(
            self.randomization,
            self.experiment.action_mode,
            self._rng,
        )
        simulator = self._simulator_builder(self.experiment, parameters)
        episode_experiment = replace(
            self.experiment,
            seed=parameters.simulator_seed,
        )
        try:
            environment = self._environment_builder(
                episode_experiment,
                simulator=simulator,
            )
            observation = environment.reset()
        except BaseException:
            close = getattr(simulator, "close", None)
            if close is not None:
                close()
            raise

        self._environment = environment
        self._last_parameters = parameters
        return observation, {
            "domain_randomization": parameters.as_dict(),
        }

    def step(self, action: Any) -> Any:
        return self.environment.step(action)

    def render_frame(self, *args: Any, **kwargs: Any) -> Any:
        return self.environment.plant.render_frame(*args, **kwargs)

    def close(self) -> None:
        if self._environment is not None:
            self._environment.close()
            self._environment = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_randomized_tracking_environment(
    experiment: SimulationExperimentConfig | None = None,
    randomization: DomainRandomizationConfig | None = None,
) -> RandomizedTrackingEnvironment:
    """Build the opt-in training wrapper without touching nominal evaluation."""

    return RandomizedTrackingEnvironment(experiment, randomization)


__all__ = [
    "DomainParameters",
    "DomainRandomizationConfig",
    "RandomizedTrackingEnvironment",
    "build_randomized_tracking_environment",
    "sample_domain_parameters",
]
'''

# ----- Original embedded file: course-project/src/course_project/references.py -----
_EMBEDDED_FILES['course-project/src/course_project/references.py'] = r'''"""Deterministic scalar reference signals for bend-angle tracking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import index
from typing import Protocol

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class ReferenceSample:
    """Reference position and its first two time derivatives."""

    position: float
    velocity: float
    acceleration: float


@dataclass(frozen=True, slots=True)
class ReferencePreview:
    """Samples at absolute ``times`` generated from requested look-ahead offsets."""

    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray

    @property
    def values(self) -> np.ndarray:
        """Alias for ``positions`` useful in policy observations."""

        return self.positions


class Reference(Protocol):
    """Structural type implemented by all reference signals in this module."""

    def sample(self, time: float) -> ReferenceSample: ...

    def preview(self, time: float, offsets: npt.ArrayLike) -> ReferencePreview: ...


class _ReferenceBase:
    def preview(self, time: float, offsets: npt.ArrayLike) -> ReferencePreview:
        time = _finite_scalar(time, "time")
        look_ahead = np.asarray(offsets, dtype=float)
        if look_ahead.ndim != 1:
            raise ValueError("preview offsets must be a one-dimensional array")
        if not np.all(np.isfinite(look_ahead)):
            raise ValueError("preview offsets must contain only finite values")
        if np.any(look_ahead < 0.0):
            raise ValueError("preview offsets must be nonnegative")

        times = time + look_ahead
        samples = [self.sample(float(sample_time)) for sample_time in times]
        return ReferencePreview(
            times=times.copy(),
            positions=np.asarray([sample.position for sample in samples]),
            velocities=np.asarray([sample.velocity for sample in samples]),
            accelerations=np.asarray([sample.acceleration for sample in samples]),
        )


def _finite_scalar(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class ConstantReference(_ReferenceBase):
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite_scalar(self.value, "value"))

    def sample(self, time: float) -> ReferenceSample:
        _finite_scalar(time, "time")
        return ReferenceSample(self.value, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class SineReference(_ReferenceBase):
    amplitude: float
    frequency_hz: float
    offset: float = 0.0
    phase_rad: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        for name in ("amplitude", "offset", "phase_rad", "start_time"):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        frequency = _finite_scalar(self.frequency_hz, "frequency_hz")
        if frequency < 0.0:
            raise ValueError("frequency_hz must be nonnegative")
        object.__setattr__(self, "frequency_hz", frequency)

    def sample(self, time: float) -> ReferenceSample:
        time = _finite_scalar(time, "time")
        omega = 2.0 * np.pi * self.frequency_hz
        phase = omega * (time - self.start_time) + self.phase_rad
        return ReferenceSample(
            position=float(self.offset + self.amplitude * np.sin(phase)),
            velocity=float(self.amplitude * omega * np.cos(phase)),
            acceleration=float(-self.amplitude * omega * omega * np.sin(phase)),
        )


@dataclass(frozen=True, slots=True)
class SmoothMultiSineReference(_ReferenceBase):
    """A continuously differentiable sum of fixed sinusoidal components."""

    amplitudes: Sequence[float]
    frequencies_hz: Sequence[float]
    phases_rad: Sequence[float] = ()
    offset: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        amplitudes = tuple(float(value) for value in self.amplitudes)
        frequencies = tuple(float(value) for value in self.frequencies_hz)
        phases = tuple(float(value) for value in self.phases_rad)
        if not amplitudes:
            raise ValueError("at least one sinusoidal component is required")
        if len(amplitudes) != len(frequencies):
            raise ValueError("amplitudes and frequencies_hz must have equal length")
        if not phases:
            phases = (0.0,) * len(amplitudes)
        if len(phases) != len(amplitudes):
            raise ValueError("phases_rad must be empty or match amplitudes")

        components = np.asarray((amplitudes, frequencies, phases), dtype=float)
        if not np.all(np.isfinite(components)):
            raise ValueError("multi-sine parameters must contain only finite values")
        if np.any(components[1] < 0.0):
            raise ValueError("frequencies_hz must be nonnegative")

        object.__setattr__(self, "amplitudes", amplitudes)
        object.__setattr__(self, "frequencies_hz", frequencies)
        object.__setattr__(self, "phases_rad", phases)
        object.__setattr__(self, "offset", _finite_scalar(self.offset, "offset"))
        object.__setattr__(self, "start_time", _finite_scalar(self.start_time, "start_time"))

    @classmethod
    def from_seed(
        cls,
        amplitudes: Sequence[float],
        frequencies_hz: Sequence[float],
        *,
        seed: int,
        offset: float = 0.0,
        start_time: float = 0.0,
    ) -> SmoothMultiSineReference:
        """Build a reproducible multi-sine with seeded component phases."""

        generator = np.random.default_rng(seed)
        phases = generator.uniform(-np.pi, np.pi, len(tuple(amplitudes)))
        return cls(
            amplitudes=amplitudes,
            frequencies_hz=frequencies_hz,
            phases_rad=phases,
            offset=offset,
            start_time=start_time,
        )

    def sample(self, time: float) -> ReferenceSample:
        time = _finite_scalar(time, "time")
        amplitudes = np.asarray(self.amplitudes)
        omega = 2.0 * np.pi * np.asarray(self.frequencies_hz)
        phase = omega * (time - self.start_time) + np.asarray(self.phases_rad)
        return ReferenceSample(
            position=float(self.offset + np.sum(amplitudes * np.sin(phase))),
            velocity=float(np.sum(amplitudes * omega * np.cos(phase))),
            acceleration=float(np.sum(-amplitudes * omega**2 * np.sin(phase))),
        )


@dataclass(frozen=True, slots=True)
class ComplexWaveformReference(_ReferenceBase):
    """A bounded, seeded mixture with changing amplitude and frequency.

    The position is ``amplitude * envelope * mixture``. The envelope is
    ``0.8 + 0.2 sin(2 pi * 0.15 * frequency_hz * elapsed + phase)``. The
    mixture combines sine components at 0.5 and 1.5 times ``frequency_hz``
    with weights 0.45 and 0.25, and a chirp with weight 0.30. The chirp
    frequency sweeps from 0.75 to 2 times ``frequency_hz`` over ``duration``
    using a quintic smoothstep; it holds those endpoint frequencies before
    and after the sweep. All four phases are reproducible from ``seed``.

    Since the weights sum to one and the envelope stays in [0.6, 1], the
    position never exceeds ``abs(amplitude)``. Position and both derivatives
    remain continuous at the sweep boundaries, including future previews
    beyond the episode duration. A zero frequency produces a constant
    seeded position. Sampling is stateless and accepts arbitrary times.
    """

    amplitude: float
    frequency_hz: float = 0.08
    duration: float = 40.0
    seed: int = 0
    start_time: float = 0.0
    _phases_rad: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("amplitude", "frequency_hz", "duration", "start_time"):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        if self.frequency_hz < 0.0:
            raise ValueError("frequency_hz must be nonnegative")
        if self.duration <= 0.0:
            raise ValueError("duration must be positive")
        try:
            seed = index(self.seed)
        except TypeError as error:
            raise ValueError("seed must be a nonnegative integer") from error
        if seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        object.__setattr__(self, "seed", seed)
        phases = np.random.default_rng(seed).uniform(-np.pi, np.pi, 4)
        object.__setattr__(self, "_phases_rad", tuple(float(value) for value in phases))

    def sample(self, time: float) -> ReferenceSample:
        time = _finite_scalar(time, "time")
        elapsed = time - self.start_time
        omega = 2.0 * np.pi * self.frequency_hz
        normalized_time = elapsed / self.duration

        # The integral is taken from the start of the sweep. Continuing it
        # linearly after the sweep preserves phase and endpoint frequency.
        if normalized_time <= 0.0:
            blend, blend_rate, integral = 0.0, 0.0, 0.0
        elif normalized_time >= 1.0:
            blend, blend_rate, integral = 1.0, 0.0, normalized_time - 0.5
        else:
            s = normalized_time
            blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            blend_rate = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / self.duration
            integral = 2.5 * s**4 - 3.0 * s**5 + s**6

        chirp_phase = (
            omega * (0.75 * elapsed + 1.25 * self.duration * integral) + self._phases_rad[2]
        )
        chirp_rate = omega * (0.75 + 1.25 * blend)
        chirp_acceleration = omega * 1.25 * blend_rate
        phase = np.asarray(
            (
                0.5 * omega * elapsed + self._phases_rad[0],
                1.5 * omega * elapsed + self._phases_rad[1],
                chirp_phase,
            )
        )
        weights = np.asarray((0.45, 0.25, 0.30))
        phase_rates = np.asarray((0.5 * omega, 1.5 * omega, chirp_rate))
        mixture = float(np.sum(weights * np.sin(phase)))
        mixture_rate = float(np.sum(weights * phase_rates * np.cos(phase)))
        mixture_acceleration = float(
            np.sum(-weights * phase_rates**2 * np.sin(phase))
            + weights[2] * chirp_acceleration * np.cos(chirp_phase)
        )

        envelope_omega = 0.15 * omega
        envelope_phase = envelope_omega * elapsed + self._phases_rad[3]
        envelope = 0.8 + 0.2 * np.sin(envelope_phase)
        envelope_rate = 0.2 * envelope_omega * np.cos(envelope_phase)
        envelope_acceleration = -0.2 * envelope_omega**2 * np.sin(envelope_phase)
        return ReferenceSample(
            position=float(self.amplitude * envelope * mixture),
            velocity=float(self.amplitude * (envelope_rate * mixture + envelope * mixture_rate)),
            acceleration=float(
                self.amplitude
                * (
                    envelope_acceleration * mixture
                    + 2.0 * envelope_rate * mixture_rate
                    + envelope * mixture_acceleration
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class QuinticReference(_ReferenceBase):
    """Minimum-jerk point-to-point reference, held constant outside its move."""

    start: float
    end: float
    duration: float
    start_time: float = 0.0

    def __post_init__(self) -> None:
        for name in ("start", "end", "duration", "start_time"):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        if self.duration <= 0.0:
            raise ValueError("duration must be positive")

    def sample(self, time: float) -> ReferenceSample:
        time = _finite_scalar(time, "time")
        normalized_time = (time - self.start_time) / self.duration
        if normalized_time <= 0.0:
            return ReferenceSample(self.start, 0.0, 0.0)
        if normalized_time >= 1.0:
            return ReferenceSample(self.end, 0.0, 0.0)

        s = normalized_time
        blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        blend_rate = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / self.duration
        blend_acceleration = (60.0 * s - 180.0 * s**2 + 120.0 * s**3) / self.duration**2
        displacement = self.end - self.start
        return ReferenceSample(
            position=float(self.start + displacement * blend),
            velocity=float(displacement * blend_rate),
            acceleration=float(displacement * blend_acceleration),
        )


MultiSineReference = SmoothMultiSineReference


__all__ = [
    "ComplexWaveformReference",
    "ConstantReference",
    "MultiSineReference",
    "QuinticReference",
    "Reference",
    "ReferencePreview",
    "ReferenceSample",
    "SineReference",
    "SmoothMultiSineReference",
]
'''

# ----- Original embedded file: course-project/src/course_project/safety.py -----
_EMBEDDED_FILES['course-project/src/course_project/safety.py'] = r'''"""Independent, latched safety checks for simulation controllers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass(slots=True)
class SafetyConfig:
    """Limits used by :class:`SafetySupervisor`.

    Angle limits are absolute values in radians. Pressure arrays are broadcast
    to ``fallback_command`` so a scalar limit can cover all channels. The main
    pressure bounds describe measurements; optional command bounds describe
    regulator setpoints with calibrated gain/bias. ``pressure_tolerance``
    allows sensor noise without relaxing the command bounds.
    """

    max_abs_bend: float
    max_abs_out_of_plane: float
    pressure_lower_bounds: npt.ArrayLike
    pressure_upper_bounds: npt.ArrayLike
    fallback_command: npt.ArrayLike
    max_timestamp_gap: float | None = None
    pressure_tolerance: float = 1e-9
    command_pressure_lower_bounds: npt.ArrayLike | None = None
    command_pressure_upper_bounds: npt.ArrayLike | None = None

    def __post_init__(self) -> None:
        self.max_abs_bend = _finite_nonnegative(
            self.max_abs_bend, "max_abs_bend"
        )
        self.max_abs_out_of_plane = _finite_nonnegative(
            self.max_abs_out_of_plane, "max_abs_out_of_plane"
        )
        self.pressure_tolerance = _finite_nonnegative(
            self.pressure_tolerance, "pressure_tolerance"
        )
        if self.max_timestamp_gap is not None:
            self.max_timestamp_gap = float(self.max_timestamp_gap)
            if not np.isfinite(self.max_timestamp_gap) or self.max_timestamp_gap <= 0.0:
                raise ValueError("max_timestamp_gap must be finite and positive")

        fallback = np.asarray(self.fallback_command, dtype=float)
        if fallback.size == 0:
            raise ValueError("fallback_command must contain at least one channel")
        if not np.all(np.isfinite(fallback)):
            raise ValueError("fallback_command must contain only finite values")
        try:
            lower = np.broadcast_to(
                np.asarray(self.pressure_lower_bounds, dtype=float), fallback.shape
            )
            upper = np.broadcast_to(
                np.asarray(self.pressure_upper_bounds, dtype=float), fallback.shape
            )
        except ValueError as error:
            raise ValueError(
                "pressure bounds must be broadcastable to fallback_command"
            ) from error
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("pressure bounds must contain only finite values")
        if np.any(lower > upper):
            raise ValueError("every lower pressure bound must be at most its upper bound")
        if np.any(fallback < lower) or np.any(fallback > upper):
            raise ValueError("fallback_command must satisfy the pressure bounds")

        self.fallback_command = np.array(fallback, copy=True)
        self.pressure_lower_bounds = np.array(lower, copy=True)
        self.pressure_upper_bounds = np.array(upper, copy=True)
        try:
            command_lower = np.broadcast_to(
                lower if self.command_pressure_lower_bounds is None
                else np.asarray(self.command_pressure_lower_bounds, dtype=float),
                fallback.shape,
            )
            command_upper = np.broadcast_to(
                upper if self.command_pressure_upper_bounds is None
                else np.asarray(self.command_pressure_upper_bounds, dtype=float),
                fallback.shape,
            )
        except ValueError as error:
            raise ValueError("command pressure bounds must match fallback_command") from error
        if (
            not np.all(np.isfinite(command_lower))
            or not np.all(np.isfinite(command_upper))
            or np.any(command_lower > command_upper)
        ):
            raise ValueError("invalid command pressure bounds")
        if np.any(fallback < command_lower) or np.any(fallback > command_upper):
            raise ValueError("fallback_command must satisfy the command pressure bounds")
        self.command_pressure_lower_bounds = np.array(command_lower, copy=True)
        self.command_pressure_upper_bounds = np.array(command_upper, copy=True)


@dataclass(frozen=True, slots=True)
class SafetyStatus:
    safe: bool
    latched: bool
    reasons: tuple[str, ...]
    timestamp: float


@dataclass(frozen=True, slots=True)
class SafetyResult:
    requested_command: np.ndarray
    applied_command: np.ndarray
    status: SafetyStatus

    @property
    def used_fallback(self) -> bool:
        return self.status.latched


@dataclass(slots=True)
class SafetySupervisor:
    """Validate simulated state/commands and latch a known fallback on fault."""

    config: SafetyConfig
    _latched: bool = field(default=False, init=False, repr=False)
    _reasons: tuple[str, ...] = field(default=(), init=False, repr=False)
    _last_timestamp: float | None = field(default=None, init=False, repr=False)

    @property
    def latched(self) -> bool:
        return self._latched

    @property
    def fault_reasons(self) -> tuple[str, ...]:
        return self._reasons

    @property
    def fallback_command(self) -> np.ndarray:
        return np.array(self.config.fallback_command, copy=True)

    def reset(self) -> None:
        """Clear a latched fault and timestamp history for a fresh episode."""

        self._latched = False
        self._reasons = ()
        self._last_timestamp = None

    def check(
        self,
        *,
        timestamp: float,
        bend: float,
        out_of_plane: float,
        pressures: npt.ArrayLike,
        command: npt.ArrayLike | None = None,
        allow_same_timestamp: bool = False,
    ) -> SafetyStatus:
        """Check state/command, optionally rechecking an already sampled state.

        ``allow_same_timestamp`` permits the pre-action check to inspect the
        same sample already checked after the previous action. It never permits
        a backwards timestamp or disables gap detection for a new sample.
        """

        timestamp_value = float(timestamp)
        if self._latched:
            return SafetyStatus(False, True, self._reasons, timestamp_value)

        reasons: list[str] = []
        if not np.isfinite(timestamp_value):
            reasons.append("timestamp_nonfinite")
        elif timestamp_value < 0.0:
            reasons.append("timestamp_negative")
        elif self._last_timestamp is not None:
            elapsed = timestamp_value - self._last_timestamp
            if elapsed < 0.0 or (elapsed == 0.0 and not allow_same_timestamp):
                reasons.append("timestamp_not_increasing")
            elif (
                self.config.max_timestamp_gap is not None
                and elapsed > self.config.max_timestamp_gap
            ):
                reasons.append("timestamp_gap")

        bend_value = float(bend)
        if not np.isfinite(bend_value):
            reasons.append("bend_nonfinite")
        elif abs(bend_value) > self.config.max_abs_bend:
            reasons.append("bend_limit")

        out_of_plane_value = float(out_of_plane)
        if not np.isfinite(out_of_plane_value):
            reasons.append("out_of_plane_nonfinite")
        elif abs(out_of_plane_value) > self.config.max_abs_out_of_plane:
            reasons.append("out_of_plane_limit")

        reasons.extend(self._pressure_reasons(pressures, "measured"))
        if command is not None:
            reasons.extend(self._pressure_reasons(command, "command"))

        if reasons:
            self._latched = True
            self._reasons = tuple(dict.fromkeys(reasons))
        else:
            self._last_timestamp = timestamp_value

        return SafetyStatus(
            safe=not self._latched,
            latched=self._latched,
            reasons=self._reasons,
            timestamp=timestamp_value,
        )

    def apply(
        self,
        command: npt.ArrayLike,
        *,
        timestamp: float,
        bend: float,
        out_of_plane: float,
        pressures: npt.ArrayLike,
        allow_same_timestamp: bool = False,
    ) -> SafetyResult:
        """Return ``command`` while safe, otherwise the latched fallback."""

        requested = np.asarray(command, dtype=float)
        status = self.check(
            timestamp=timestamp,
            bend=bend,
            out_of_plane=out_of_plane,
            pressures=pressures,
            command=requested,
            allow_same_timestamp=allow_same_timestamp,
        )
        if status.safe:
            applied = np.array(requested, copy=True)
        else:
            applied = self.fallback_command
        return SafetyResult(
            requested_command=np.array(requested, copy=True),
            applied_command=applied,
            status=status,
        )

    def _pressure_reasons(
        self, pressure_value: npt.ArrayLike, prefix: str
    ) -> list[str]:
        pressures = np.asarray(pressure_value, dtype=float)
        expected_shape = self.config.fallback_command.shape
        if pressures.shape != expected_shape:
            return [f"{prefix}_pressure_shape"]
        if not np.all(np.isfinite(pressures)):
            return [f"{prefix}_pressure_nonfinite"]
        if prefix == "command":
            lower = self.config.command_pressure_lower_bounds
            upper = self.config.command_pressure_upper_bounds
            # Measurement noise tolerance must not enlarge the command envelope.
            tolerance = 1e-9
        else:
            lower = self.config.pressure_lower_bounds
            upper = self.config.pressure_upper_bounds
            tolerance = self.config.pressure_tolerance
        if np.any(pressures < lower - tolerance) or np.any(
            pressures > upper + tolerance
        ):
            return [f"{prefix}_pressure_limit"]
        return []


def _finite_nonnegative(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


__all__ = ["SafetyConfig", "SafetyResult", "SafetyStatus", "SafetySupervisor"]
'''

# ----- Original embedded file: course-project/src/course_project/visualization.py -----
_EMBEDDED_FILES['course-project/src/course_project/visualization.py'] = r'''"""Plots and streamed videos of real controller rollouts.

Angles are displayed in degrees and pressure commands in psi.  Video frames
come directly from the simulated plant; the target is a scalar telemetry
label, not a second arm or a fabricated target pose.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    from course_project.env import AngleTrackingEnv
    from course_project.evaluation import RolloutResult, RolloutSample


def _rollout_arrays(result: RolloutResult) -> dict[str, np.ndarray]:
    if not result.samples:
        raise ValueError("a rollout must contain at least one sample")
    arrays = {
        "time": np.asarray([sample.time for sample in result.samples]),
        "reference": np.rad2deg([sample.reference_angle for sample in result.samples]),
        "bend": np.rad2deg([sample.bend_angle for sample in result.samples]),
        "error": np.rad2deg([sample.error for sample in result.samples]),
        "oop": np.rad2deg([sample.out_of_plane_angle for sample in result.samples]),
        "pressure": np.stack([sample.applied_action for sample in result.samples]),
    }
    if not all(np.all(np.isfinite(values)) for values in arrays.values()):
        raise ValueError("rollout plot data must be finite")
    if np.any(np.diff(arrays["time"]) <= 0.0):
        raise ValueError("rollout sample times must be strictly increasing")
    if arrays["pressure"].ndim != 2 or arrays["pressure"].shape[1] not in (3, 4, 20):
        raise ValueError("pressure commands must have 3, 4, or 20 channels")
    return arrays


def save_rollout_plot(
    result: RolloutResult,
    output_path: str | Path,
    *,
    title: str = "Controller evaluation",
    comparison: RolloutResult | None = None,
) -> Path:
    """Save aligned tracking, error, pressure and out-of-plane plots.

    ``comparison`` is a matched PID rollout on the same timestamps and scalar
    reference.  Twenty-pouch plots retain every channel, grouped by segment
    rather than averaging away differences between independently commanded
    pouches.  Pressure traces are applied commands, not measured pressures.
    """

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    data = _rollout_arrays(result)
    baseline = _rollout_arrays(comparison) if comparison is not None else None
    if baseline is not None:
        for key in ("time", "reference"):
            if data[key].shape != baseline[key].shape or not np.allclose(
                data[key], baseline[key], rtol=0.0, atol=1e-9
            ):
                raise ValueError("PID comparison must use matching times and references")
        if baseline["pressure"].shape != data["pressure"].shape:
            raise ValueError("PID comparison must use the same pressure channel layout")

    channel_count = data["pressure"].shape[1]
    pressure_rows = 4 if channel_count == 20 else 1
    figure = Figure(figsize=(12, 6 + 2 * pressure_rows), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3 + pressure_rows, 1, sharex=True, squeeze=False)[:, 0]
    figure.suptitle(title)
    axes[0].plot(data["time"], data["reference"], color="black", linestyle="--", label="Target")
    axes[0].plot(
        data["time"],
        data["bend"],
        label=f"Controller (RMSE {result.metrics.angle_rmse_deg:.3f}°)",
    )
    axes[1].plot(data["time"], data["error"], label="Controller")
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[-1].plot(data["time"], data["oop"], label="Controller")
    if baseline is not None:
        axes[0].plot(
            baseline["time"],
            baseline["bend"],
            label=f"PID (RMSE {comparison.metrics.angle_rmse_deg:.3f}°)",
            linestyle=":",
        )
        axes[1].plot(baseline["time"], baseline["error"], label="PID", linestyle=":")
        axes[-1].plot(baseline["time"], baseline["oop"], label="PID", linestyle=":")
    axes[0].set_ylabel("Bend (°)")
    axes[1].set_ylabel("Target − actual (°)")
    axes[-1].set_ylabel("Out of plane (°)")
    axes[-1].set_xlabel("Simulation time (s)")

    for row in range(pressure_rows):
        axis = axes[2 + row]
        indices = range(row * 5, row * 5 + 5) if channel_count == 20 else range(channel_count)
        for index in indices:
            if channel_count == 20:
                label = f"S{index // 5 + 1} P{index % 5 + 1}"
            else:
                label = f"S{index + (2 if channel_count == 3 else 1)}"
            line = axis.plot(data["time"], data["pressure"][:, index], label=label)[0]
            if baseline is not None:
                axis.plot(
                    baseline["time"],
                    baseline["pressure"][:, index],
                    color=line.get_color(),
                    alpha=0.6,
                    linestyle=":",
                    label=f"PID {label}",
                )
        axis.set_ylabel("Applied command (psi)")
        if channel_count == 20:
            axis.set_title(f"Segment {row + 1}: five independently commanded pouches", fontsize=10)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right", ncols=2 if baseline is not None else 1, fontsize=8)

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output, dpi=150)
    finally:
        figure.clear()
    return output


class RolloutVideoRecorder:
    """Stream annotated MuJoCo frames into an MP4 during a rollout.

    Use as a context manager and pass ``recorder.on_sample`` to ``rollout``.
    The first control observation starts the video clock.  Later frames use
    absolute deadlines separated by ``1 / fps`` seconds, rounded *up* to the
    next observed simulation tick.  This supports non-divisor frame rates
    without early sampling or accumulating timing drift.  At most one real
    frame is written per observation; missed deadlines are skipped, never
    padded with repeated frames.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        control_hz: float,
        fps: float = 10,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.path = Path(path)
        self.control_hz = float(control_hz)
        self.fps = float(fps)
        if not np.isfinite(self.control_hz) or self.control_hz <= 0.0:
            raise ValueError("control_hz must be positive and finite")
        if not np.isfinite(self.fps) or not 0.0 < self.fps <= self.control_hz:
            raise ValueError("fps must be positive, finite, and at most control_hz")
        for name, value in (("width", width), ("height", height)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value % 2:
                raise ValueError(f"{name} must be a positive even integer for H.264")
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("video output must have an .mp4 extension")
        self.width = width
        self.height = height
        self.frame_count = 0
        self._writer: Any = None
        self._origin: float | None = None
        self._next_deadline: float | None = None
        self._last_sample_time: float | None = None
        self._entered = False

    def __enter__(self) -> Self:
        import imageio.v2 as imageio

        if self._entered:
            raise RuntimeError("a video recorder cannot be entered more than once")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(
            str(self.path),
            format="FFMPEG",
            mode="I",
            fps=self.fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=None,
        )
        self._entered = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the encoder even after a rollout or rendering failure."""

        if self._writer is not None:
            writer, self._writer = self._writer, None
            writer.close()

    def on_sample(self, env: AngleTrackingEnv, sample: RolloutSample) -> None:
        if self._writer is None:
            raise RuntimeError("use the video recorder inside a with block")
        time = float(sample.time)
        if not np.isfinite(time):
            raise ValueError("video sample time must be finite")
        if self._last_sample_time is not None:
            if time < self._last_sample_time:
                raise ValueError("video sample times cannot decrease")
            if time == self._last_sample_time:
                return
        self._last_sample_time = time
        if self._origin is None:
            self._origin = time
            self._next_deadline = time
        tolerance = 1e-10 * max(1.0, abs(time))
        if time + tolerance < self._next_deadline:
            return
        try:
            frame = env.plant.render_frame(width=self.width, height=self.height)
            self._writer.append_data(self._annotate(frame, sample))
            self.frame_count += 1
            # Re-anchor to the original clock, not the latest rounded tick.
            next_index = int(np.floor((time - self._origin + tolerance) * self.fps)) + 1
            self._next_deadline = self._origin + next_index / self.fps
        except BaseException:
            self.close()
            raise

    def _annotate(self, frame: np.ndarray, sample: RolloutSample) -> np.ndarray:
        from matplotlib import get_data_path
        from PIL import Image, ImageDraw, ImageFont

        pixels = np.asarray(frame)
        if pixels.shape not in ((self.height, self.width, 3), (self.height, self.width, 4)):
            raise ValueError("rendered frame dimensions do not match the requested video size")
        if pixels.dtype != np.uint8:
            raise ValueError("rendered video frames must be uint8 RGB images")
        image = Image.fromarray(pixels[:, :, :3]).copy()
        draw = ImageDraw.Draw(image)
        font_size = max(10, min(18, self.width // 36))
        font = ImageFont.truetype(
            str(Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), font_size
        )
        line_height = font_size + 7
        draw.rectangle((0, 0, self.width, min(self.height, 3 * line_height + 9)), fill=(15, 23, 42))
        labels = (
            f"Actual simulated arm | time {sample.time:.2f} s",
            (
                f"Target bend {np.rad2deg(sample.reference_angle):+.2f}°   "
                f"Actual bend {np.rad2deg(sample.bend_angle):+.2f}°"
            ),
            (
                f"Error {np.rad2deg(sample.error):+.2f}°   "
                f"Out of plane {np.rad2deg(sample.out_of_plane_angle):+.2f}°"
            ),
        )
        for row, label in enumerate(labels):
            draw.text((8, 5 + row * line_height), label, font=font, fill="white")
        return np.asarray(image)


__all__ = ["RolloutVideoRecorder", "save_rollout_plot"]
'''

# ----- Original embedded file: course-project/src/course_project/dashboard.html -----
_EMBEDDED_FILES['course-project/src/course_project/dashboard.html'] = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Live controller training</title>
  <style>
    :root { color-scheme: light; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #18242f; background: #f5f7fa; }
    * { box-sizing: border-box; }
    body { margin: 0; }
    main { max-width: 1100px; margin: 0 auto; padding: 30px 24px 24px; }
    header { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
    h1 { font-size: 26px; font-weight: 650; margin: 0; letter-spacing: -.4px; }
    #status { font-size: 13px; padding: 7px 11px; border-radius: 20px; background: #e8edf3; color: #465365; }
    #status[data-status="training"] { background: #e0f0e9; color: #165b3a; }
    #status[data-status="finished"] { background: #e1edfb; color: #1d5394; }
    .context { font-size: 14px; color: #586878; margin: 10px 0 22px; line-height: 1.5; }
    .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }
    .metric, .chart { background: #fff; border: 1px solid #e0e6ed; border-radius: 12px; }
    .metric { padding: 14px 16px; min-width: 0; }
    .metric-label { display: block; color: #617181; font-size: 12px; margin-bottom: 6px; }
    .metric-value { font-size: 21px; font-weight: 620; overflow-wrap: anywhere; }
    #phase { font-size: 16px; }
    .charts { display: grid; grid-template-columns: 1fr; gap: 16px; }
    .chart { padding: 17px 18px 12px; min-width: 0; }
    .chart-heading { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
    h2 { font-size: 16px; font-weight: 620; margin: 0; }
    .legend { display: flex; gap: 15px; font-size: 12px; color: #5a6978; }
    .legend span { display: flex; align-items: center; gap: 6px; }
    .swatch { display: inline-block; width: 20px; height: 0; border-top: 2px solid #2666bd; }
    .swatch.target { border-top: 2px dashed #364152; }
    canvas { display: block; width: 100%; height: 255px; margin-top: 10px; }
    .axis-label { text-align: center; color: #617181; font-size: 12px; margin-top: -4px; }
    .note { color: #697887; font-size: 12px; line-height: 1.5; margin: 11px 0 0; }
    #message { font-size: 13px; line-height: 1.5; color: #5e6d7c; margin: 15px 2px 0; min-height: 20px; }
    @media (max-width: 600px) {
      main { padding: 21px 12px 18px; }
      h1 { font-size: 22px; }
      .metrics { grid-template-columns: repeat(2, 1fr); gap: 8px; }
      .metric { padding: 12px; }
      .metric-value { font-size: 19px; }
      #phase { font-size: 14px; }
      .chart { padding: 14px 10px 11px; }
      canvas { height: 225px; }
      .context { font-size: 13px; }
    }
  </style>
</head>
<body>
  <main>
    <header><h1>Controller training</h1><span id="status" data-status="waiting" role="status">Waiting for training</span></header>
    <p class="context">Training with exploration — not held-out evaluation. Refreshes every second.</p>
    <section class="metrics" aria-label="Training statistics">
      <div class="metric"><span class="metric-label">Training steps</span><span class="metric-value" id="steps">—</span></div>
      <div class="metric"><span class="metric-label">Episode</span><span class="metric-value" id="episode">—</span></div>
      <div class="metric"><span class="metric-label">Episode tracking RMSE</span><span class="metric-value" id="rmse">—</span></div>
      <div class="metric"><span class="metric-label">Action source</span><span class="metric-value" id="phase">—</span></div>
    </section>
    <section class="charts" aria-label="Live training charts">
      <article class="chart">
        <div class="chart-heading"><h2>Current episode · bend angle (°)</h2><div class="legend"><span><i class="swatch target"></i>Target</span><span><i class="swatch"></i>Actual</span></div></div>
        <canvas id="tracking" role="img" aria-label="Target and actual bend angle versus simulated time"></canvas>
        <div class="axis-label">Simulated time (seconds)</div>
        <p class="note">Shows up to the latest 30 simulated seconds. RMSE uses all samples in this episode, not just the visible trace.</p>
      </article>
      <article class="chart">
        <div class="chart-heading"><h2>Episode reward per control step</h2></div>
        <canvas id="rewards" role="img" aria-label="Episode reward per control step versus total training steps"></canvas>
        <div class="axis-label">Total training steps</div>
        <p class="note">Each point is one episode. Higher reward is better; it does not replace a held-out tracking test. A hollow point marks a shortened final episode.</p>
      </article>
    </section>
    <p id="message" role="status">Start training with the same progress folder. This page will update automatically.</p>
  </main>
  <script>
    "use strict";
    const $ = (id) => document.getElementById(id);
    const number = new Intl.NumberFormat(undefined, {maximumFractionDigits: 0});
    let state = null;
    let timer = null;
    let stopped = false;

    function tickLabel(value) {
      const magnitude = Math.abs(value);
      if (magnitude >= 1000000) return (value / 1000000).toFixed(1).replace(/\.0$/, "") + "m";
      if (magnitude >= 10000) return (value / 1000).toFixed(1).replace(/\.0$/, "") + "k";
      return value.toFixed(magnitude < 1 ? 3 : magnitude < 10 ? 1 : 0).replace(/\.?0+$/, (match) => match.startsWith(".") ? "" : match);
    }

    function drawChart(canvas, series, emptyLabel) {
      const rect = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.round(rect.width * ratio);
      canvas.height = Math.round(rect.height * ratio);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      const width = rect.width, height = rect.height;
      const pad = {left: 54, right: 15, top: 16, bottom: 35};
      const plotWidth = width - pad.left - pad.right;
      const plotHeight = height - pad.top - pad.bottom;
      ctx.clearRect(0, 0, width, height);
      ctx.font = "11px -apple-system, BlinkMacSystemFont, sans-serif";
      const points = series.flatMap((line) => line.points);
      if (!points.length) {
        ctx.fillStyle = "#738191";
        ctx.textAlign = "center";
        ctx.fillText(emptyLabel, width / 2, height / 2);
        return;
      }
      let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
      for (const point of points) {
        xmin = Math.min(xmin, point.x); xmax = Math.max(xmax, point.x);
        ymin = Math.min(ymin, point.y); ymax = Math.max(ymax, point.y);
      }
      if (xmin === xmax) { xmin = Math.max(0, xmin - 1); xmax += 1; }
      const ypad = Math.max((ymax - ymin) * .12, Math.abs(ymax) * .02, .001);
      ymin -= ypad; ymax += ypad;
      const x = (v) => pad.left + (v - xmin) / (xmax - xmin) * plotWidth;
      const y = (v) => pad.top + (ymax - v) / (ymax - ymin) * plotHeight;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= 4; i++) {
        const value = ymin + (ymax - ymin) * i / 4;
        const row = y(value);
        ctx.strokeStyle = "#e8edf2";
        ctx.beginPath(); ctx.moveTo(pad.left, row); ctx.lineTo(width - pad.right, row); ctx.stroke();
        ctx.fillStyle = "#697887";
        ctx.fillText(tickLabel(value), pad.left - 9, row);
      }
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (let i = 0; i <= 4; i++) {
        const value = xmin + (xmax - xmin) * i / 4;
        ctx.fillText(tickLabel(value), x(value), height - pad.bottom + 11);
      }
      ctx.save();
      ctx.beginPath(); ctx.rect(pad.left - 5, pad.top - 5, plotWidth + 10, plotHeight + 10); ctx.clip();
      for (const line of series) {
        ctx.strokeStyle = line.color;
        ctx.lineWidth = 2;
        ctx.setLineDash(line.dashed ? [6, 4] : []);
        ctx.beginPath();
        line.points.forEach((point, i) => i ? ctx.lineTo(x(point.x), y(point.y)) : ctx.moveTo(x(point.x), y(point.y)));
        ctx.stroke();
        ctx.setLineDash([]);
        if (line.markers || line.points.length === 1) {
          for (const point of line.points) {
            ctx.beginPath(); ctx.arc(x(point.x), y(point.y), 3.5, 0, Math.PI * 2);
            ctx.fillStyle = point.partial ? "#fff" : line.color;
            ctx.fill(); ctx.stroke();
          }
        }
      }
      ctx.restore();
    }

    function render() {
      const current = state || {status: "waiting", tracking: [], episodes: []};
      const status = ["waiting", "training", "finished"].includes(current.status) ? current.status : "waiting";
      $("status").dataset.status = status;
      $("status").textContent = {waiting: "Waiting for training", training: "Training", finished: "Training finished"}[status];
      $("steps").textContent = status === "waiting" ? "—" : number.format(current.step || 0) + (current.total_steps ? " / " + number.format(current.total_steps) : "");
      $("episode").textContent = current.episode > 0 ? number.format(current.episode) : "—";
      $("rmse").textContent = Number.isFinite(current.episode_rmse_deg) ? current.episode_rmse_deg.toFixed(2) + "°" : "—";
      const algorithm = current.algorithm === "ppo" ? "PPO" : "SAC";
      $("phase").textContent = status === "waiting" ? "—" : ({"random exploration": "Random actions", "policy exploration": algorithm + " + exploration"}[current.phase] || "Exploration");
      const tracking = (Array.isArray(current.tracking) ? current.tracking : []).filter((p) => p && Number.isFinite(p.time_s) && Number.isFinite(p.target_deg) && Number.isFinite(p.actual_deg));
      drawChart($("tracking"), [
        {color: "#364152", dashed: true, points: tracking.map((p) => ({x: p.time_s, y: p.target_deg}))},
        {color: "#2666bd", points: tracking.map((p) => ({x: p.time_s, y: p.actual_deg}))}
      ], "Waiting for angle samples…");
      const episodes = (Array.isArray(current.episodes) ? current.episodes : []).filter((p) => p && Number.isFinite(p.step) && Number.isFinite(p.return) && Number.isFinite(p.length) && p.length > 0);
      drawChart($("rewards"), [{color: "#278365", markers: true, points: episodes.map((p) => ({x: p.step, y: p.return / p.length, partial: p.partial === true}))}], "Waiting for a completed episode…");
      const age = Number.isFinite(current.updated_at) ? Math.max(0, Date.now() / 1000 - current.updated_at) : 0;
      $("message").textContent = current.error || (status === "finished" ? "Training finished. The final training trace remains visible here." : status === "waiting" ? "Start training with the same progress folder. This page will update automatically." : age > 15 ? "No recent update — last snapshot " + Math.floor(age) + " seconds ago. Training may be busy or stopped." : "Watching the current training episode. Lower tracking RMSE is better.");
    }

    async function refresh() {
      try {
        const response = await fetch("/api/state", {cache: "no-store"});
        if (!response.ok) throw new Error("Viewer unavailable");
        const next = await response.json();
        if (!next || next.schema_version !== 1) throw new Error("Unsupported progress data");
        state = next;
        render();
      } catch (_) {
        $("status").textContent = "Reconnecting…";
        $("status").dataset.status = "waiting";
        $("message").textContent = "Viewer connection lost. Keep the dashboard command running; this page will reconnect automatically.";
      } finally {
        if (!stopped) timer = setTimeout(refresh, 1000);
      }
    }
    window.addEventListener("resize", render);
    window.addEventListener("beforeunload", () => { stopped = true; clearTimeout(timer); });
    render();
    refresh();
  </script>
</body>
</html>
'''


# %% SECTION 6 — Cartesian CEM controllers and supplied trained policies
# ----- Original embedded file: course-project/rl_tracking/__init__.py -----
_EMBEDDED_FILES['course-project/rl_tracking/__init__.py'] = r'''"""Cartesian tip-position training, control, and evaluation."""
'''

# ----- Original embedded file: course-project/rl_tracking/follow_path.py -----
_EMBEDDED_FILES['course-project/rl_tracking/follow_path.py'] = r'''"""Follow a user-supplied Cartesian CSV path in the calibrated simulation.

The CSV header is ``time_s,x_mm,y_mm,z_mm``. Positions are offsets from the
measured tip position after neutral settling, not absolute world coordinates.
Times must start at zero and increase strictly. Knot velocities and
accelerations are estimated with NumPy gradients; a quintic Hermite polynomial
joins each pair of knots with continuous position, velocity, and acceleration.
Both endpoint derivatives are zero and the endpoint positions are held outside
the supplied time interval. The interpolated path can overshoot its knots.

Example (using the project's existing Python environment)::

    python -m rl_tracking.follow_path \
      --policy rl_tracking/policies/tip-cem-seed7.json \
      --reference rl_tracking/examples/ellipse.csv \
      --output runs/cartesian-ellipse

The controller receives only measured tip state and the five reference preview
samples in its saved contract. The same calibrated pressure, slew, and safety
checks used for training apply. A custom path is a simulation experiment; this
interface does not guarantee tracking of paths outside the tested workspace or
bandwidth. Results include full-horizon 3D errors, constraint checks, and CSV
traces. ``examples/ellipse.csv`` is an API example, not held-out test evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .tip_experiment import AXIS_LIMITS_M, TipCase, make_environment
from .tip_policy import PREVIEW_OFFSETS, TipPolicy


class CartesianCSVReference:
    """C2 quintic interpolation of Cartesian offsets, expressed internally in m."""

    def __init__(self, times_s, positions_m):
        self.times = np.asarray(times_s, dtype=float).copy()
        self.positions = np.asarray(positions_m, dtype=float).copy()
        if self.times.ndim != 1 or self.times.size < 2:
            raise ValueError("the reference needs at least two time samples")
        if self.positions.shape != (self.times.size, 3):
            raise ValueError("each time sample requires x_mm, y_mm, and z_mm")
        if not np.all(np.isfinite(self.times)) or not np.all(
            np.isfinite(self.positions)
        ):
            raise ValueError("reference times and positions must all be finite")
        if self.times[0] != 0.0:
            raise ValueError("reference time_s must start at zero")
        spacing = np.diff(self.times)
        if np.any(spacing <= 0.0):
            raise ValueError("reference time_s must increase strictly")
        with np.errstate(over="ignore", under="ignore"):
            squared_spacing = spacing**2
        if np.any(squared_spacing == 0.0) or not np.all(np.isfinite(squared_spacing)):
            raise ValueError("reference time spacing is outside the numerical range")

        edge_order = 2 if self.times.size >= 3 else 1
        self.velocities = np.gradient(
            self.positions, self.times, axis=0, edge_order=edge_order
        )
        self.accelerations = np.gradient(
            self.velocities, self.times, axis=0, edge_order=edge_order
        )
        self.velocities[[0, -1]] = 0.0
        self.accelerations[[0, -1]] = 0.0
        h = np.diff(self.times)[:, None]
        c0 = self.positions[:-1]
        c1 = h * self.velocities[:-1]
        c2 = 0.5 * h**2 * self.accelerations[:-1]
        displacement = self.positions[1:] - c0 - c1 - c2
        velocity = h * self.velocities[1:] - c1 - 2.0 * c2
        acceleration = h**2 * self.accelerations[1:] - 2.0 * c2
        self.coefficients = np.stack(
            [
                c0,
                c1,
                c2,
                10.0 * displacement - 4.0 * velocity + 0.5 * acceleration,
                -15.0 * displacement + 7.0 * velocity - acceleration,
                6.0 * displacement - 3.0 * velocity + 0.5 * acceleration,
            ],
            axis=1,
        )
        if not all(
            np.all(np.isfinite(value))
            for value in (self.velocities, self.accelerations, self.coefficients)
        ):
            raise ValueError("reference time spacing creates non-finite derivatives")

    @property
    def duration_s(self):
        return float(self.times[-1])

    @classmethod
    def from_csv(cls, path):
        required = ("time_s", "x_mm", "y_mm", "z_mm")
        rows = []
        with Path(path).open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or any(
                k not in reader.fieldnames for k in required
            ):
                raise ValueError("CSV requires the header time_s,x_mm,y_mm,z_mm")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError("CSV column names must be unique")
            for line, row in enumerate(reader, start=2):
                try:
                    rows.append([float(row[k]) for k in required])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"invalid reference value on CSV line {line}"
                    ) from error
        if len(rows) < 2:
            raise ValueError("CSV requires at least two data rows")
        values = np.asarray(rows, dtype=float)
        return cls(values[:, 0], values[:, 1:4] / 1000.0)

    def sample(self, time_s):
        """Return position, velocity, and acceleration as three metre vectors."""
        t = float(time_s)
        if not np.isfinite(t):
            raise ValueError("reference sample time must be finite")
        if t <= self.times[0]:
            return self.positions[0].copy(), np.zeros(3), np.zeros(3)
        if t >= self.times[-1]:
            return self.positions[-1].copy(), np.zeros(3), np.zeros(3)
        segment = int(np.searchsorted(self.times, t, side="right") - 1)
        h = self.times[segment + 1] - self.times[segment]
        z = (t - self.times[segment]) / h
        c = self.coefficients[segment]
        position = c[0] + z * (c[1] + z * (c[2] + z * (c[3] + z * (c[4] + z * c[5]))))
        velocity = (
            c[1]
            + z * (2.0 * c[2] + z * (3.0 * c[3] + z * (4.0 * c[4] + z * 5.0 * c[5])))
        ) / h
        acceleration = (
            2.0 * c[2] + z * (6.0 * c[3] + z * (12.0 * c[4] + z * 20.0 * c[5]))
        ) / h**2
        return position, velocity, acceleration

    def preview(self, time_s):
        """Expose the five position/derivative samples required by TipPolicy."""
        samples = [self.sample(float(time_s) + offset) for offset in PREVIEW_OFFSETS]
        return tuple(np.stack([sample[i] for sample in samples]) for i in range(3))


TRACE_COLUMNS = (
    "time_s",
    "ref_x_mm",
    "ref_y_mm",
    "ref_z_mm",
    "tip_x_mm",
    "tip_y_mm",
    "tip_z_mm",
    "error_norm_mm",
    "requested_s2_psi",
    "requested_s3_psi",
    "requested_s4_psi",
    "cmd_s2_psi",
    "cmd_s3_psi",
    "cmd_s4_psi",
    "measured_s2_psi",
    "measured_s3_psi",
    "measured_s4_psi",
    "bend_deg",
    "out_of_plane_deg",
    "faulted",
)


def follow_path(
    policy_path, reference_path, output_path, *, seed=123, steady_from_s=3.0
):
    """Evaluate a frozen policy on a CSV reference without learning or selection."""
    if not np.isfinite(steady_from_s) or steady_from_s < 0.0:
        raise ValueError("steady_from_s must be finite and nonnegative")
    policy_path, reference_path = Path(policy_path), Path(reference_path)
    policy_bytes = policy_path.read_bytes()
    reference_bytes = reference_path.read_bytes()
    policy = TipPolicy.load(policy_path)
    reference = CartesianCSVReference.from_csv(reference_path)
    output = Path(output_path)
    input_paths = {policy_path.resolve(), reference_path.resolve()}
    if output.resolve() in input_paths or any(
        (output / name).resolve() in input_paths
        for name in ("trace.csv", "results.json")
    ):
        raise ValueError("output must be a directory separate from the input files")
    output.mkdir(parents=True, exist_ok=True)
    case = TipCase(
        name="user-csv",
        family="constant",
        reference_seed=0,
        domain_seed=seed,
        duration_s=reference.duration_s,
    )
    env, domain = make_environment(case)
    rows = []
    bound_violations = slew_violations = projected_steps = 0
    fault_count = 0
    terminated = truncated = False
    try:
        if not np.allclose(
            policy.neutral_psi, env.plant.neutral_action, atol=1e-12, rtol=0.0
        ):
            raise ValueError("saved policy neutral pressures do not match this plant")
        obs = env.reset()
        home = obs.plant.tip_position.copy()
        policy.reset()
        count = max(1, int(np.ceil(reference.duration_s / env.dt - 1e-12)))
        lower, upper = env.plant.pressure_bounds
        fill_rates = np.asarray(env.projector.fill_rates)
        vent_rates = np.asarray(env.projector.vent_rates)
        for _ in range(count):
            now = reference.sample(obs.time)
            preview = reference.preview(obs.time)
            previous = obs.previous_action.copy()
            command = policy.compute(
                position_offset_m=obs.plant.tip_position - home,
                velocity_m_s=obs.plant.tip_velocity,
                reference_now_m=now[0],
                preview_positions_m=preview[0],
                preview_velocities_m_s=preview[1],
                preview_accelerations_m_s2=preview[2],
                previous_applied_psi=previous,
                dt=env.dt,
            )
            result = env.step(command)
            obs = result.observation
            target = reference.sample(obs.time)[0]
            actual = obs.plant.tip_position - home
            applied = np.asarray(result.info["applied_action"])
            delta = applied - previous
            bound_violations += int(
                np.any(applied < lower - 1e-8) or np.any(applied > upper + 1e-8)
            )
            slew_violations += int(
                np.any(delta > fill_rates * env.dt + 1e-8)
                or np.any(delta < -vent_rates * env.dt - 1e-8)
            )
            projected_steps += int(np.any(np.abs(command - applied) > 1e-8))
            measured = env._measured_action_pressures(obs.plant)
            rows.append(
                [
                    obs.time,
                    *(target * 1000.0),
                    *(actual * 1000.0),
                    np.linalg.norm(target - actual) * 1000.0,
                    *command,
                    *applied,
                    *measured,
                    np.rad2deg(obs.bend_angle),
                    np.rad2deg(obs.out_of_plane_angle),
                    float(result.info["faulted"]),
                ]
            )
            fault_count = int(result.info["fault_count"])
            terminated, truncated = result.terminated, result.truncated
            if terminated or truncated:
                break
    finally:
        env.close()

    trace = np.asarray(rows, dtype=float)
    error = trace[:, 1:4] - trace[:, 4:7]
    squared = np.sum(error**2, axis=1)
    steady = trace[:, 0] >= steady_from_s
    # Report the actually interpolated path, not only its knots. A reference
    # can leave the trained envelope between its supplied samples.
    reference_times = np.arange(count + 1, dtype=float) * env.dt
    reference_samples = [reference.sample(t) for t in reference_times]
    requested = np.stack([sample[0] for sample in reference_samples])
    velocities = np.stack([sample[1] for sample in reference_samples])
    metrics = {
        "task": "user CSV Cartesian tip-position tracking",
        "policy": str(policy_path.resolve()),
        "policy_sha256": hashlib.sha256(policy_bytes).hexdigest(),
        "reference": str(reference_path.resolve()),
        "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "interpolation": "C2 quintic Hermite; gradient knot derivatives; endpoint derivatives zero; endpoint holds",
        "reference_units": "millimetre offsets relative to measured settled home",
        "home_m": home.tolist(),
        "domain": domain,
        "control_hz": 1.0 / env.dt,
        "preview_offsets_s": PREVIEW_OFFSETS.tolist(),
        "duration_requested_s": reference.duration_s,
        "duration_completed_s": float(trace[-1, 0]),
        "samples": len(rows),
        "expected_samples": count,
        "completed": len(rows) == count,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "faults": fault_count,
        "rmse_mm": float(np.sqrt(np.mean(squared))),
        "steady_from_s": steady_from_s,
        "steady_rmse_mm": float(np.sqrt(np.mean(squared[steady])))
        if np.any(steady)
        else None,
        "axis_rmse_mm": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "mean_error_mm": float(np.mean(np.sqrt(squared))),
        "p95_error_mm": float(np.percentile(np.sqrt(squared), 95.0)),
        "max_error_mm": float(np.sqrt(np.max(squared))),
        "command_bound_violations": bound_violations,
        "command_slew_violations": slew_violations,
        "command_lower_bounds_psi": lower.tolist(),
        "command_upper_bounds_psi": upper.tolist(),
        "fill_rates_psi_s": fill_rates.tolist(),
        "vent_rates_psi_s": vent_rates.tolist(),
        "projected_step_fraction": projected_steps / len(rows),
        "max_measured_pressure_psi": float(np.max(trace[:, 14:17])),
        "max_bend_deg": float(np.max(np.abs(trace[:, 17]))),
        "max_out_of_plane_deg": float(np.max(np.abs(trace[:, 18]))),
        "reference_max_axis_offsets_mm": (
            np.max(np.abs(requested), axis=0) * 1000.0
        ).tolist(),
        "reference_max_radius_mm": float(
            np.max(np.linalg.norm(requested, axis=1)) * 1000.0
        ),
        "reference_max_speed_mm_s": float(
            np.max(np.linalg.norm(velocities, axis=1)) * 1000.0
        ),
        "trained_axis_envelope_mm": (AXIS_LIMITS_M * 1000.0).tolist(),
        "reference_within_trained_axis_envelope_at_control_samples": bool(
            np.all(np.abs(requested) <= AXIS_LIMITS_M + 1e-12)
        ),
        "interpretation": "Custom simulation result; tracking and generalization are established only for the evaluated path and domain.",
        "trace_columns": list(TRACE_COLUMNS),
    }
    np.savetxt(
        output / "trace.csv",
        trace,
        delimiter=",",
        header=",".join(TRACE_COLUMNS),
        comments="",
        fmt="%.10g",
    )
    if (
        policy_path.read_bytes() != policy_bytes
        or reference_path.read_bytes() != reference_bytes
    ):
        raise RuntimeError(
            "an input file changed during evaluation; rerun with frozen inputs"
        )
    (output / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--steady-from-s", type=float, default=3.0)
    args = parser.parse_args()
    try:
        metrics = follow_path(
            args.policy,
            args.reference,
            args.output,
            seed=args.seed,
            steady_from_s=args.steady_from_s,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(metrics, indent=2))
    return (
        0
        if (
            metrics["completed"]
            and metrics["faults"] == 0
            and metrics["command_bound_violations"] == 0
            and metrics["command_slew_violations"] == 0
        )
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
'''

# ----- Original embedded file: course-project/rl_tracking/full_actuation.py -----
_EMBEDDED_FILES['course-project/rl_tracking/full_actuation.py'] = r'''"""Train and evaluate a four-column Cartesian controller with no sealed reservoir.

This uses the declared coursework plant: measured mechanical parameters,
identity regulator gains, zero transport delay, and pneumatic lag. S1--S4 are
all active absolute-pressure channels. No pre-inflation offset is added.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from soft_robotic_arm import RobotCalibration, SoftArmSim

from course_project.experiment import SimulationExperimentConfig, build_tracking_environment
from course_project.references import ConstantReference

from .follow_path import CartesianCSVReference
from .random_evaluation import generate_reference, polynomial_axis_extrema, reference_from_manifest
from .tip_experiment import (
    AXIS_LIMITS_M,
    TipCase,
    VectorReference,
    source_snapshot,
    test_cases,
    training_cases,
    validation_cases,
)
from .tip_policy import LOWER, UPPER, TipPolicy

NEUTRAL = np.full(4, 4.5)
# An informed starting controller for a .6 s lag with no transport delay.
# Preview is at least .5 s, so velocity feedforward starts smaller than the
# sealed-S1 controller's .9 s value. Both initial and learned use this design.
INITIAL = np.array([1.0, 1.0, 1.0, 0.1, 0.02, 0.3, 0.05, 0.05, 0.5])
CONTROLLERS = ("learned", "initial", "pid", "neutral")
TRACE_COLUMNS = [
    "time_s",
    "ref_x_mm",
    "ref_y_mm",
    "ref_z_mm",
    "tip_x_mm",
    "tip_y_mm",
    "tip_z_mm",
    *[f"requested_s{i}_psi" for i in range(1, 5)],
    *[f"applied_s{i}_psi" for i in range(1, 5)],
    *[f"measured_s{i}_psi" for i in range(1, 5)],
    "faulted",
    "command_delta_squared",
    "bend_deg",
    "out_of_plane_deg",
]


def make_environment(case, *, noise_override=None):
    cal = RobotCalibration.load()
    cfg = cal.make_arm_config()
    rng = np.random.default_rng(case.domain_seed)
    domain = {
        "mass_scale": 1.0,
        "stiffness_scale": 1.0,
        "pneumatic_scale": 1.0,
        "pressure_noise_psi": 0.002,
        "reservoir_column": None,
        "transport_delay_s": 0.0,
        "regulator_gain": 1.0,
        "regulator_bias_psi": 0.0,
        "preinflation_offset_psi": 0.0,
    }
    if case.randomized:
        domain.update(
            mass_scale=float(rng.uniform(0.9, 1.1)),
            stiffness_scale=float(rng.uniform(0.9, 1.1)),
            pneumatic_scale=float(rng.uniform(0.85, 1.15)),
            pressure_noise_psi=float(rng.uniform(0.001, 0.004)),
        )
    cfg.mass *= domain["mass_scale"]
    cfg.tip_mass *= domain["mass_scale"]
    cfg.base_stiffness *= domain["stiffness_scale"]
    cfg.tau_pneumatic *= domain["pneumatic_scale"]
    coupling = cal.simulator_kwargs("parallel", 0.0)
    sim = SoftArmSim(
        cfg=cfg,
        control_hz=100.0,
        seed=case.domain_seed,
        reservoir_column=None,
        strict_segment_commands=True,
        actuator_delay_s=0.0,
        actuator_pressure_gain=1.0,
        actuator_pressure_bias_psi=0.0,
        sensor_noise_psi=(
            domain["pressure_noise_psi"] if noise_override is None else noise_override
        ),
        curvature_coupling=coupling["curvature_coupling"],
        extension_coupling=coupling["extension_coupling"],
    )
    env = build_tracking_environment(
        SimulationExperimentConfig(
            action_mode="segments_four",
            seed=case.domain_seed,
            settle_time_s=5.0,
            episode_duration_s=case.duration_s,
        ),
        simulator=sim,
    )
    env.reference_signal = ConstantReference(0.0)
    return env, domain


def identify_jacobian():
    env, _ = make_environment(TipCase("identification", "constant", 2, 2), noise_override=0.0)
    sim = env.plant.sim
    columns = []
    try:
        for channel in range(4):
            tips = []
            for sign in (-1, 1):
                sim.reset()
                for _ in range(1000):
                    sim.step(NEUTRAL)
                pressure = NEUTRAL.copy()
                pressure[channel] += 0.5 * sign
                for _ in range(1000):
                    tip = sim.step(pressure)["tip_pos"].copy()
                tips.append(tip)
            columns.append(tips[1] - tips[0])
    finally:
        env.close()
    return np.stack(columns, axis=1)


def run_case(
    case,
    parameters,
    jacobian,
    kind="learned",
    pid_gains=(1.5, 0.5, 0.5),
    reference_manifest=None,
    trace_path=None,
):
    env, domain = make_environment(case)
    policy = TipPolicy(parameters, jacobian, NEUTRAL)
    reference = (
        VectorReference(case)
        if reference_manifest is None
        else reference_from_manifest(reference_manifest)
    )
    integral = np.zeros(3)
    rows = []
    faults = bounds = slews = projected = 0
    count = round(case.duration_s / env.dt)
    started = time.perf_counter()
    try:
        obs = env.reset()
        home = obs.plant.tip_position.copy()
        lo, hi = env.plant.pressure_bounds
        for _ in range(count):
            now = reference.sample(obs.time)
            pos = obs.plant.tip_position - home
            vel = obs.plant.tip_velocity
            previous = obs.previous_action.copy()
            if kind == "neutral":
                command = NEUTRAL.copy()
            elif kind == "pid":
                kp, ki, kd = pid_gains
                error = now[0] - pos
                integral = np.clip(integral + error * env.dt, -0.006, 0.006)
                command = NEUTRAL + policy.inverse @ (
                    kp * error + ki * integral + kd * (now[1] - vel)
                )
            else:
                preview = reference.preview(obs.time)
                command = policy.compute(
                    position_offset_m=pos,
                    velocity_m_s=vel,
                    reference_now_m=now[0],
                    preview_positions_m=preview[0],
                    preview_velocities_m_s=preview[1],
                    preview_accelerations_m_s2=preview[2],
                    previous_applied_psi=previous,
                    dt=env.dt,
                )
            result = env.step(command)
            obs = result.observation
            target = reference.sample(obs.time)[0]
            actual = obs.plant.tip_position - home
            applied = np.asarray(result.info["applied_action"])
            delta = applied - previous
            bounds += int(np.any(applied < lo - 1e-8) or np.any(applied > hi + 1e-8))
            slews += int(np.any(delta > 0.06 + 1e-8) or np.any(delta < -0.08 - 1e-8))
            projected += int(np.any(np.abs(command - applied) > 1e-8))
            faults = int(result.info["fault_count"])
            rows.append(
                [
                    obs.time,
                    *(target * 1000),
                    *(actual * 1000),
                    *command,
                    *applied,
                    *env._measured_action_pressures(obs.plant),
                    float(result.info["faulted"]),
                    float(delta @ delta),
                    np.rad2deg(obs.bend_angle),
                    np.rad2deg(obs.out_of_plane_angle),
                ]
            )
            if result.terminated or result.truncated:
                break
    finally:
        env.close()
    trace = np.asarray(rows)
    squared = np.sum((trace[:, 1:4] - trace[:, 4:7]) ** 2, axis=1)
    steady = trace[:, 0] >= 3.0
    cost = (
        float(squared.sum() / count + 0.002 * trace[:, 20].sum() / count)
        + 1000 * (count - len(trace)) / count
        + 1000 * faults
    )
    metrics = {
        "case": asdict(case),
        "controller": kind,
        "domain": domain,
        "home_m": home.tolist(),
        "cost": cost,
        "rmse_mm": float(np.sqrt(np.mean(squared))),
        "steady_rmse_mm": float(np.sqrt(np.mean(squared[steady]))) if np.any(steady) else None,
        "max_error_mm": float(np.sqrt(np.max(squared))),
        "p95_error_mm": float(np.percentile(np.sqrt(squared), 95)),
        "axis_rmse_mm": np.sqrt(np.mean((trace[:, 1:4] - trace[:, 4:7]) ** 2, axis=0)).tolist(),
        "samples": len(trace),
        "expected_samples": count,
        "completed": len(trace) == count,
        "faults": faults,
        "command_bound_violations": bounds,
        "command_slew_violations": slews,
        "projected_step_fraction": projected / len(trace),
        "max_measured_pressure_psi": float(trace[:, 15:19].max()),
        "command_span_psi": np.ptp(trace[:, 11:15], axis=0).tolist(),
        "wall_s": time.perf_counter() - started,
    }
    if trace_path:
        np.savez_compressed(trace_path, trace=trace, columns=np.asarray(TRACE_COLUMNS))
    return metrics


def candidate(job):
    parameters, cases, jacobian = job
    results = [run_case(c, parameters, jacobian) for c in cases]
    return float(np.mean([r["cost"] for r in results])), results


def train(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "policy.json").exists():
        raise ValueError("Use a fresh output directory to preserve the earlier training run")
    source_hash = source_snapshot(output)
    jacobian = identify_jacobian()
    rng = np.random.default_rng(args.seed)
    mean = INITIAL.copy()
    std = np.array([0.12, 0.12, 0.12, 0.18, 0.08, 0.15, 0.04, 0.05, 0.12])
    best = mean.copy()
    best_cost = candidate((best, validation_cases(), jacobian))[0]
    history, steps = [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for generation in range(args.generations):
            cases = training_cases(1000 + args.seed * 100 + generation)
            population = np.clip(rng.normal(mean, std, (args.population, 9)), LOWER, UPPER)
            population[0], population[1] = mean, best
            scores = list(pool.map(candidate, [(p, cases, jacobian) for p in population]))
            idx = np.argsort([score[0] for score in scores])[: max(3, args.population // 4)]
            elite = population[idx]
            mean = 0.25 * mean + 0.75 * elite.mean(axis=0)
            std = np.maximum(
                0.25 * std + 0.75 * elite.std(axis=0),
                [0.015, 0.015, 0.015, 0.015, 0.008, 0.012, 0.004, 0.006, 0.012],
            )
            proposals = [population[idx[0]], mean, best]
            valid = list(
                pool.map(candidate, [(p, validation_cases(), jacobian) for p in proposals])
            )
            winner = int(np.argmin([v[0] for v in valid]))
            if valid[winner][0] < best_cost:
                best, best_cost = proposals[winner].copy(), valid[winner][0]
            steps += sum(r["samples"] for _, rs in scores for r in rs)
            metadata = {
                "action_mode": "segments_four",
                "reservoir_column": None,
                "training_seed": args.seed,
                "generation": generation + 1,
                "training_steps": steps,
                "validation_cost": best_cost,
                "source_manifest_sha256": source_hash,
                "test_used_for_selection": False,
                "training_families": ["sine", "multisine", "constant"],
                "amplitude_axis_limits_mm": (AXIS_LIMITS_M * 1000).tolist(),
                "plant": "coursework four-active model; identity regulators; zero transport delay; pneumatic lag retained",
                "initial_parameters": INITIAL.tolist(),
            }
            TipPolicy(best, jacobian, NEUTRAL).save(output / "policy.json", metadata)
            history.append(
                {
                    "generation": generation + 1,
                    "training_steps": steps,
                    "training_cost": min(s[0] for s in scores),
                    "validation_cost": best_cost,
                    "best": best.tolist(),
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                }
            )
            (output / "training.json").write_text(
                json.dumps(
                    {
                        "args": vars(args),
                        "source_hash": source_hash,
                        "initial_parameters": INITIAL.tolist(),
                        "jacobian_m_per_psi": jacobian.tolist(),
                        "history": history,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(history[-1]), flush=True)


def evaluate_job(job):
    case, parameters, jacobian, kind, pid_gains, manifest, path = job
    return run_case(case, parameters, jacobian, kind, pid_gains, manifest, path)


def summarize(results):
    summary = {}
    for kind in CONTROLLERS:
        rows = [r for r in results if r["controller"] == kind]
        summary[kind] = {
            "episodes": len(rows),
            "completed": sum(r["completed"] for r in rows),
            "mean_rmse_mm": float(np.mean([r["rmse_mm"] for r in rows])),
            "pooled_rmse_mm": float(
                np.sqrt(
                    np.average(
                        [r["rmse_mm"] ** 2 for r in rows], weights=[r["samples"] for r in rows]
                    )
                )
            ),
            "mean_steady_rmse_mm": float(np.mean([r["steady_rmse_mm"] for r in rows])),
            "worst_rmse_mm": max(r["rmse_mm"] for r in rows),
            "worst_sample_error_mm": max(r["max_error_mm"] for r in rows),
            "faults": sum(r["faults"] for r in rows),
            "command_bound_violations": sum(r["command_bound_violations"] for r in rows),
            "command_slew_violations": sum(r["command_slew_violations"] for r in rows),
        }
    return summary


def evaluate(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise ValueError("Use a fresh evaluation output directory")
    (output / "traces").mkdir(exist_ok=True)
    policy_path = Path(args.policy)
    policy_bytes = policy_path.read_bytes()
    policy = TipPolicy.load(policy_path)
    if policy.action_size != 4 or not np.array_equal(policy.neutral_psi, NEUTRAL):
        raise ValueError("four-output policy and four 4.5 psi neutral commands required")
    policy_hash = hashlib.sha256(policy_bytes).hexdigest()
    source_hash = source_snapshot(output)
    (output / "frozen-policy.json").write_bytes(policy_bytes)
    # Tune PID on validation only, before opening any test episodes.
    choices = [(kp, ki, kd) for kp in (0.7, 1.5, 2.5) for ki in (0.15, 0.5) for kd in (0.1, 0.5)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            (c, INITIAL, policy.jacobian_m_per_psi, "pid", g, None, None)
            for g in choices
            for c in validation_cases()
        ]
        tuned = list(pool.map(evaluate_job, jobs))
        costs = [
            np.mean([r["cost"] for r in tuned[i * 6 : (i + 1) * 6]]) for i in range(len(choices))
        ]
        gains = choices[int(np.argmin(costs))]
        print(json.dumps({"pid_validation_cost": min(costs), "pid_gains": gains}), flush=True)
        cases = [(case, None, "held-out") for case in test_cases()]
        manifests = []
        for family_index, family in enumerate(("random_multisine", "irregular_waypoints")):
            for i in range(12):
                seed = 2026102800 + family_index * 100 + i
                _, manifest = generate_reference(family, seed, i % 2 == 0)
                manifest["name"] = f"{family}-{i:02d}"
                manifests.append(manifest)
                for randomized in (False, True):
                    name = manifest["name"] + ("-randomized" if randomized else "-nominal")
                    case = TipCase(
                        name,
                        family,
                        seed,
                        2027102800 + 1000 * family_index + 2 * i + int(randomized),
                        duration_s=30.0,
                        randomized=randomized,
                    )
                    cases.append((case, manifest, "fresh-random"))
        jobs = []
        for case, manifest, suite in cases:
            for kind in CONTROLLERS:
                params = INITIAL if kind == "initial" else policy.parameters
                path = str(output / "traces" / f"{case.name}-{kind}.npz")
                jobs.append((case, params, policy.jacobian_m_per_psi, kind, gains, manifest, path))
        results = []
        for idx, result in enumerate(pool.map(evaluate_job, jobs)):
            result["suite"] = cases[idx // 4][2]
            result["trace"] = f"traces/{result['case']['name']}-{result['controller']}.npz"
            results.append(result)
            if idx % 4 == 3:
                print(
                    json.dumps(
                        {
                            "case": result["case"]["name"],
                            "rmse": {r["controller"]: r["rmse_mm"] for r in results[-4:]},
                        }
                    ),
                    flush=True,
                )
    if policy_path.read_bytes() != policy_bytes:
        raise RuntimeError("Policy changed during evaluation")
    report = {
        "task": "3D Cartesian tip tracking with four active columns and no PRC",
        "policy": str(policy_path.resolve()),
        "frozen_policy_sha256": policy_hash,
        "evaluation_source_manifest_sha256": source_hash,
        "pid_gains": gains,
        "pid_validation_cost": min(costs),
        "policy_metadata": json.loads(policy_bytes)["metadata"],
        "reference_axis_limits_mm": (AXIS_LIMITS_M * 1000).tolist(),
        "control_hz": 100,
        "startup_included": True,
        "steady_from_s": 3.0,
        "ideal_cartesian_sensing": True,
        "no_test_training_or_selection": True,
        "held_out_scenarios": 42,
        "fresh_random_unique_paths": 24,
        "fresh_random_scenarios": 48,
        "trace_columns": TRACE_COLUMNS,
        "reference_manifests": manifests,
        "summary": {
            suite: summarize([r for r in results if r["suite"] == suite])
            for suite in ("held-out", "fresh-random")
        },
        "results": results,
        "interpretation": "Different plant from sealed-S1 digital twin. Same measured mechanics; no sealed reservoir, identity regulators and zero transport delay. No hardware or universal-reference claim.",
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "summary.json").write_text(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("results", "reference_manifests")},
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(report["summary"]), flush=True)


def follow(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise ValueError("Use a fresh output directory")
    policy_bytes = Path(args.policy).read_bytes()
    policy = TipPolicy.load(args.policy)
    if policy.action_size != 4 or not np.array_equal(policy.neutral_psi, NEUTRAL):
        raise ValueError("four-column checkpoint required")
    reference = CartesianCSVReference.from_csv(args.reference)
    reference_hash = hashlib.sha256(Path(args.reference).read_bytes()).hexdigest()
    reference_maximum = polynomial_axis_extrema(reference)
    # Preserve the exact path interpolation used by the CSV runner.
    manifest = {
        "family": "irregular_waypoints",
        "times_s": reference.times.tolist(),
        "positions_m": reference.positions.tolist(),
    }
    duration = np.ceil(reference.duration_s * 100 - 1e-10) / 100
    case = TipCase(
        "custom-csv",
        "waypoints",
        0,
        args.seed,
        duration_s=float(duration),
        randomized=args.randomized,
    )
    metrics = run_case(
        case,
        policy.parameters,
        policy.jacobian_m_per_psi,
        reference_manifest=manifest,
        trace_path=output / "trace.npz",
    )
    if Path(args.policy).read_bytes() != policy_bytes:
        raise RuntimeError("Policy changed during control run")
    if hashlib.sha256(Path(args.reference).read_bytes()).hexdigest() != reference_hash:
        raise RuntimeError("Reference changed during control run")
    metrics.update(
        policy_sha256=hashlib.sha256(policy_bytes).hexdigest(),
        reference=str(Path(args.reference).resolve()),
        reference_duration_s=reference.duration_s,
        reference_sha256=reference_hash,
        maximum_reference_axis_offsets_mm=(1000 * reference_maximum).tolist(),
        within_trained_position_envelope=bool(np.all(reference_maximum <= AXIS_LIMITS_M + 1e-12)),
        trace_columns=TRACE_COLUMNS,
        reference_modified_online=False,
    )
    (output / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("evaluate")
    p.add_argument("--policy", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("follow")
    p.add_argument("--policy", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--randomized", action="store_true")
    args = parser.parse_args()
    {"train": train, "evaluate": evaluate, "follow": follow}[args.command](args)


if __name__ == "__main__":
    main()
'''

# ----- Original embedded file: course-project/rl_tracking/random_evaluation.py -----
_EMBEDDED_FILES['course-project/rl_tracking/random_evaluation.py'] = r'''"""Frozen, matched random-reference Cartesian tracking evaluation.

This evaluates the existing policy; it performs no training or gain selection.
The default benchmark contains 24 independently generated 30-second paths, each
run in nominal and randomized plants with four matched controllers. References
are five-component random multisines or irregular C2 quintic waypoint curves.
Half of each family starts at a random reference offset, and half at zero.
Every path is globally scaled once before evaluation to the existing axis
envelope. No position clipping or online reference projection is performed.

Run with the project's Python environment::

    python -m rl_tracking.random_evaluation --workers 4

All controller traces are retained at the 100 Hz control rate as compressed
NumPy files; column labels and units are stored alongside each trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .follow_path import CartesianCSVReference
from .tip_experiment import (
    AXIS_LIMITS_M,
    NEUTRAL,
    CartesianPID,
    TipCase,
    make_environment,
    source_snapshot,
)
from .tip_policy import INITIAL_PARAMETERS, PREVIEW_OFFSETS, TipPolicy

REFERENCE_SEED_BASE = 2026102700
DOMAIN_SEED_BASE = 2027102700
PID_GAINS = (1.5, 0.5, 0.5)
CONTROLLERS = ("learned", "initial", "pid", "neutral")
TRACE_COLUMNS = (
    "time_s",
    "ref_x_mm",
    "ref_y_mm",
    "ref_z_mm",
    "tip_x_mm",
    "tip_y_mm",
    "tip_z_mm",
    "error_norm_mm",
    "requested_s2_psi",
    "requested_s3_psi",
    "requested_s4_psi",
    "cmd_s2_psi",
    "cmd_s3_psi",
    "cmd_s4_psi",
    "measured_s2_psi",
    "measured_s3_psi",
    "measured_s4_psi",
    "bend_deg",
    "out_of_plane_deg",
    "faulted",
)


class RandomMultiSineReference:
    """Analytic random 3D multisine, optionally with a C2 zero-start ramp."""

    def __init__(self, amplitudes_m, frequencies_hz, phases_rad, ramp_s=0.0):
        self.amplitudes = np.asarray(amplitudes_m, dtype=float)
        self.omega = 2.0 * np.pi * np.asarray(frequencies_hz, dtype=float)
        self.phases = np.asarray(phases_rad, dtype=float)
        self.ramp_s = float(ramp_s)
        if any(a.shape != (3, 5) for a in (self.amplitudes, self.omega, self.phases)):
            raise ValueError(
                "five finite sinusoid parameters per Cartesian axis required"
            )
        if not all(
            np.all(np.isfinite(a)) for a in (self.amplitudes, self.omega, self.phases)
        ):
            raise ValueError("finite sinusoid parameters required")
        if np.any(self.omega <= 0) or not np.isfinite(self.ramp_s) or self.ramp_s < 0:
            raise ValueError(
                "positive frequencies and nonnegative finite ramp required"
            )

    def sample(self, time_s):
        t = float(time_s)
        if not np.isfinite(t):
            raise ValueError("finite sample time required")
        phase = self.omega * t + self.phases
        p = np.sum(self.amplitudes * np.sin(phase), axis=1)
        v = np.sum(self.amplitudes * self.omega * np.cos(phase), axis=1)
        a = np.sum(-self.amplitudes * self.omega**2 * np.sin(phase), axis=1)
        if self.ramp_s and t < self.ramp_s:
            if t <= 0:
                return np.zeros(3), np.zeros(3), np.zeros(3)
            z = t / self.ramp_s
            s = 10 * z**3 - 15 * z**4 + 6 * z**5
            ds = (30 * z**2 - 60 * z**3 + 30 * z**4) / self.ramp_s
            dds = (60 * z - 180 * z**2 + 120 * z**3) / self.ramp_s**2
            return s * p, ds * p + s * v, dds * p + 2 * ds * v + s * a
        return p, v, a

    def preview(self, time_s):
        samples = [self.sample(float(time_s) + offset) for offset in PREVIEW_OFFSETS]
        return tuple(np.stack([s[i] for s in samples]) for i in range(3))


def polynomial_axis_extrema(reference):
    """Exact extrema of the interpolated quintics, including interior overshoot."""
    maximum = np.zeros(3)
    for coefficients in reference.coefficients:
        for axis in range(3):
            c = coefficients[:, axis]
            roots = np.polynomial.polynomial.polyroots(np.arange(1, 6) * c[1:])
            interior = [
                float(r.real) for r in roots if abs(r.imag) < 1e-10 and 0 < r.real < 1
            ]
            values = np.polynomial.polynomial.polyval([0.0, 1.0, *interior], c)
            maximum[axis] = max(maximum[axis], float(np.max(np.abs(values))))
    return maximum


def reference_from_manifest(manifest):
    if manifest["family"] == "random_multisine":
        return RandomMultiSineReference(
            manifest["amplitudes_m"],
            manifest["frequencies_hz"],
            manifest["phases_rad"],
            manifest["ramp_s"],
        )
    if manifest["family"] == "irregular_waypoints":
        return CartesianCSVReference(manifest["times_s"], manifest["positions_m"])
    raise ValueError(manifest["family"])


def generate_reference(family, seed, zero_start, duration_s=30.0):
    """Generate once, record all parameters, and globally bound the whole curve."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("positive finite duration required")
    rng = np.random.default_rng(seed)
    manifest = {
        "family": family,
        "reference_seed": int(seed),
        "duration_s": float(duration_s),
        "start_mode": "zero" if zero_start else "random_offset",
        "axis_envelope_mm": (AXIS_LIMITS_M * 1000).tolist(),
        "global_scale_margin": 0.98,
        "online_reference_projection": False,
    }
    if family == "random_multisine":
        frequencies = rng.uniform(0.025, 0.20, size=(3, 5))
        phases = rng.uniform(-np.pi, np.pi, size=(3, 5))
        weights = rng.dirichlet(np.full(5, 2.0), size=3)
        raw_amplitudes = (
            AXIS_LIMITS_M[:, None] * rng.uniform(0.65, 1.35, (3, 1)) * weights
        )
        raw_bounds = np.sum(np.abs(raw_amplitudes), axis=1)
        scale = min(1.0, float(np.min(0.98 * AXIS_LIMITS_M / raw_bounds)))
        manifest.update(
            {
                "frequencies_hz": frequencies.tolist(),
                "phases_rad": phases.tolist(),
                "weights": weights.tolist(),
                "amplitudes_m": (raw_amplitudes * scale).tolist(),
                "ramp_s": 2.0 if zero_start else 0.0,
                "bound_method": "analytic sum of absolute sinusoid amplitudes; C2 ramp in [0,1]",
            }
        )
    elif family == "irregular_waypoints":
        intervals = rng.uniform(1.7, 3.6, size=11)
        times = np.concatenate([[0.0], np.cumsum(intervals)])
        times *= duration_s / times[-1]
        raw_positions = rng.uniform(-1.15, 1.15, size=(len(times), 3)) * AXIS_LIMITS_M
        if zero_start:
            raw_positions[0] = 0.0
        raw_bounds = polynomial_axis_extrema(
            CartesianCSVReference(times, raw_positions)
        )
        scale = min(1.0, float(np.min(0.98 * AXIS_LIMITS_M / raw_bounds)))
        manifest.update(
            {
                "times_s": times.tolist(),
                "positions_m": (raw_positions * scale).tolist(),
                "raw_positions_m": raw_positions.tolist(),
                "interpolation": "existing CartesianCSVReference C2 quintic Hermite with gradient knot derivatives and zero endpoint derivatives",
                "bound_method": "all polynomial derivative roots plus endpoints on every interpolated segment",
            }
        )
    else:
        raise ValueError(family)
    manifest["global_rescaling_factor"] = scale
    manifest["raw_axis_max_or_guaranteed_bound_mm"] = (raw_bounds * 1000).tolist()
    manifest["axis_max_or_guaranteed_bound_mm"] = (raw_bounds * scale * 1000).tolist()
    reference = reference_from_manifest(manifest)
    sample_times = np.linspace(0, duration_s, round(duration_s * 100) + 1)
    samples = [reference.sample(t) for t in sample_times]
    positions = np.stack([s[0] for s in samples])
    manifest.update(
        {
            "initial_reference_mm": (reference.sample(0)[0] * 1000).tolist(),
            "sampled_max_axis_offsets_mm": (
                np.max(np.abs(positions), axis=0) * 1000
            ).tolist(),
            "sampled_max_radius_mm": float(
                np.max(np.linalg.norm(positions, axis=1)) * 1000
            ),
            "sampled_max_speed_mm_s": float(
                max(np.linalg.norm(s[1]) for s in samples) * 1000
            ),
            "sampled_max_acceleration_mm_s2": float(
                max(np.linalg.norm(s[2]) for s in samples) * 1000
            ),
            "bound_verified": bool(np.all(raw_bounds * scale <= AXIS_LIMITS_M + 1e-12)),
        }
    )
    return reference, manifest


def trace_metrics(
    trace, *, expected_samples, dt, neutral_psi=NEUTRAL, steady_from_s=3.0
):
    """Score every observed sample, including startup, with explicit units."""
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 2 or trace.shape[1] != len(TRACE_COLUMNS) or not len(trace):
        raise ValueError("a nonempty trace with the documented columns is required")
    error = trace[:, 1:4] - trace[:, 4:7]
    distance = np.linalg.norm(error, axis=1)
    steady = trace[:, 0] >= steady_from_s
    pressure = trace[:, 11:14]
    delta = np.diff(np.vstack([neutral_psi, pressure]), axis=0)

    def tracking(mask):
        e = error[mask]
        if not len(e):
            return None
        d = np.linalg.norm(e, axis=1)
        return {
            "rmse_mm": float(np.sqrt(np.mean(np.sum(e**2, axis=1)))),
            "axis_rmse_mm": np.sqrt(np.mean(e**2, axis=0)).tolist(),
            "mean_error_mm": float(np.mean(d)),
            "p95_error_mm": float(np.percentile(d, 95)),
            "p99_error_mm": float(np.percentile(d, 99)),
            "max_error_mm": float(np.max(d)),
            "axis_bias_mm": np.mean(e, axis=0).tolist(),
        }

    full = tracking(np.ones(len(trace), dtype=bool))
    settled = tracking(steady)
    return {
        **full,
        "steady_from_s": steady_from_s,
        "steady_samples": int(np.sum(steady)),
        "steady_rmse_mm": settled["rmse_mm"] if settled else None,
        "steady": settled,
        "samples": len(trace),
        "expected_samples": expected_samples,
        "completed": len(trace) == expected_samples,
        "duration_completed_s": float(trace[-1, 0]),
        "fraction_below_0_5mm": float(np.mean(distance < 0.5)),
        "fraction_below_1mm": float(np.mean(distance < 1.0)),
        "command_rms_deviation_from_neutral_psi": float(
            np.sqrt(np.mean((pressure - neutral_psi) ** 2))
        ),
        "command_axis_rms_deviation_from_neutral_psi": np.sqrt(
            np.mean((pressure - neutral_psi) ** 2, axis=0)
        ).tolist(),
        "command_total_variation_psi": float(np.sum(np.abs(delta))),
        "command_axis_total_variation_psi": np.sum(np.abs(delta), axis=0).tolist(),
        "command_mean_absolute_slew_psi_s": float(np.mean(np.abs(delta)) / dt),
        "command_max_absolute_slew_psi_s": float(np.max(np.abs(delta)) / dt),
        "max_command_pressure_psi": float(np.max(pressure)),
        "min_command_pressure_psi": float(np.min(pressure)),
        "max_measured_pressure_psi": float(np.max(trace[:, 14:17])),
        "min_measured_pressure_psi": float(np.min(trace[:, 14:17])),
        "max_bend_deg": float(np.max(np.abs(trace[:, 17]))),
        "max_out_of_plane_deg": float(np.max(np.abs(trace[:, 18]))),
    }


def run_scenario(job):
    """Run matched plants with identical seeds and no changes to reference or gains."""
    manifest, randomized, domain_seed, policy_path, policy_hash, output_path = job
    policy_bytes = Path(policy_path).read_bytes()
    if hashlib.sha256(policy_bytes).hexdigest() != policy_hash:
        raise RuntimeError("frozen checkpoint changed before evaluation")
    reference = reference_from_manifest(manifest)
    scenario_name = manifest["name"] + ("-randomized" if randomized else "-nominal")
    case = TipCase(
        scenario_name,
        "constant",
        manifest["reference_seed"],
        domain_seed,
        duration_s=manifest["duration_s"],
        randomized=randomized,
    )
    results = []
    for controller in CONTROLLERS:
        started = time.perf_counter()
        policy = TipPolicy.load(policy_path)
        if controller == "initial":
            policy.parameters = INITIAL_PARAMETERS.copy()
        pid = CartesianPID(policy.jacobian_m_per_psi, PID_GAINS)
        env, domain = make_environment(case)
        rows = []
        faults = bound_violations = slew_violations = projected_steps = 0
        terminated = truncated = False
        try:
            obs = env.reset()
            home = obs.plant.tip_position.copy()
            expected = round(case.duration_s / env.dt)
            lower, upper = env.plant.pressure_bounds
            fill = np.asarray(env.projector.fill_rates)
            vent = np.asarray(env.projector.vent_rates)
            for _ in range(expected):
                now = reference.sample(obs.time)
                pos = obs.plant.tip_position - home
                previous = obs.previous_action.copy()
                if controller == "neutral":
                    command = policy.neutral_psi.copy()
                elif controller == "pid":
                    command = pid.compute(pos, obs.plant.tip_velocity, now, env.dt)
                else:
                    preview = reference.preview(obs.time)
                    command = policy.compute(
                        position_offset_m=pos,
                        velocity_m_s=obs.plant.tip_velocity,
                        reference_now_m=now[0],
                        preview_positions_m=preview[0],
                        preview_velocities_m_s=preview[1],
                        preview_accelerations_m_s2=preview[2],
                        previous_applied_psi=previous,
                        dt=env.dt,
                    )
                result = env.step(command)
                obs = result.observation
                target = reference.sample(obs.time)[0]
                actual = obs.plant.tip_position - home
                applied = np.asarray(result.info["applied_action"])
                delta = applied - previous
                bound_violations += int(
                    np.any(applied < lower - 1e-8) or np.any(applied > upper + 1e-8)
                )
                slew_violations += int(
                    np.any(delta > fill * env.dt + 1e-8)
                    or np.any(delta < -vent * env.dt - 1e-8)
                )
                projected_steps += int(np.any(np.abs(command - applied) > 1e-8))
                measured = env._measured_action_pressures(obs.plant)
                rows.append(
                    [
                        obs.time,
                        *(target * 1000),
                        *(actual * 1000),
                        np.linalg.norm(target - actual) * 1000,
                        *command,
                        *applied,
                        *measured,
                        np.rad2deg(obs.bend_angle),
                        np.rad2deg(obs.out_of_plane_angle),
                        float(result.info["faulted"]),
                    ]
                )
                faults = int(result.info["fault_count"])
                terminated, truncated = result.terminated, result.truncated
                if terminated or truncated:
                    break
        finally:
            env.close()
        trace = np.asarray(rows, dtype=float)
        trace_path = Path(output_path) / "traces" / f"{scenario_name}-{controller}.npz"
        np.savez_compressed(trace_path, trace=trace, columns=np.asarray(TRACE_COLUMNS))
        results.append(
            {
                "scenario": scenario_name,
                "reference_name": manifest["name"],
                "family": manifest["family"],
                "start_mode": manifest["start_mode"],
                "reference_seed": manifest["reference_seed"],
                "domain_seed": domain_seed,
                "randomized": randomized,
                "domain": domain,
                "controller": controller,
                "policy_sha256": policy_hash,
                "home_m": home.tolist(),
                "control_hz": 1 / env.dt,
                "duration_requested_s": case.duration_s,
                **trace_metrics(trace, expected_samples=expected, dt=env.dt),
                "faults": faults,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "command_bound_violations": bound_violations,
                "command_slew_violations": slew_violations,
                "projected_step_fraction": projected_steps / len(rows),
                "command_lower_bounds_psi": lower.tolist(),
                "command_upper_bounds_psi": upper.tolist(),
                "fill_rates_psi_s": fill.tolist(),
                "vent_rates_psi_s": vent.tolist(),
                "trace": str(trace_path.relative_to(Path(output_path))),
                "wall_s": time.perf_counter() - started,
            }
        )
    return results


def summarize(results, trace_root=None):
    """Trial-weighted summaries; mean trial RMSE is not pooled sample RMSE."""
    summary = {}
    for kind in CONTROLLERS:
        group = [r for r in results if r["controller"] == kind]
        rmse = np.array([r["rmse_mm"] for r in group])
        sample_count = np.array([r["samples"] for r in group])
        steady_count = np.array([r["steady_samples"] for r in group])
        summary[kind] = {
            "episodes": len(group),
            "completed_episodes": sum(r["completed"] for r in group),
            "faults": sum(r["faults"] for r in group),
            "mean_trial_rmse_mm": float(np.mean(rmse)),
            "median_trial_rmse_mm": float(np.median(rmse)),
            "std_trial_rmse_mm": float(np.std(rmse)),
            "worst_trial_rmse_mm": float(np.max(rmse)),
            "pooled_rmse_mm": float(
                np.sqrt(np.sum(rmse**2 * sample_count) / np.sum(sample_count))
            ),
            "pooled_steady_rmse_mm": float(
                np.sqrt(
                    np.sum(
                        np.array([r["steady_rmse_mm"] for r in group]) ** 2
                        * steady_count
                    )
                    / np.sum(steady_count)
                )
            ),
            "pooled_mean_error_mm": float(
                np.sum(np.array([r["mean_error_mm"] for r in group]) * sample_count)
                / np.sum(sample_count)
            ),
            "pooled_fraction_below_0_5mm": float(
                np.sum(
                    np.array([r["fraction_below_0_5mm"] for r in group]) * sample_count
                )
                / np.sum(sample_count)
            ),
            "pooled_fraction_below_1mm": float(
                np.sum(
                    np.array([r["fraction_below_1mm"] for r in group]) * sample_count
                )
                / np.sum(sample_count)
            ),
            "mean_trial_steady_rmse_mm": float(
                np.mean([r["steady_rmse_mm"] for r in group])
            ),
            "mean_trial_mean_error_mm": float(
                np.mean([r["mean_error_mm"] for r in group])
            ),
            "mean_trial_p95_error_mm": float(
                np.mean([r["p95_error_mm"] for r in group])
            ),
            "mean_trial_p99_error_mm": float(
                np.mean([r["p99_error_mm"] for r in group])
            ),
            "worst_sample_error_mm": max(r["max_error_mm"] for r in group),
            "mean_axis_rmse_mm": np.mean(
                [r["axis_rmse_mm"] for r in group], axis=0
            ).tolist(),
            "mean_axis_bias_mm": np.mean(
                [r["axis_bias_mm"] for r in group], axis=0
            ).tolist(),
            "mean_command_rms_deviation_from_neutral_psi": float(
                np.mean([r["command_rms_deviation_from_neutral_psi"] for r in group])
            ),
            "mean_command_total_variation_psi": float(
                np.mean([r["command_total_variation_psi"] for r in group])
            ),
            "mean_projected_step_fraction": float(
                np.mean([r["projected_step_fraction"] for r in group])
            ),
            "bound_violations": sum(r["command_bound_violations"] for r in group),
            "slew_violations": sum(r["command_slew_violations"] for r in group),
        }
        if trace_root is not None:
            distances, steady_distances = [], []
            for r in group:
                with np.load(Path(trace_root) / r["trace"]) as saved:
                    trace = saved["trace"]
                    distances.append(trace[:, 7])
                    steady_distances.append(trace[trace[:, 0] >= 3.0, 7])
            d = np.concatenate(distances)
            sd = np.concatenate(steady_distances)
            summary[kind].update(
                {
                    "pooled_p95_error_mm": float(np.percentile(d, 95)),
                    "pooled_p99_error_mm": float(np.percentile(d, 99)),
                    "pooled_steady_p95_error_mm": float(np.percentile(sd, 95)),
                    "pooled_steady_p99_error_mm": float(np.percentile(sd, 99)),
                }
            )
    learned = {r["scenario"]: r for r in results if r["controller"] == "learned"}
    paired = {}
    for kind in CONTROLLERS[1:]:
        group = [r for r in results if r["controller"] == kind]
        relative = (
            np.array(
                [1 - learned[r["scenario"]]["rmse_mm"] / r["rmse_mm"] for r in group]
            )
            * 100
        )
        paired[kind] = {
            "learned_lower_rmse_scenarios": int(np.sum(relative > 0)),
            "scenarios": len(group),
            "reduction_of_mean_trial_rmse_percent": float(
                100
                * (
                    1
                    - summary["learned"]["mean_trial_rmse_mm"]
                    / summary[kind]["mean_trial_rmse_mm"]
                )
            ),
            "mean_paired_relative_reduction_percent": float(np.mean(relative)),
            "min_paired_relative_reduction_percent": float(np.min(relative)),
        }
    return {"controllers": summary, "matched_comparisons": paired}


def evaluate(policy_path, output_path, workers=4):
    output = Path(output_path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise ValueError(
            "output already contains a completed evaluation; use a fresh directory"
        )
    (output / "traces").mkdir(exist_ok=True)
    (output / "references").mkdir(exist_ok=True)
    policy_path = Path(policy_path).resolve()
    policy_bytes = policy_path.read_bytes()
    policy_hash = hashlib.sha256(policy_bytes).hexdigest()
    policy = TipPolicy.load(policy_path)
    if (
        not np.array_equal(policy.neutral_psi, NEUTRAL)
        or policy.integral_limit_m_s != 0.006
    ):
        raise ValueError(
            "checkpoint neutral/integral contract differs from this benchmark"
        )
    source_hash = source_snapshot(output)
    (output / "frozen-policy.json").write_bytes(policy_bytes)
    frozen_path = output / "frozen-policy.json"
    manifests, jobs = [], []
    for family_index, family in enumerate(("random_multisine", "irregular_waypoints")):
        for index in range(12):
            seed = REFERENCE_SEED_BASE + 100 * family_index + index
            reference, manifest = generate_reference(family, seed, index % 2 == 0)
            manifest["name"] = f"{family}-{index:02d}"
            manifests.append(manifest)
            prefix = output / "references" / manifest["name"]
            prefix.with_suffix(".json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            if family == "irregular_waypoints":
                np.savetxt(
                    prefix.with_suffix(".csv"),
                    np.column_stack([reference.times, reference.positions * 1000]),
                    delimiter=",",
                    header="time_s,x_mm,y_mm,z_mm",
                    comments="",
                    fmt="%.15g",
                )
            for randomized in (False, True):
                # Same path; a separate fresh plant seed per nominal/randomized scenario.
                domain_seed = (
                    DOMAIN_SEED_BASE + 1000 * family_index + 2 * index + int(randomized)
                )
                jobs.append(
                    (
                        manifest,
                        randomized,
                        domain_seed,
                        str(frozen_path),
                        policy_hash,
                        str(output),
                    )
                )
    protocol = {
        "task": "frozen Cartesian tip-position controller on fresh random references",
        "policy": str(policy_path),
        "frozen_policy_sha256": policy_hash,
        "evaluation_source_manifest_sha256": source_hash,
        "pid_gains": list(PID_GAINS),
        "pid_gain_source": "previous validation selection; fixed before new tests",
        "reference_seed_base": REFERENCE_SEED_BASE,
        "domain_seed_base": DOMAIN_SEED_BASE,
        "unique_paths": len(manifests),
        "scenarios": len(jobs),
        "controllers": list(CONTROLLERS),
        "episodes": len(jobs) * len(CONTROLLERS),
        "duration_s": 30.0,
        "control_hz": 100,
        "startup_included": True,
        "steady_from_s": 3.0,
        "preview_offsets_s": PREVIEW_OFFSETS.tolist(),
        "no_new_test_training_or_selection": True,
        "start_modes": "six zero-start and six random-offset starts per family; plant always starts at measured settled home",
        "reference_scaling": "one recorded global factor per path before any controller evaluation; axis bounds guaranteed over continuous interpolation",
        "illustrative_scenarios_fixed_before_evaluation": [
            "random_multisine-00-randomized",
            "irregular_waypoints-01-randomized",
        ],
        "measurement_assumptions": "Policy/PID receive ideal simulator tip position and velocity; randomized sensor noise is applied to pressure measurement only, not Cartesian state.",
        "metric_definitions": {
            "rmse_mm": "sqrt(mean over time of error_x^2+error_y^2+error_z^2)); no division by Cartesian dimension",
            "pooled_rmse_mm": "sqrt(sum of squared 3D errors over every retained sample divided by sample count)",
            "mean_trial_rmse_mm": "arithmetic mean of individual scenario 3D RMSE values",
            "steady": "samples at time>=3s; full metrics retain startup",
            "pressure_effort": "RMS of applied command minus neutral across all times and three channels, in psi; not energy",
            "pressure_variation": "sum of absolute applied pressure command increments across three channels, including initial increment from neutral, in psi",
        },
        "interpretation": "Simulation evidence in a small relative workspace and stated reference bandwidth; no universal-reference or hardware guarantee. Learned and initial use preview; PID uses current reference position and analytic velocity.",
        "trace_columns": list(TRACE_COLUMNS),
        "reference_manifests": manifests,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(run_scenario, jobs):
            results.extend(group)
            print(
                json.dumps(
                    {
                        "scenario": group[0]["scenario"],
                        "rmse_mm": {r["controller"]: r["rmse_mm"] for r in group},
                        "completed": all(r["completed"] for r in group),
                        "faults": sum(r["faults"] for r in group),
                    }
                ),
                flush=True,
            )
            (output / "partial-results.json").write_text(
                json.dumps(results, indent=2) + "\n"
            )
    if (
        policy_path.read_bytes() != policy_bytes
        or frozen_path.read_bytes() != policy_bytes
    ):
        raise RuntimeError("policy changed during frozen evaluation")
    report = {
        **protocol,
        **summarize(results, output),
        "results": results,
        "wall_s": time.perf_counter() - started,
    }
    report["by_family"] = {
        family: summarize([r for r in results if r["family"] == family], output)
        for family in ("random_multisine", "irregular_waypoints")
    }
    report["by_domain"] = {
        name: summarize([r for r in results if r["randomized"] == randomized], output)
        for name, randomized in (("nominal", False), ("randomized", True))
    }
    report["by_start_mode"] = {
        mode: summarize([r for r in results if r["start_mode"] == mode], output)
        for mode in ("zero", "random_offset")
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "summary.json").write_text(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("results", "reference_manifests")
            },
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# Fresh random-reference evaluation",
        "",
        report["interpretation"],
        "",
        "24 unique random 30-second paths × nominal/randomized plant = 48 matched scenarios, each evaluated with four frozen controllers (192 episodes). Half the paths per family start at zero; half start at random reference offsets. Plant starts at its measured settled home.",
        "",
        "| Controller | Mean trial RMSE (mm) | Pooled RMSE (mm) | Pooled steady RMSE (mm) | Pooled P95 (mm) | Pooled P99 (mm) | Worst error (mm) | Complete | Faults |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in CONTROLLERS:
        s = report["controllers"][kind]
        lines.append(
            f"| {kind} | {s['mean_trial_rmse_mm']:.4f} | {s['pooled_rmse_mm']:.4f} | {s['pooled_steady_rmse_mm']:.4f} | {s['pooled_p95_error_mm']:.4f} | {s['pooled_p99_error_mm']:.4f} | {s['worst_sample_error_mm']:.4f} | {s['completed_episodes']}/{s['episodes']} | {s['faults']} |"
        )
    lines.extend(
        [
            "",
            "Learned-vs-baseline reductions compare the arithmetic mean of scenario RMSE values:",
            "",
        ]
    )
    for kind, comparison in report["matched_comparisons"].items():
        lines.append(
            f"- Versus {kind}: {comparison['reduction_of_mean_trial_rmse_percent']:.2f}% reduction; lower error in {comparison['learned_lower_rmse_scenarios']}/{comparison['scenarios']} scenarios."
        )
    lines.extend(
        [
            "",
            "All path parameters, the single global path scaling factor, exact interpolated waypoint bounds, domains, policy/source hashes, per-axis errors, bias, pressure metrics, and full 100 Hz traces are retained in this directory.",
            "",
            report["measurement_assumptions"],
            "",
            "PID gains were fixed at (1.5, 0.5, 0.5) from the previous validation set. No new test was used for training, tuning, or selecting the policy. Learned and initial controllers receive five future reference samples; PID receives the current reference and its analytic velocity. This is a comparison of complete controller designs, not an isolated proof of RL superiority.",
            "",
            "Pressure effort is command RMS deviation from neutral in psi; variation is summed absolute command changes in psi, not physical energy. Metrics include startup; steady metrics begin at 3 s. Pooled RMSE takes the square root only after pooling all squared 3D errors.",
            "",
            f"Frozen policy SHA-256: `{policy_hash}`",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "controllers": report["controllers"],
                "matched_comparisons": report["matched_comparisons"],
                "wall_s": report["wall_s"],
            }
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--policy", default="rl_tracking/policies/tip-cem-seed7.json"
    )
    parser.add_argument(
        "--output", default="runs/cartesian-random"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.policy, args.output, args.workers)


if __name__ == "__main__":
    main()
'''

# ----- Original embedded file: course-project/rl_tracking/reference_signals.py -----
_EMBEDDED_FILES['course-project/rl_tracking/reference_signals.py'] = r'''"""Smooth scalar reference components with analytic derivatives."""

import numpy as np
from course_project.references import ReferenceSample, _ReferenceBase


class RampedReference(_ReferenceBase):
    def __init__(self, reference, duration):
        self.reference, self.duration = reference, duration

    def sample(self, time):
        x = self.reference.sample(time)
        z = np.clip(time / self.duration, 0.0, 1.0)
        b = 10 * z**3 - 15 * z**4 + 6 * z**5
        db = (30 * z**2 - 60 * z**3 + 30 * z**4) / self.duration
        ddb = (60 * z - 180 * z**2 + 120 * z**3) / self.duration**2
        return ReferenceSample(
            b * x.position,
            b * x.velocity + db * x.position,
            b * x.acceleration + 2 * db * x.velocity + ddb * x.position,
        )


class ChirpReference(_ReferenceBase):
    def __init__(self, amplitude, duration, seed):
        self.amplitude, self.duration = amplitude, duration
        self.phase = np.random.default_rng(seed).uniform(-np.pi, np.pi)

    def sample(self, time):
        # Frequencies 0.03 to 0.18 Hz over the episode, continuous beyond it.
        slope = 0.15 / self.duration
        p = self.phase + 2 * np.pi * (0.03 * time + 0.5 * slope * time * time)
        w = 2 * np.pi * (0.03 + slope * time)
        return ReferenceSample(
            self.amplitude * np.sin(p),
            self.amplitude * w * np.cos(p),
            self.amplitude * (2 * np.pi * slope * np.cos(p) - w * w * np.sin(p)),
        )


class WaypointReference(_ReferenceBase):
    def __init__(self, amplitude, duration, seed):
        self.duration = duration
        self.knots = np.linspace(0, duration, 6)
        self.values = np.random.default_rng(seed).uniform(-amplitude, amplitude, 6)
        self.values[0] = 0.0

    def sample(self, time):
        if time <= 0:
            return ReferenceSample(float(self.values[0]), 0.0, 0.0)
        if time >= self.duration:
            return ReferenceSample(float(self.values[-1]), 0.0, 0.0)
        i = min(int(np.searchsorted(self.knots, time) - 1), 4)
        dt = self.knots[i + 1] - self.knots[i]
        z = (time - self.knots[i]) / dt
        b = 10 * z**3 - 15 * z**4 + 6 * z**5
        d = self.values[i + 1] - self.values[i]
        return ReferenceSample(
            float(self.values[i] + d * b),
            float(d * (30 * z * z - 60 * z**3 + 30 * z**4) / dt),
            float(d * (60 * z - 180 * z * z + 120 * z**3) / dt**2),
        )
'''

# ----- Original embedded file: course-project/rl_tracking/tip_experiment.py -----
_EMBEDDED_FILES['course-project/rl_tracking/tip_experiment.py'] = r'''"""Simulation-only 3D tip tracking with train/validation/test separation."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soft_robotic_arm as soft_arm_package
from course_project.experiment import (
    SimulationExperimentConfig,
    build_tracking_environment,
)
from course_project.references import (
    ComplexWaveformReference,
    ConstantReference,
    QuinticReference,
    SineReference,
    SmoothMultiSineReference,
)

from soft_robotic_arm import RobotCalibration, SoftArmSim, make_calibrated_sim

from .reference_signals import ChirpReference, RampedReference, WaypointReference
from .tip_policy import INITIAL_PARAMETERS, LOWER, PREVIEW_OFFSETS, UPPER, TipPolicy

NEUTRAL = np.array([4.5, 1.8, 4.5])
AXIS_LIMITS_M = np.array([0.0015, 0.0025, 0.0006])


@dataclass(frozen=True)
class TipCase:
    name: str
    family: str
    reference_seed: int
    domain_seed: int
    frequency_hz: float = 0.08
    duration_s: float = 24.0
    randomized: bool = False
    amplitude_scale: float = 1.0
    ramp_s: float = 0.0


class VectorReference:
    def __init__(self, case):
        self.case = case
        rng = np.random.default_rng(case.reference_seed)
        self.components = []
        a = AXIS_LIMITS_M * case.amplitude_scale
        for i in range(3):
            seed = case.reference_seed * 10 + i
            f = case.frequency_hz
            phase = float(rng.uniform(-np.pi, np.pi))
            if case.family == "sine":
                r = SineReference(a[i], f * (0.8 + 0.2 * i), phase_rad=phase)
            elif case.family == "multisine":
                r = SmoothMultiSineReference.from_seed(
                    a[i] * rng.dirichlet([3.0, 3.0, 3.0]),
                    f * np.array([0.55, 1.0, 1.7]),
                    seed=seed,
                )
            elif case.family == "constant":
                r = ConstantReference(float(a[i] * rng.choice([-1.0, 1.0])))
            elif case.family == "complex":
                r = ComplexWaveformReference(a[i], f, case.duration_s, seed)
            elif case.family == "chirp":
                r = ChirpReference(a[i], case.duration_s, seed)
            elif case.family == "waypoints":
                r = WaypointReference(a[i], case.duration_s, seed)
            elif case.family == "quintic":
                r = QuinticReference(
                    0.0,
                    a[i] * (-1 if (seed + case.reference_seed) % 2 else 1),
                    0.35 * case.duration_s,
                    0.1 * case.duration_s,
                )
            elif case.family == "ellipse":
                r = SineReference(
                    a[i] if i < 2 else 0.5 * a[i],
                    f if i < 2 else 0.5 * f,
                    phase_rad=np.pi / 2 if i == 0 else 0.0,
                )
            else:
                raise ValueError(case.family)
            self.components.append(
                RampedReference(r, case.ramp_s) if case.ramp_s else r
            )

    def sample(self, t):
        s = [r.sample(float(t)) for r in self.components]
        return tuple(
            np.array([getattr(x, k) for x in s])
            for k in ["position", "velocity", "acceleration"]
        )

    def preview(self, t):
        s = [self.sample(t + offset) for offset in PREVIEW_OFFSETS]
        return tuple(np.stack([x[i] for x in s]) for i in range(3))


def identify_jacobian():
    sim = make_calibrated_sim(seed=2, sensor_noise_psi=0.0)
    columns = []
    for i in range(3):
        tips = []
        for sign in [-1, 1]:
            sim.reset()
            for _ in range(1000):
                sim.step(NEUTRAL)
            u = NEUTRAL.copy()
            u[i] += 0.5 * sign
            for _ in range(1000):
                tip = sim.step(u)["tip_pos"].copy()
            tips.append(tip)
        columns.append(tips[1] - tips[0])
    sim.close()
    return np.stack(columns, axis=1)


def make_environment(case):
    cal = RobotCalibration.load()
    cfg = cal.make_arm_config()
    rng = np.random.default_rng(case.domain_seed)
    domain = {
        "mass_scale": 1.0,
        "stiffness_scale": 1.0,
        "pneumatic_scale": 1.0,
        "precharge_psi": 2.0,
        "pressure_noise_psi": 0.002,
    }
    if case.randomized:
        domain = {
            "mass_scale": float(rng.uniform(0.9, 1.1)),
            "stiffness_scale": float(rng.uniform(0.9, 1.1)),
            "pneumatic_scale": float(rng.uniform(0.85, 1.15)),
            "precharge_psi": float(rng.uniform(1.8, 2.2)),
            "pressure_noise_psi": float(rng.uniform(0.001, 0.004)),
        }
    cfg.mass *= domain["mass_scale"]
    cfg.tip_mass *= domain["mass_scale"]
    cfg.base_stiffness *= domain["stiffness_scale"]
    cfg.tau_pneumatic *= domain["pneumatic_scale"]
    kwargs = cal.simulator_kwargs("parallel", domain["precharge_psi"])
    kwargs["actuator_delay_s"] *= domain["pneumatic_scale"]
    kwargs["sensor_noise_psi"] = domain["pressure_noise_psi"]
    sim = SoftArmSim(
        cfg=cfg,
        control_hz=100.0,
        seed=case.domain_seed,
        reservoir_column=0,
        reservoir_pressure_psi=domain["precharge_psi"],
        **kwargs,
    )
    sim.uses_robot_calibration = True
    sim.set_pre_inflation(domain["precharge_psi"])
    env = build_tracking_environment(
        SimulationExperimentConfig(
            seed=case.domain_seed, settle_time_s=5.0, episode_duration_s=case.duration_s
        ),
        simulator=sim,
    )
    # The scalar bend reference is irrelevant to Cartesian scoring. The same
    # independent angle/pressure protection still guards every resulting state.
    env.reference_signal = ConstantReference(0.0)
    return env, domain


class CartesianPID:
    def __init__(self, jacobian, gains):
        self.inverse = np.linalg.inv(jacobian)
        self.kp, self.ki, self.kd = gains
        self.integral = np.zeros(3)

    def compute(self, pos, vel, reference, dt):
        error = reference[0] - pos
        self.integral = np.clip(self.integral + error * dt, -0.006, 0.006)
        return NEUTRAL + self.inverse @ (
            self.kp * error + self.ki * self.integral + self.kd * (reference[1] - vel)
        )


def run_case(
    case, parameters, jacobian, kind="learned", retain=False, pid_gains=(1.0, 0.2, 0.1)
):
    env, domain = make_environment(case)
    obs = env.reset()
    home = obs.plant.tip_position.copy()
    reference = VectorReference(case)
    policy = TipPolicy(np.asarray(parameters), jacobian, NEUTRAL)
    baseline = CartesianPID(jacobian, pid_gains)
    rows = []
    count = round(case.duration_s / env.dt)
    violations = 0
    lo, hi = env.plant.pressure_bounds
    started = time.perf_counter()
    for _ in range(count):
        now = reference.sample(obs.time)
        pos = obs.plant.tip_position - home
        vel = obs.plant.tip_velocity
        previous = obs.previous_action.copy()
        if kind == "neutral":
            command = NEUTRAL
        elif kind == "pid":
            command = baseline.compute(pos, vel, now, env.dt)
        else:
            preview = reference.preview(obs.time)
            command = policy.compute(
                position_offset_m=pos,
                velocity_m_s=vel,
                reference_now_m=now[0],
                preview_positions_m=preview[0],
                preview_velocities_m_s=preview[1],
                preview_accelerations_m_s2=preview[2],
                previous_applied_psi=previous,
                dt=env.dt,
            )
        result = env.step(command)
        obs = result.observation
        target = reference.sample(obs.time)[0]
        actual = obs.plant.tip_position - home
        applied = result.info["applied_action"]
        delta = applied - previous
        violations += int(
            np.any(applied < lo - 1e-8)
            or np.any(applied > hi + 1e-8)
            or np.any(delta > 0.06 + 1e-8)
            or np.any(delta < -0.08 - 1e-8)
        )
        measured = env._measured_action_pressures(obs.plant)
        rows.append(
            [
                obs.time,
                *(target * 1000),
                *(actual * 1000),
                *applied,
                *measured,
                float(result.info["faulted"]),
                np.sum(delta**2),
                np.rad2deg(obs.bend_angle),
                np.rad2deg(obs.out_of_plane_angle),
            ]
        )
        if result.terminated:
            break
    env.close()
    trace = np.asarray(rows)
    error = trace[:, 1:4] - trace[:, 4:7]
    squared = np.sum(error**2, axis=1)
    steady = trace[:, 0] >= 3.0
    cost = float(
        np.sum(squared) / count
        + 0.002 * np.sum(trace[:, 14]) / count
        + 1000.0 * (count - len(rows)) / count
        + 1000.0 * env.fault_count
    )
    metrics = {
        "case": asdict(case),
        "controller": kind,
        "domain": domain,
        "home_m": home.tolist(),
        "rmse_mm": float(np.sqrt(np.mean(squared))),
        "steady_rmse_mm": float(np.sqrt(np.mean(squared[steady])))
        if np.any(steady)
        else None,
        "mean_error_mm": float(np.mean(np.sqrt(squared))),
        "p95_error_mm": float(np.percentile(np.sqrt(squared), 95)),
        "max_error_mm": float(np.sqrt(np.max(squared))),
        "axis_rmse_mm": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "max_oop_deg": float(np.max(np.abs(trace[:, 16]))),
        "faults": env.fault_count,
        "completed": len(rows) == count,
        "samples": len(rows),
        "expected_samples": count,
        "command_slew_violations": violations,
        "max_measured_pressure_psi": float(np.max(trace[:, 10:13])),
        "cost": cost,
        "wall_s": time.perf_counter() - started,
    }
    return (metrics, trace) if retain else metrics


def _candidate(job):
    parameters, cases, jacobian = job
    rs = [run_case(c, parameters, jacobian) for c in cases]
    return float(np.mean([r["cost"] for r in rs])), rs


def training_cases(seed):
    rng = np.random.default_rng(seed)
    return [
        TipCase(
            f"train-{seed}-{i}",
            ["sine", "multisine", "constant"][i % 3],
            seed * 100 + i,
            seed * 100 + i + 50,
            float(rng.uniform(0.03, 0.12)),
            20.0,
            True,
            float(rng.uniform(0.5, 1.0)),
            2.0 if i % 3 != 1 else 0.0,
        )
        for i in range(6)
    ]


def validation_cases():
    return [
        TipCase(
            f"validation-{i}",
            ["sine", "multisine", "constant"][i % 3],
            50000 + i,
            51000 + i,
            [0.05, 0.10, 0.12][i % 3],
            24.0,
            i >= 3,
            1.0,
            2.0 if i % 3 == 2 else 0.0,
        )
        for i in range(6)
    ]


def source_snapshot(output):
    root = Path(__file__).resolve().parents[1]
    simulator_root = Path(soft_arm_package.__file__).resolve().parent
    paths = list(simulator_root.glob("*.py")) + list(
        (simulator_root / "data").glob("*.json")
    )
    paths += list((root / "src/course_project").rglob("*.py"))
    paths += list((root / "rl_tracking").glob("*.py"))
    manifest = {}
    for p in paths:
        if p.is_relative_to(root):
            rel = p.relative_to(root)
        else:
            rel = Path("dependencies/soft_robotic_arm") / p.relative_to(simulator_root)
        manifest[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
        dest = output / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    (output / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def train(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    source_hash = source_snapshot(output)
    jacobian = identify_jacobian()
    rng = np.random.default_rng(args.seed)
    mean = INITIAL_PARAMETERS.copy()
    std = np.array([0.12, 0.12, 0.12, 0.25, 0.10, 0.15, 0.04, 0.05, 0.15])
    history = []
    best = mean.copy()
    best_cost = _candidate((best, validation_cases(), jacobian))[0]
    steps = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for generation in range(args.generations):
            cases = training_cases(1000 + args.seed * 100 + generation)
            population = np.clip(
                rng.normal(mean, std, (args.population, 9)), LOWER, UPPER
            )
            population[0] = mean
            population[1] = best
            evaluated = list(
                pool.map(_candidate, [(p, cases, jacobian) for p in population])
            )
            costs = np.array([r[0] for r in evaluated])
            idx = np.argsort(costs)[: max(3, args.population // 4)]
            elites = population[idx]
            mean = 0.25 * mean + 0.75 * np.mean(elites, axis=0)
            std = np.maximum(
                0.25 * std + 0.75 * np.std(elites, axis=0),
                np.array(
                    [0.015, 0.015, 0.015, 0.015, 0.008, 0.012, 0.004, 0.006, 0.012]
                ),
            )
            candidates = [population[idx[0]], mean, best]
            valid = list(
                pool.map(
                    _candidate, [(p, validation_cases(), jacobian) for p in candidates]
                )
            )
            winner = int(np.argmin([r[0] for r in valid]))
            if valid[winner][0] < best_cost:
                best, best_cost = candidates[winner].copy(), valid[winner][0]
            steps += sum(r["samples"] for _, rs in evaluated for r in rs)
            metadata = {
                "training_seed": args.seed,
                "generation": generation + 1,
                "training_steps": steps,
                "validation_cost": best_cost,
                "source_manifest_sha256": source_hash,
                "test_used_for_selection": False,
                "training_families": ["sine", "multisine", "constant"],
                "amplitude_axis_limits_mm": (AXIS_LIMITS_M * 1000).tolist(),
                "base_frequency_hz": [0.03, 0.12],
                "domain_randomization": "mass/stiffness ±10%, pneumatic lag/delay ±15%, sealed precharge1.8–2.2psi",
            }
            TipPolicy(best, jacobian, NEUTRAL).save(output / "policy.json", metadata)
            entry = {
                "generation": generation + 1,
                "training_cost": float(np.min(costs)),
                "validation_cost": best_cost,
                "training_steps": steps,
                "best": best.tolist(),
                "mean": mean.tolist(),
                "std": std.tolist(),
            }
            history.append(entry)
            (output / "training.json").write_text(
                json.dumps(
                    {
                        "args": vars(args),
                        "source_hash": source_hash,
                        "initial_parameters": INITIAL_PARAMETERS.tolist(),
                        "jacobian_m_per_psi": jacobian.tolist(),
                        "history": history,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(entry), flush=True)


def test_cases():
    return [
        TipCase(
            f"test-{family}-{j}",
            family,
            80000 + i * 100 + j % 3,
            90000 + i * 100 + j,
            [0.05, 0.09, 0.12][j % 3],
            30.0,
            j >= 3,
        )
        for i, family in enumerate(
            ["sine", "multisine", "complex", "chirp", "waypoints", "quintic", "ellipse"]
        )
        for j in range(6)
    ]


def tune_pid(jacobian):
    choices = [
        (kp, ki, kd)
        for kp in [0.7, 1.5, 2.5]
        for ki in [0.15, 0.5]
        for kd in [0.1, 0.5]
    ]
    best = None
    for gains in choices:
        rs = [
            run_case(c, INITIAL_PARAMETERS, jacobian, "pid", pid_gains=gains)
            for c in validation_cases()
        ]
        cost = float(np.mean([r["cost"] for r in rs]))
        if best is None or cost < best[0]:
            best = (cost, gains)
    return best


def evaluate(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    policy_bytes = Path(args.policy).read_bytes()
    policy = TipPolicy.load(args.policy)
    policy_hash = hashlib.sha256(policy_bytes).hexdigest()
    # This experiment's fixed neutral and integral contract must match the
    # saved controller. Custom-policy deployment uses follow_path instead.
    if (
        not np.array_equal(policy.neutral_psi, NEUTRAL)
        or policy.integral_limit_m_s != 0.006
    ):
        raise ValueError(
            "checkpoint neutral/integral settings do not match this fixed benchmark"
        )
    evaluation_source_hash = source_snapshot(output)
    pid_cost, pid_gains = tune_pid(policy.jacobian_m_per_psi)
    print("PID validation selection", pid_cost, pid_gains, flush=True)
    results = []
    for case in test_cases():
        for kind in ["learned", "initial", "pid", "neutral"]:
            parameters = INITIAL_PARAMETERS if kind == "initial" else policy.parameters
            metrics, trace = run_case(
                case, parameters, policy.jacobian_m_per_psi, kind, True, pid_gains
            )
            results.append(metrics)
            np.savez_compressed(output / f"{case.name}-{kind}.npz", trace=trace)
        print(
            json.dumps(
                {
                    "case": case.name,
                    "rmse_mm": [r["rmse_mm"] for r in results[-4:]],
                    "completed": [r["completed"] for r in results[-4:]],
                }
            ),
            flush=True,
        )
    grouped = {
        k: [r for r in results if r["controller"] == k]
        for k in ["learned", "initial", "pid", "neutral"]
    }
    avg = lambda k: float(np.mean([r["rmse_mm"] for r in grouped[k]]))
    learned = grouped["learned"]
    acceptance = {
        "all_full_horizon": all(r["completed"] for r in learned),
        "no_faults": all(r["faults"] == 0 for r in learned),
        "no_command_or_slew_violations": all(
            r["command_slew_violations"] == 0 for r in learned
        ),
        "every_case_rmse_below_1mm": all(r["rmse_mm"] < 1.0 for r in learned),
        "every_case_steady_rmse_below_1mm": all(
            r["steady_rmse_mm"] is not None and r["steady_rmse_mm"] < 1.0
            for r in learned
        ),
        "mean_rmse_reduction_vs_neutral_at_least_50_percent": avg("learned")
        < 0.5 * avg("neutral"),
        "mean_rmse_better_than_pid": avg("learned") < avg("pid"),
    }
    if Path(args.policy).read_bytes() != policy_bytes:
        raise RuntimeError("policy changed during frozen evaluation")
    report = {
        "task": "3D Cartesian tip-position tracking",
        "frozen_policy_sha256": policy_hash,
        "policy": str(Path(args.policy).resolve()),
        "evaluation_source_manifest_sha256": evaluation_source_hash,
        "pid_validation_cost": pid_cost,
        "pid_gains": pid_gains,
        "startup_included": True,
        "steady_from_s": 3.0,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
        "summary": {
            **{k + "_mean_rmse_mm": avg(k) for k in grouped},
            "learned_worst_rmse_mm": max(r["rmse_mm"] for r in learned),
            "learned_worst_max_error_mm": max(r["max_error_mm"] for r in learned),
            "learned_worst_steady_rmse_mm": max(r["steady_rmse_mm"] for r in learned),
        },
        "results": results,
        "trace_columns": [
            "time_s",
            "ref_x_mm",
            "ref_y_mm",
            "ref_z_mm",
            "tip_x_mm",
            "tip_y_mm",
            "tip_z_mm",
            "cmd_s2_psi",
            "cmd_s3_psi",
            "cmd_s4_psi",
            "measured_s2_psi",
            "measured_s3_psi",
            "measured_s4_psi",
            "faulted",
            "command_delta_squared",
            "bend_deg",
            "out_of_plane_deg",
        ],
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "acceptance": acceptance,
                "passed": report["passed"],
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--output", default="runs/cartesian-training")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("evaluate")
    p.add_argument("--policy", required=True)
    p.add_argument("--output", default="runs/cartesian-held-out")
    args = parser.parse_args()
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
'''

# ----- Original embedded file: course-project/rl_tracking/tip_policy.py -----
_EMBEDDED_FILES['course-project/rl_tracking/tip_policy.py'] = r'''"""A Cartesian preview policy, trained with complete-episode policy search."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PREVIEW_OFFSETS = np.array([0.05, 0.2, 0.5, 0.8, 1.2])
PARAMETER_NAMES = (
    "gain_x",
    "gain_y",
    "gain_z",
    "velocity_seconds",
    "acceleration_seconds_squared",
    "feedback_gain",
    "integral_gain_per_second",
    "damping_seconds",
    "preview_horizon_seconds",
)
LOWER = np.array([0.5, 0.5, 0.5, 0.0, -0.3, 0.0, 0.0, 0.0, 0.5])
UPPER = np.array([1.5, 1.5, 1.5, 1.8, 0.8, 2.0, 0.5, 0.6, 1.2])
INITIAL_PARAMETERS = np.array([1.0, 1.0, 1.0, 0.9, 0.12, 0.3, 0.05, 0.05, 0.6])

    
@dataclass
class TipPolicy:
    parameters: np.ndarray
    jacobian_m_per_psi: np.ndarray
    neutral_psi: np.ndarray
    integral_limit_m_s: float = 0.006

    def __post_init__(self):
        self.parameters = np.asarray(self.parameters, dtype=float).copy()
        self.jacobian_m_per_psi = np.asarray(self.jacobian_m_per_psi, dtype=float).copy()
        self.neutral_psi = np.asarray(self.neutral_psi, dtype=float).copy()
        if self.parameters.shape != (9,) or not np.all(np.isfinite(self.parameters)):
            raise ValueError("nine finite policy parameters required")
        if np.any(self.parameters < LOWER) or np.any(self.parameters > UPPER):
            raise ValueError("policy parameters outside their contract")
        if (
            self.jacobian_m_per_psi.ndim != 2
            or self.jacobian_m_per_psi.shape[0] != 3
            or self.jacobian_m_per_psi.shape[1] < 3
        ) or not np.all(np.isfinite(self.jacobian_m_per_psi)):
            raise ValueError("finite 3 by N allocation Jacobian required with N >= 3")
        if np.linalg.cond(self.jacobian_m_per_psi) > 100.0:
            raise ValueError("allocation Jacobian is ill-conditioned")
        self.action_size = self.jacobian_m_per_psi.shape[1]
        if self.neutral_psi.shape != (self.action_size,) or not np.all(
            np.isfinite(self.neutral_psi)
        ):
            raise ValueError("one finite neutral pressure per actuator required")
        if not np.isfinite(self.integral_limit_m_s) or self.integral_limit_m_s <= 0:
            raise ValueError("positive finite integral limit required")
        # Preserve the existing square-controller calculation exactly. For
        # redundant actuation use the minimum-norm pressure allocation.
        self.inverse = (
            np.linalg.inv(self.jacobian_m_per_psi)
            if self.action_size == 3
            else np.linalg.pinv(self.jacobian_m_per_psi)
        )
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.previous_effort = None

    def compute(
        self,
        *,
        position_offset_m,
        velocity_m_s,
        reference_now_m,
        preview_positions_m,
        preview_velocities_m_s,
        preview_accelerations_m_s2,
        previous_applied_psi,
        dt,
    ):
        """Only measured tip state, applied commands, and exposed preview.

        Offsets are relative to the measured settled tip position at reset.
        No reference identity, absolute time, physics state, or randomized
        plant parameters enter the learned policy.
        """
        arrays = [
            np.asarray(a, dtype=float)
            for a in [
                position_offset_m,
                velocity_m_s,
                reference_now_m,
                previous_applied_psi,
            ]
        ]
        previews = [
            np.asarray(a, dtype=float)
            for a in [
                preview_positions_m,
                preview_velocities_m_s,
                preview_accelerations_m_s2,
            ]
        ]
        if any(a.shape != (3,) or not np.all(np.isfinite(a)) for a in arrays[:3]):
            raise ValueError("finite 3-vector state inputs required")
        if arrays[3].shape != (self.action_size,) or not np.all(np.isfinite(arrays[3])):
            raise ValueError("one finite previous applied pressure per actuator required")
        if any(a.shape != (5, 3) or not np.all(np.isfinite(a)) for a in previews):
            raise ValueError("five finite Cartesian preview samples required")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        pos, vel, now, applied = arrays
        gx, gy, gz, fv, fa, kp, ki, kd, horizon = self.parameters
        future = [
            np.array([np.interp(horizon, PREVIEW_OFFSETS, p[:, i]) for i in range(3)])
            for p in previews
        ]
        error = now - pos
        integrate = np.ones(3, dtype=bool)
        if self.previous_effort is not None:
            achieved = self.jacobian_m_per_psi @ (applied - self.neutral_psi)
            integrate = (self.previous_effort - achieved) * error <= 1e-12
        self.integral = np.clip(
            self.integral + np.where(integrate, error * dt, 0.0),
            -self.integral_limit_m_s,
            self.integral_limit_m_s,
        )
        effort = (
            np.array([gx, gy, gz]) * future[0]
            + fv * future[1]
            + fa * future[2]
            + kp * error
            + ki * self.integral
            - kd * vel
        )
        self.previous_effort = effort.copy()
        return self.neutral_psi + self.inverse @ effort

    def save(self, path, metadata):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "algorithm": "cartesian_cross_entropy_episode_policy_search",
                    "parameter_names": PARAMETER_NAMES,
                    "parameters": self.parameters.tolist(),
                    "jacobian_m_per_psi": self.jacobian_m_per_psi.tolist(),
                    "neutral_psi": self.neutral_psi.tolist(),
                    "integral_limit_m_s": self.integral_limit_m_s,
                    "preview_offsets_s": PREVIEW_OFFSETS.tolist(),
                    "metadata": metadata,
                },
                indent=2,
            )
            + "\n"
        )
        return target

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text())
        if (
            state.get("schema_version") != 1
            or state.get("algorithm") != "cartesian_cross_entropy_episode_policy_search"
            or state.get("parameter_names") != list(PARAMETER_NAMES)
            or state.get("preview_offsets_s") != PREVIEW_OFFSETS.tolist()
        ):
            raise ValueError("incompatible Cartesian policy contract")
        return cls(
            state["parameters"],
            state["jacobian_m_per_psi"],
            state["neutral_psi"],
            state["integral_limit_m_s"],
        )
'''

# ----- Original embedded file: course-project/rl_tracking/policies/tip-cem-seed7-training.json -----
_EMBEDDED_FILES['course-project/rl_tracking/policies/tip-cem-seed7-training.json'] = r'''{
  "args": {
    "command": "train",
    "output": "runs/cartesian-training",
    "seed": 7,
    "generations": 10,
    "population": 16,
    "workers": 4
  },
  "source_hash": "b677d007fb8e99f79395013d837ceff775a5283cb2b36a89a1a9fafe693cfe91",
  "initial_parameters": [
    1.0,
    1.0,
    1.0,
    0.9,
    0.12,
    0.3,
    0.05,
    0.05,
    0.6
  ],
  "jacobian_m_per_psi": [
    [
      1.593938976309395e-07,
      -0.0019832529004105985,
      1.639887478705436e-07
    ],
    [
      0.0020247342509944295,
      -1.653578345897546e-08,
      -0.002105266444176662
    ],
    [
      -0.0005503707846991057,
      -0.0005394760039503232,
      -0.00057021988648151
    ]
  ],
  "history": [
    {
      "generation": 1,
      "training_cost": 0.02423258647498309,
      "validation_cost": 0.08638291926127604,
      "training_steps": 192000,
      "best": [
        1.0,
        1.0,
        1.0,
        0.9,
        0.12,
        0.3,
        0.05,
        0.05,
        0.6
      ],
      "mean": [
        0.9827458693003654,
        1.0057442981863414,
        1.0255655019745082,
        0.923068109653361,
        0.09297598943675148,
        0.28930976168985445,
        0.04479667532380742,
        0.07521553603105983,
        0.6063299126286082
      ],
      "std": [
        0.047984990422753934,
        0.04542450082836206,
        0.08075052925526183,
        0.12564418222753712,
        0.05914131079081459,
        0.055275572526881825,
        0.015593019870578128,
        0.03815690622818481,
        0.08096442058164159
      ]
    },
    {
      "generation": 2,
      "training_cost": 0.02424557995449574,
      "validation_cost": 0.08580818337880773,
      "training_steps": 384000,
      "best": [
        1.0009767932873768,
        0.9963543457523386,
        1.0119107509635783,
        0.8445301877707192,
        0.08039334806709189,
        0.30008944827430684,
        0.04519857211459245,
        0.06602824320970238,
        0.6076986632728362
      ],
      "mean": [
        1.0009767932873768,
        0.9963543457523386,
        1.0119107509635783,
        0.8445301877707192,
        0.08039334806709189,
        0.30008944827430684,
        0.04519857211459245,
        0.06602824320970238,
        0.6076986632728362
      ],
      "std": [
        0.018322511329515796,
        0.030680742171075505,
        0.03926470138813214,
        0.06695532911784355,
        0.049237550056439115,
        0.0435478357009646,
        0.012518597185706755,
        0.029011252078226232,
        0.03158496982040724
      ]
    },
    {
      "generation": 3,
      "training_cost": 0.017966761214674377,
      "validation_cost": 0.08580818337880773,
      "training_steps": 576000,
      "best": [
        1.0009767932873768,
        0.9963543457523386,
        1.0119107509635783,
        0.8445301877707192,
        0.08039334806709189,
        0.30008944827430684,
        0.04519857211459245,
        0.06602824320970238,
        0.6076986632728362
      ],
      "mean": [
        1.0051437527429163,
        0.9958803947860841,
        0.9967727880676577,
        0.8259450380790581,
        0.07350993971687433,
        0.3124230019100745,
        0.04957662275505244,
        0.0659721494367965,
        0.6017744354392596
      ],
      "std": [
        0.015,
        0.015,
        0.030571628799570556,
        0.03947534213094356,
        0.022854566524348672,
        0.023520037191379434,
        0.01295635753877281,
        0.01067019465137133,
        0.015443335384693582
      ]
    },
    {
      "generation": 4,
      "training_cost": 0.015062686718606342,
      "validation_cost": 0.08530559975015785,
      "training_steps": 768000,
      "best": [
        1.004149644462432,
        0.9953002940930575,
        1.0362273716301937,
        0.8996349798568957,
        0.07037911488807587,
        0.29439945743844226,
        0.04873469104822551,
        0.059488712155517175,
        0.5903087810217524
      ],
      "mean": [
        1.000789419790567,
        0.9965230883314082,
        1.0078298470627092,
        0.842198822498349,
        0.07233145490582035,
        0.3091668687924082,
        0.0445540307762725,
        0.06568823379382938,
        0.6014391634112897
      ],
      "std": [
        0.015,
        0.015,
        0.019113240916431632,
        0.03337206710128593,
        0.010276721757316178,
        0.014835660505653393,
        0.009794956680242651,
        0.006,
        0.012
      ]
    },
    {
      "generation": 5,
      "training_cost": 0.022709780007588953,
      "validation_cost": 0.08530559975015785,
      "training_steps": 960000,
      "best": [
        1.004149644462432,
        0.9953002940930575,
        1.0362273716301937,
        0.8996349798568957,
        0.07037911488807587,
        0.29439945743844226,
        0.04873469104822551,
        0.059488712155517175,
        0.5903087810217524
      ],
      "mean": [
        1.0011564258057064,
        0.9946224624370954,
        1.0180844149601758,
        0.8119199347560793,
        0.0712198412378165,
        0.3188914610280684,
        0.046463522721686246,
        0.06968608847713958,
        0.5989471237889965
      ],
      "std": [
        0.016531039309140745,
        0.015,
        0.015,
        0.031039651210326688,
        0.012531157696607115,
        0.012,
        0.006559704025342568,
        0.006,
        0.013442647315468969
      ]
    },
    {
      "generation": 6,
      "training_cost": 0.025473841503007345,
      "validation_cost": 0.08530559975015785,
      "training_steps": 1152000,
      "best": [
        1.004149644462432,
        0.9953002940930575,
        1.0362273716301937,
        0.8996349798568957,
        0.07037911488807587,
        0.29439945743844226,
        0.04873469104822551,
        0.059488712155517175,
        0.5903087810217524
      ],
      "mean": [
        1.0049010034105337,
        0.9997724613864167,
        1.020778423546439,
        0.8465469439586928,
        0.06814575496381109,
        0.3169126326265078,
        0.04983050157170046,
        0.07075479546219518,
        0.5921776474320799
      ],
      "std": [
        0.015,
        0.015,
        0.015,
        0.02734121948422466,
        0.008,
        0.013584223950792899,
        0.007073665173112758,
        0.006836893410703338,
        0.012
      ]
    },
    {
      "generation": 7,
      "training_cost": 0.04221790248492314,
      "validation_cost": 0.08530559975015785,
      "training_steps": 1344000,
      "best": [
        1.004149644462432,
        0.9953002940930575,
        1.0362273716301937,
        0.8996349798568957,
        0.07037911488807587,
        0.29439945743844226,
        0.04873469104822551,
        0.059488712155517175,
        0.5903087810217524
      ],
      "mean": [
        0.9983596928535889,
        1.0033408005076834,
        1.0276994762257843,
        0.8372434188022606,
        0.07142493262879046,
        0.32136971327052233,
        0.049913312955532085,
        0.07267358669429524,
        0.5882305117153585
      ],
      "std": [
        0.015,
        0.015,
        0.015,
        0.015,
        0.008,
        0.012,
        0.007529350152271894,
        0.006,
        0.012
      ]
    },
    {
      "generation": 8,
      "training_cost": 0.03360702398935571,
      "validation_cost": 0.08530559975015785,
      "training_steps": 1536000,
      "best": [
        1.004149644462432,
        0.9953002940930575,
        1.0362273716301937,
        0.8996349798568957,
        0.07037911488807587,
        0.29439945743844226,
        0.04873469104822551,
        0.059488712155517175,
        0.5903087810217524
      ],
      "mean": [
        0.9965357761126942,
        1.0112349578794149,
        1.0297540849831415,
        0.8390619485419697,
        0.06906288507627542,
        0.32082336061356,
        0.04962842884747891,
        0.07648493918288207,
        0.5863072366343184
      ],
      "std": [
        0.015,
        0.015,
        0.018750386380462027,
        0.015,
        0.008,
        0.012,
        0.0049573952068575275,
        0.007247456990084087,
        0.01513053067739352
      ]
    },
    {
      "generation": 9,
      "training_cost": 0.019688464376107943,
      "validation_cost": 0.08530559975015785,
      "training_steps": 1728000,
      "best": [
        1.004149644462432,
        0.9953002940930575,
        1.0362273716301937,
        0.8996349798568957,
        0.07037911488807587,
        0.29439945743844226,
        0.04873469104822551,
        0.059488712155517175,
        0.5903087810217524
      ],
      "mean": [
        0.9957552354984487,
        1.0050646526713827,
        1.0310776870672678,
        0.8561228632923785,
        0.06783025210045565,
        0.31520974734798946,
        0.05069157305250835,
        0.07402895756220587,
        0.585076439461094
      ],
      "std": [
        0.015,
        0.015,
        0.015,
        0.020937997938555393,
        0.008,
        0.013496637160499255,
        0.006729550166448003,
        0.00857938998006394,
        0.015418744230751832
      ]
    },
    {
      "generation": 10,
      "training_cost": 0.015367621023518676,
      "validation_cost": 0.08530559975015785,
      "training_steps": 1920000,
      "best": [
        1.004149644462432,
        0.9953002940930575,
        1.0362273716301937,
        0.8996349798568957,
        0.07037911488807587,
        0.29439945743844226,
        0.04873469104822551,
        0.059488712155517175,
        0.5903087810217524
      ],
      "mean": [
        0.9944456627730672,
        1.0150006406379575,
        1.027933552563411,
        0.8427220405920227,
        0.0618702367328521,
        0.31589126158077907,
        0.05292555807921415,
        0.07036384149524022,
        0.5795136835006567
      ],
      "std": [
        0.015,
        0.015,
        0.015,
        0.02374132823897896,
        0.008,
        0.012,
        0.008525040630407531,
        0.006,
        0.012403241615590518
      ]
    }
  ]
}
'''

# ----- Original embedded file: course-project/rl_tracking/policies/tip-cem-seed7.json -----
_EMBEDDED_FILES['course-project/rl_tracking/policies/tip-cem-seed7.json'] = r'''{
  "schema_version": 1,
  "algorithm": "cartesian_cross_entropy_episode_policy_search",
  "parameter_names": [
    "gain_x",
    "gain_y",
    "gain_z",
    "velocity_seconds",
    "acceleration_seconds_squared",
    "feedback_gain",
    "integral_gain_per_second",
    "damping_seconds",
    "preview_horizon_seconds"
  ],
  "parameters": [
    1.004149644462432,
    0.9953002940930575,
    1.0362273716301937,
    0.8996349798568957,
    0.07037911488807587,
    0.29439945743844226,
    0.04873469104822551,
    0.059488712155517175,
    0.5903087810217524
  ],
  "jacobian_m_per_psi": [
    [
      1.593938976309395e-07,
      -0.0019832529004105985,
      1.639887478705436e-07
    ],
    [
      0.0020247342509944295,
      -1.653578345897546e-08,
      -0.002105266444176662
    ],
    [
      -0.0005503707846991057,
      -0.0005394760039503232,
      -0.00057021988648151
    ]
  ],
  "neutral_psi": [
    4.5,
    1.8,
    4.5
  ],
  "integral_limit_m_s": 0.006,
  "preview_offsets_s": [
    0.05,
    0.2,
    0.5,
    0.8,
    1.2
  ],
  "metadata": {
    "training_seed": 7,
    "generation": 10,
    "training_steps": 1920000,
    "validation_cost": 0.08530559975015785,
    "source_manifest_sha256": "b677d007fb8e99f79395013d837ceff775a5283cb2b36a89a1a9fafe693cfe91",
    "test_used_for_selection": false,
    "training_families": [
      "sine",
      "multisine",
      "constant"
    ],
    "amplitude_axis_limits_mm": [
      1.5,
      2.5,
      0.6
    ],
    "base_frequency_hz": [
      0.03,
      0.12
    ],
    "domain_randomization": "mass/stiffness \u00b110%, pneumatic lag/delay \u00b115%, sealed precharge1.8\u20132.2psi"
  }
}
'''

# ----- Original embedded file: course-project/rl_tracking/policies/tip-four-cem-seed7-training.json -----
_EMBEDDED_FILES['course-project/rl_tracking/policies/tip-four-cem-seed7-training.json'] = r'''{
  "args": {
    "command": "train",
    "output": "runs/cartesian-four-training",
    "seed": 7,
    "generations": 10,
    "population": 16,
    "workers": 4
  },
  "source_hash": "c92b19306944d5a1936c2de21ce149049d618151f9734e770d33a693020dadad",
  "initial_parameters": [
    1.0,
    1.0,
    1.0,
    0.1,
    0.02,
    0.3,
    0.05,
    0.05,
    0.5
  ],
  "jacobian_m_per_psi": [
    [
      0.0018102327726200842,
      -2.3670530411734087e-22,
      -0.0018102327726200842,
      -3.3277144396071424e-19
    ],
    [
      2.8469114655033834e-22,
      0.0018102327726200844,
      2.8469114655072353e-22,
      -0.0018102327726200842
    ],
    [
      -0.000491600812501436,
      -0.0004916008125014915,
      -0.000491600812501436,
      -0.0004916008125014915
    ]
  ],
  "history": [
    {
      "generation": 1,
      "training_steps": 192000,
      "training_cost": 0.012315734030858913,
      "validation_cost": 0.04414070870134165,
      "best": [
        0.978831272091309,
        0.975288360369614,
        1.0842955546144653,
        0.1935833746661017,
        -0.0626940665658951,
        0.2881228022076237,
        0.051411473946458966,
        0.0,
        0.5311806920809236
      ],
      "mean": [
        0.9886548234861905,
        1.0183383946067361,
        1.0054410165622212,
        0.14639780465296037,
        -0.012297138038445572,
        0.31385661283666944,
        0.03756279219265292,
        0.05480757336001861,
        0.5205408710759494
      ],
      "std": [
        0.041055887549655334,
        0.06009915046872237,
        0.06511532636864968,
        0.11057272069167005,
        0.052180573440995165,
        0.06758476482647267,
        0.0255380336962645,
        0.041633771964267575,
        0.05405214211677703
      ]
    },
    {
      "generation": 2,
      "training_steps": 384000,
      "training_cost": 0.01218906361272184,
      "validation_cost": 0.04414070870134165,
      "best": [
        0.978831272091309,
        0.975288360369614,
        1.0842955546144653,
        0.1935833746661017,
        -0.0626940665658951,
        0.2881228022076237,
        0.051411473946458966,
        0.0,
        0.5311806920809236
      ],
      "mean": [
        0.9869079930682145,
        0.9930013996468401,
        1.0421985929998099,
        0.17949343034979812,
        -0.04955481137700489,
        0.3250965423152735,
        0.036531006191196994,
        0.02393494893362458,
        0.5367179215840727
      ],
      "std": [
        0.015,
        0.03861188284409858,
        0.06898135421266369,
        0.08250905713858339,
        0.04333378278130894,
        0.05643964329544521,
        0.02212397951451043,
        0.02813261519589351,
        0.04179362734352157
      ]
    },
    {
      "generation": 3,
      "training_steps": 576000,
      "training_cost": 0.009273112933505823,
      "validation_cost": 0.04170407132948701,
      "best": [
        0.985391778735319,
        1.005340777995357,
        1.0550928463493534,
        0.1863164077342394,
        -0.06330724517818483,
        0.31910774446204027,
        0.032304878835514056,
        0.01604909005550728,
        0.5417188927897099
      ],
      "mean": [
        0.985391778735319,
        1.005340777995357,
        1.0550928463493534,
        0.1863164077342394,
        -0.06330724517818483,
        0.31910774446204027,
        0.032304878835514056,
        0.01604909005550728,
        0.5417188927897099
      ],
      "std": [
        0.015,
        0.03502220633935337,
        0.03583690860981591,
        0.02595410261811393,
        0.03551430033478818,
        0.030351368545869853,
        0.019710394911466998,
        0.017215806909008622,
        0.02311507952230741
      ]
    },
    {
      "generation": 4,
      "training_steps": 768000,
      "training_cost": 0.008611261573888241,
      "validation_cost": 0.04009208124612002,
      "best": [
        0.9783297049650301,
        1.012053545562082,
        1.0510822810851956,
        0.1971359752916052,
        -0.0696429406227869,
        0.3100158667981142,
        0.026265186976395474,
        0.0062854909121538936,
        0.5472360773544849
      ],
      "mean": [
        0.9783297049650301,
        1.012053545562082,
        1.0510822810851956,
        0.1971359752916052,
        -0.0696429406227869,
        0.3100158667981142,
        0.026265186976395474,
        0.0062854909121538936,
        0.5472360773544849
      ],
      "std": [
        0.018054332070749357,
        0.015,
        0.03294656531508734,
        0.024900303447125002,
        0.025188421602903233,
        0.01989735181034691,
        0.014623793382981832,
        0.006590998532573727,
        0.019107361632996173
      ]
    },
    {
      "generation": 5,
      "training_steps": 960000,
      "training_cost": 0.011311355721939564,
      "validation_cost": 0.03929944009151259,
      "best": [
        0.9898431293415977,
        1.0091419167537021,
        1.0653779837628543,
        0.21412942173691948,
        -0.07823954156749843,
        0.27637975569080325,
        0.03164490860689539,
        0.0013990323468450997,
        0.5409269394157219
      ],
      "mean": [
        0.9815465557627896,
        1.0123569226777105,
        1.0586240652698393,
        0.19780423290766844,
        -0.07144460461329087,
        0.30709005026583935,
        0.03264112372857651,
        0.005172455447715079,
        0.5458797122145334
      ],
      "std": [
        0.015,
        0.015,
        0.016384715986406027,
        0.015,
        0.00899719987671972,
        0.018983779015111824,
        0.012524225022694669,
        0.006,
        0.012
      ]
    },
    {
      "generation": 6,
      "training_steps": 1152000,
      "training_cost": 0.013271442836747152,
      "validation_cost": 0.039238185693688005,
      "best": [
        0.984925568941881,
        1.0134302036725782,
        1.0523620737977595,
        0.2042390402693086,
        -0.07619594283524342,
        0.3028619363767109,
        0.04016351321254395,
        0.006120056617766908,
        0.5483161582952565
      ],
      "mean": [
        0.984925568941881,
        1.0134302036725782,
        1.0523620737977595,
        0.2042390402693086,
        -0.07619594283524342,
        0.3028619363767109,
        0.04016351321254395,
        0.006120056617766908,
        0.5483161582952565
      ],
      "std": [
        0.015,
        0.015,
        0.01589211567593341,
        0.015,
        0.008,
        0.019401781600954706,
        0.012455371559082006,
        0.006,
        0.012
      ]
    },
    {
      "generation": 7,
      "training_steps": 1344000,
      "training_cost": 0.021152085500974773,
      "validation_cost": 0.038379456813042175,
      "best": [
        1.0007549879038726,
        1.0126955637452422,
        1.0747467642746515,
        0.20704754080280027,
        -0.0815773187914529,
        0.3082389534392475,
        0.04933025683639688,
        0.006334638662434073,
        0.5541726176139357
      ],
      "mean": [
        0.9878955345939906,
        1.004946459743658,
        1.0587144615279942,
        0.20636364548370945,
        -0.07770676448960995,
        0.29929394008572946,
        0.04930327925507064,
        0.005436140376304352,
        0.5508565028730259
      ],
      "std": [
        0.015,
        0.015,
        0.015,
        0.015,
        0.008,
        0.012,
        0.004457809799518602,
        0.006,
        0.012
      ]
    },
    {
      "generation": 8,
      "training_steps": 1536000,
      "training_cost": 0.01603382473827144,
      "validation_cost": 0.038068658925095894,
      "best": [
        0.9933844078886575,
        1.0125173391654394,
        1.0640558250243612,
        0.20725128143658184,
        -0.07872539033498299,
        0.2956002654949095,
        0.05268727849602795,
        0.0,
        0.5669451739077325
      ],
      "mean": [
        0.989798503182979,
        1.0128841873473404,
        1.0685005512156387,
        0.20906418131286728,
        -0.08021760391530071,
        0.3009650372823455,
        0.04971127490587834,
        0.003692702736002489,
        0.5544568663859631
      ],
      "std": [
        0.015,
        0.015,
        0.015571757697220821,
        0.015,
        0.008,
        0.012,
        0.004,
        0.006,
        0.012
      ]
    },
    {
      "generation": 9,
      "training_steps": 1728000,
      "training_cost": 0.00934873204475032,
      "validation_cost": 0.038068658925095894,
      "best": [
        0.9933844078886575,
        1.0125173391654394,
        1.0640558250243612,
        0.20725128143658184,
        -0.07872539033498299,
        0.2956002654949095,
        0.05268727849602795,
        0.0,
        0.5669451739077325
      ],
      "mean": [
        0.9882627193854725,
        1.0096328475651437,
        1.0677584019131505,
        0.21442773396492407,
        -0.08141723993452349,
        0.2993000111519653,
        0.051262313245818175,
        0.003605342249806794,
        0.5552272272748597
      ],
      "std": [
        0.015,
        0.015,
        0.015,
        0.015,
        0.008,
        0.012,
        0.005373392139324138,
        0.006,
        0.013297637342685756
      ]
    },
    {
      "generation": 10,
      "training_steps": 1920000,
      "training_cost": 0.007154649765263195,
      "validation_cost": 0.03764057958463577,
      "best": [
        0.9832092640240494,
        1.0232862122169046,
        1.0491334932495855,
        0.2102430230404207,
        -0.09198400681522784,
        0.30070968004590093,
        0.06003446057422524,
        0.0,
        0.5582308908946705
      ],
      "mean": [
        0.9922036137998447,
        1.0193429333489816,
        1.0613307749583853,
        0.21585865828831413,
        -0.08809502146912628,
        0.29893581265503877,
        0.051761397448055906,
        0.0027495091528678445,
        0.55082438673197
      ],
      "std": [
        0.015,
        0.015,
        0.015,
        0.015,
        0.008,
        0.012,
        0.006169895219089841,
        0.006,
        0.012
      ]
    }
  ]
}
'''

# ----- Original embedded file: course-project/rl_tracking/policies/tip-four-cem-seed7.json -----
_EMBEDDED_FILES['course-project/rl_tracking/policies/tip-four-cem-seed7.json'] = r'''{
  "schema_version": 1,
  "algorithm": "cartesian_cross_entropy_episode_policy_search",
  "parameter_names": [
    "gain_x",
    "gain_y",
    "gain_z",
    "velocity_seconds",
    "acceleration_seconds_squared",
    "feedback_gain",
    "integral_gain_per_second",
    "damping_seconds",
    "preview_horizon_seconds"
  ],
  "parameters": [
    0.9832092640240494,
    1.0232862122169046,
    1.0491334932495855,
    0.2102430230404207,
    -0.09198400681522784,
    0.30070968004590093,
    0.06003446057422524,
    0.0,
    0.5582308908946705
  ],
  "jacobian_m_per_psi": [
    [
      0.0018102327726200842,
      -2.3670530411734087e-22,
      -0.0018102327726200842,
      -3.3277144396071424e-19
    ],
    [
      2.8469114655033834e-22,
      0.0018102327726200844,
      2.8469114655072353e-22,
      -0.0018102327726200842
    ],
    [
      -0.000491600812501436,
      -0.0004916008125014915,
      -0.000491600812501436,
      -0.0004916008125014915
    ]
  ],
  "neutral_psi": [
    4.5,
    4.5,
    4.5,
    4.5
  ],
  "integral_limit_m_s": 0.006,
  "preview_offsets_s": [
    0.05,
    0.2,
    0.5,
    0.8,
    1.2
  ],
  "metadata": {
    "action_mode": "segments_four",
    "reservoir_column": null,
    "training_seed": 7,
    "generation": 10,
    "training_steps": 1920000,
    "validation_cost": 0.03764057958463577,
    "source_manifest_sha256": "c92b19306944d5a1936c2de21ce149049d618151f9734e770d33a693020dadad",
    "test_used_for_selection": false,
    "training_families": [
      "sine",
      "multisine",
      "constant"
    ],
    "amplitude_axis_limits_mm": [
      1.5,
      2.5,
      0.6
    ],
    "plant": "coursework four-active model; identity regulators; zero transport delay; pneumatic lag retained",
    "initial_parameters": [
      1.0,
      1.0,
      1.0,
      0.1,
      0.02,
      0.3,
      0.05,
      0.05,
      0.5
    ]
  }
}
'''

# ----- Original embedded file: course-project/rl_tracking/examples/ellipse.csv -----
_EMBEDDED_FILES['course-project/rl_tracking/examples/ellipse.csv'] = r'''time_s,x_mm,y_mm,z_mm
0.00000000,0.00000000,0.00000000,0.00000000
1.00000000,0.30901699,0.04894348,0.06180340
2.00000000,0.58778525,0.19098301,0.11755705
3.00000000,0.80901699,0.41221475,0.16180340
4.00000000,0.95105652,0.69098301,0.19021130
5.00000000,1.00000000,1.00000000,0.20000000
6.00000000,0.95105652,1.30901699,0.19021130
7.00000000,0.80901699,1.58778525,0.16180340
8.00000000,0.58778525,1.80901699,0.11755705
9.00000000,0.30901699,1.95105652,0.06180340
10.00000000,0.00000000,2.00000000,0.00000000
11.00000000,-0.30901699,1.95105652,-0.06180340
12.00000000,-0.58778525,1.80901699,-0.11755705
13.00000000,-0.80901699,1.58778525,-0.16180340
14.00000000,-0.95105652,1.30901699,-0.19021130
15.00000000,-1.00000000,1.00000000,-0.20000000
16.00000000,-0.95105652,0.69098301,-0.19021130
17.00000000,-0.80901699,0.41221475,-0.16180340
18.00000000,-0.58778525,0.19098301,-0.11755705
19.00000000,-0.30901699,0.04894348,-0.06180340
20.00000000,0.00000000,0.00000000,0.00000000
'''


# %% SECTION 7 — Original PPO/history, SAC compatibility, checkpoints and plots
# ----- Original embedded file: course-project/src/course_project/rl/__init__.py -----
_EMBEDDED_FILES['course-project/src/course_project/rl/__init__.py'] = r'''"""PPO and recurrent Soft Actor-Critic tools for the simulated arm controller.

PyTorch remains optional for the base simulator package.  Replay utilities can
be imported without it; neural-network objects report a focused installation
error only when constructed.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .replay import EpisodicSequenceReplay, SequenceBatch
from .train import TrainConfig, TrainingResult, train

_EXPORTS = {
    "RecurrentActor": (".networks", "RecurrentActor"),
    "RecurrentCritic": (".networks", "RecurrentCritic"),
    "require_torch": (".networks", "require_torch"),
    "RecurrentSAC": (".sac", "RecurrentSAC"),
    "RecurrentSACConfig": (".sac", "RecurrentSACConfig"),
    "SACTrainer": (".sac", "SACTrainer"),
    "PPOConfig": (".ppo", "PPOConfig"),
    "PPOPolicyController": (".ppo", "PPOPolicyController"),
    "PPOTrackingEnv": (".ppo", "PPOTrackingEnv"),
    "ObservationHistory": (".ppo", "ObservationHistory"),
    "train_ppo": (".ppo", "train_ppo"),
    "resolve_device": (".devices", "resolve_device"),
}

__all__ = [
    "EpisodicSequenceReplay",
    "ObservationHistory",
    "PPOConfig",
    "PPOPolicyController",
    "PPOTrackingEnv",
    "RecurrentActor",
    "RecurrentCritic",
    "RecurrentSAC",
    "RecurrentSACConfig",
    "SACTrainer",
    "SequenceBatch",
    "TrainConfig",
    "TrainingResult",
    "require_torch",
    "resolve_device",
    "train",
    "train_ppo",
]


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *_EXPORTS))
'''

# ----- Original embedded file: course-project/src/course_project/rl/devices.py -----
_EMBEDDED_FILES['course-project/src/course_project/rl/devices.py'] = r'''"""Select a supported training device without importing optional PyTorch early."""

from __future__ import annotations

import re
from importlib import import_module
from typing import Any


def _load_torch() -> Any:
    try:
        return import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "Training device selection requires PyTorch; use the 'train' extra "
            "and install a PyTorch build appropriate for this machine."
        ) from exc


def _mps_backend(torch: Any) -> Any:
    return getattr(getattr(torch, "backends", None), "mps", None)


def resolve_device(requested: str = "auto") -> str:
    """Resolve ``auto`` to CUDA, then Metal (MPS), then CPU.

    Explicit requests never silently fall back to another device. Backend
    availability is checked here; errors from unsupported tensor operations
    later in training remain visible rather than being hidden by a fallback.
    No optional dependency or accelerator is queried for an explicit CPU.
    """

    if not isinstance(requested, str) or (
        requested not in {"auto", "cpu", "cuda", "mps"}
        and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", requested) is None
    ):
        raise ValueError("device must be 'auto', 'cpu', 'cuda', 'cuda:N', or 'mps'")
    if requested == "cpu":
        return "cpu"

    torch = _load_torch()
    if requested == "auto":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return "cuda"
        mps = _mps_backend(torch)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    if requested == "cuda" or requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable; check the GPU, driver, "
                "and CUDA-enabled PyTorch installation."
            )
        device_count = torch.cuda.device_count()
        index = 0 if requested == "cuda" else int(requested.partition(":")[2])
        if index >= device_count:
            raise RuntimeError(
                f"CUDA device {index} was requested but only {device_count} "
                "CUDA device(s) are available."
            )
        return requested

    mps = _mps_backend(torch)
    if mps is not None and mps.is_available():
        return "mps"
    if mps is None or not mps.is_built():
        raise RuntimeError("Metal (MPS) was requested but this PyTorch build has no MPS support.")
    raise RuntimeError("Metal (MPS) was requested but is unavailable on this machine or process.")
'''

# ----- Original embedded file: course-project/src/course_project/rl/networks.py -----
_EMBEDDED_FILES['course-project/src/course_project/rl/networks.py'] = r'''"""Recurrent neural networks used by the Soft Actor-Critic controller."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # PyTorch is an optional project dependency.
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR: ImportError | None = exc
else:
    _TORCH_IMPORT_ERROR = None


def require_torch() -> None:
    """Raise a useful error only when an RL neural-network feature is used."""

    if _TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "The recurrent SAC controller requires PyTorch. Install a PyTorch "
            "build appropriate for this machine before using course_project.rl."
        ) from _TORCH_IMPORT_ERROR


if nn is not None:

    class RecurrentActor(nn.Module):
        """GRU actor with a tanh-squashed diagonal Gaussian policy.

        All returned actions are normalized to ``[-1, 1]``.  The environment is
        responsible for mapping them to physical pressure commands and applying
        safety constraints.
        """

        def __init__(
            self,
            observation_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            *,
            log_std_min: float = -5.0,
            log_std_max: float = 2.0,
        ) -> None:
            super().__init__()
            if observation_dim <= 0 or action_dim <= 0 or hidden_dim <= 0:
                raise ValueError("network dimensions must be positive")
            if log_std_min >= log_std_max:
                raise ValueError("log_std_min must be smaller than log_std_max")
            self.observation_dim = int(observation_dim)
            self.action_dim = int(action_dim)
            self.hidden_dim = int(hidden_dim)
            self.log_std_min = float(log_std_min)
            self.log_std_max = float(log_std_max)

            self.input_layer = nn.Sequential(
                nn.Linear(self.observation_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )
            self.gru = nn.GRU(self.hidden_dim, self.hidden_dim, batch_first=True)
            self.mean_head = nn.Linear(self.hidden_dim, self.action_dim)
            self.log_std_head = nn.Linear(self.hidden_dim, self.action_dim)
            self._inference_hidden: Tensor | None = None
            self._initialize()

        def _initialize(self) -> None:
            for name, parameter in self.gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(parameter)
                elif "bias" in name:
                    nn.init.zeros_(parameter)
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

        def initial_hidden(
            self,
            batch_size: int,
            *,
            device: torch.device | str | None = None,
        ) -> Tensor:
            if batch_size <= 0:
                raise ValueError("batch_size must be positive")
            parameter = next(self.parameters())
            return torch.zeros(
                1,
                batch_size,
                self.hidden_dim,
                device=parameter.device if device is None else device,
                dtype=parameter.dtype,
            )

        @staticmethod
        def _sequence(value: Tensor) -> tuple[Tensor, bool]:
            if value.ndim == 2:
                return value.unsqueeze(1), True
            if value.ndim != 3:
                raise ValueError("observations must have shape [B, O] or [B, T, O]")
            return value, False

        def forward(
            self, observations: Tensor, hidden: Tensor | None = None
        ) -> tuple[Tensor, Tensor, Tensor]:
            observations, squeeze_time = self._sequence(observations)
            if observations.shape[-1] != self.observation_dim:
                raise ValueError("observations have the wrong final dimension")
            features = self.input_layer(observations)
            recurrent, next_hidden = self.gru(features, hidden)
            mean = self.mean_head(recurrent)
            log_std = self.log_std_head(recurrent).clamp(
                self.log_std_min, self.log_std_max
            )
            if squeeze_time:
                mean = mean[:, 0]
                log_std = log_std[:, 0]
            return mean, log_std, next_hidden

        def sample(
            self,
            observations: Tensor,
            hidden: Tensor | None = None,
            *,
            deterministic: bool = False,
        ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
            """Return action, log probability, squashed mean, and next hidden."""

            mean, log_std, next_hidden = self(observations, hidden)
            if deterministic:
                pre_tanh = mean
            else:
                pre_tanh = mean + log_std.exp() * torch.randn_like(mean)
            action = torch.tanh(pre_tanh)
            # Stable equivalent of log(1 - tanh(x)^2).
            correction = 2.0 * (
                math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh)
            )
            normal_log_prob = -0.5 * (
                ((pre_tanh - mean) / log_std.exp()).square()
                + 2.0 * log_std
                + math.log(2.0 * math.pi)
            )
            log_probability = (normal_log_prob - correction).sum(
                dim=-1, keepdim=True
            )
            mean_action = torch.tanh(mean)
            return action, log_probability, mean_action, next_hidden

        def reset_hidden(self) -> None:
            """Forget state accumulated by :meth:`act` at an episode boundary."""

            self._inference_hidden = None

        def act(
            self,
            observation: Any,
            *,
            deterministic: bool = False,
            reset: bool = False,
        ) -> np.ndarray:
            """Run one stateful inference step and return a NumPy action."""

            if reset:
                self.reset_hidden()
            parameter = next(self.parameters())
            obs = torch.as_tensor(
                observation, device=parameter.device, dtype=parameter.dtype
            ).reshape(1, -1)
            if obs.shape[-1] != self.observation_dim:
                raise ValueError(
                    f"expected {self.observation_dim} observations, got {obs.shape[-1]}"
                )
            if (
                self._inference_hidden is not None
                and self._inference_hidden.device != parameter.device
            ):
                self.reset_hidden()
            with torch.no_grad():
                action, _, _, hidden = self.sample(
                    obs,
                    self._inference_hidden,
                    deterministic=deterministic,
                )
            self._inference_hidden = hidden.detach()
            return action[0].cpu().numpy().astype(np.float32, copy=False)


    class RecurrentCritic(nn.Module):
        """GRU Q-function over observation/action histories."""

        def __init__(
            self,
            observation_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
        ) -> None:
            super().__init__()
            if observation_dim <= 0 or action_dim <= 0 or hidden_dim <= 0:
                raise ValueError("network dimensions must be positive")
            self.observation_dim = int(observation_dim)
            self.action_dim = int(action_dim)
            self.hidden_dim = int(hidden_dim)
            input_dim = self.observation_dim + self.action_dim
            self.input_layer = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )
            self.gru = nn.GRU(self.hidden_dim, self.hidden_dim, batch_first=True)
            self.q_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, 1),
            )
            self._initialize()

        def _initialize(self) -> None:
            for name, parameter in self.gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(parameter)
                elif "bias" in name:
                    nn.init.zeros_(parameter)
            last_layer = self.q_head[-1]
            assert isinstance(last_layer, nn.Linear)
            nn.init.orthogonal_(last_layer.weight, gain=0.01)
            nn.init.zeros_(last_layer.bias)

        def initial_hidden(
            self,
            batch_size: int,
            *,
            device: torch.device | str | None = None,
        ) -> Tensor:
            if batch_size <= 0:
                raise ValueError("batch_size must be positive")
            parameter = next(self.parameters())
            return torch.zeros(
                1,
                batch_size,
                self.hidden_dim,
                device=parameter.device if device is None else device,
                dtype=parameter.dtype,
            )

        def forward(
            self,
            observations: Tensor,
            actions: Tensor,
            hidden: Tensor | None = None,
        ) -> tuple[Tensor, Tensor]:
            squeeze_time = observations.ndim == 2
            if squeeze_time:
                observations = observations.unsqueeze(1)
                actions = actions.unsqueeze(1)
            if observations.ndim != 3 or actions.ndim != 3:
                raise ValueError("critic inputs must have [B, D] or [B, T, D] shape")
            if observations.shape[:2] != actions.shape[:2]:
                raise ValueError("observation and action sequence shapes do not match")
            if observations.shape[-1] != self.observation_dim:
                raise ValueError("observations have the wrong final dimension")
            if actions.shape[-1] != self.action_dim:
                raise ValueError("actions have the wrong final dimension")
            features = self.input_layer(torch.cat((observations, actions), dim=-1))
            recurrent, next_hidden = self.gru(features, hidden)
            q_value = self.q_head(recurrent)
            if squeeze_time:
                q_value = q_value[:, 0]
            return q_value, next_hidden


else:

    class RecurrentActor:  # pragma: no cover - exercised only without torch.
        def __init__(self, *_: Any, **__: Any) -> None:
            require_torch()


    class RecurrentCritic:  # pragma: no cover - exercised only without torch.
        def __init__(self, *_: Any, **__: Any) -> None:
            require_torch()


__all__ = ["RecurrentActor", "RecurrentCritic", "require_torch"]

'''

# ----- Original embedded file: course-project/src/course_project/rl/ppo.py -----
_EMBEDDED_FILES['course-project/src/course_project/rl/ppo.py'] = r'''"""Stable-Baselines3 PPO with the project's existing pressure/safety contract.

This optional module is imported only by PPO training and evaluation. The
policy uses a past-only observation history rather than a recurrent network.
The underlying simulator still runs at its configured control frequency, and
projection, slew limits, and safety remain responsibilities of that simulator.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, ClassVar
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray

try:
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.buffers import RolloutBuffer
except ImportError as exc:  # pragma: no cover - installation boundary.
    raise ImportError(
        "PPO requires the training dependencies; run `uv sync --extra train`."
    ) from exc

from course_project.encoding import PolicyObservationEncoder

from .devices import resolve_device
from .train import TrainingResult, _reset_environment, _step_environment

EventCallback = Callable[[str, dict[str, Any]], None]
StepCallback = Callable[[int, Any], None]


def _gym_info(info: Mapping[str, Any]) -> dict[str, Any]:
    # Gymnasium's reproducibility checker compares nested values. Dataclasses
    # containing arrays have ambiguous Python equality, unlike nested dicts.
    return {
        key: asdict(value) if is_dataclass(value) and not isinstance(value, type) else value
        for key, value in info.items()
    }


@dataclass(frozen=True, slots=True)
class PPOConfig:
    rollout_steps: int = 2_048
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.997
    gae_lambda: float = 0.995
    clip_range: float = 0.2
    entropy_coef: float = 0.0
    hidden_dim: int = 128
    history_steps: int = 16
    history_stride: int = 10
    use_sde: bool = True
    sde_sample_freq: int = 50
    log_std_init: float = -1.0
    device: str = "auto"
    seed: int = 0

    def __post_init__(self) -> None:
        for name in (
            "rollout_steps",
            "batch_size",
            "epochs",
            "hidden_dim",
            "history_steps",
            "history_stride",
            "sde_sample_freq",
        ):
            value = getattr(self, name)
            minimum = 2 if name in ("rollout_steps", "batch_size") else 1
            if isinstance(value, bool) or int(value) != value or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.batch_size > self.rollout_steps:
            raise ValueError("batch_size cannot exceed rollout_steps")
        for name in ("learning_rate", "clip_range"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("gamma", "gae_lambda"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not np.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy_coef must be nonnegative and finite")
        if not np.isfinite(self.log_std_init):
            raise ValueError("log_std_init must be finite")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty device name")


class ObservationHistory:
    """Oldest-to-newest history sampled at fixed control-step intervals.

    Missing past samples are filled with the initial observation, never with
    future observations or observations from the preceding episode. With
    history_steps=16, stride=10 at 100 Hz the window spans 1.5 simulated seconds.
    """

    def __init__(
        self,
        encoder: PolicyObservationEncoder,
        history_steps: int = 16,
        history_stride: int = 10,
    ) -> None:
        if history_steps < 1 or history_stride < 1:
            raise ValueError("history_steps and history_stride must be positive")
        self.encoder = encoder
        self.history_steps = int(history_steps)
        self.history_stride = int(history_stride)
        self.capacity = (self.history_steps - 1) * self.history_stride + 1
        self._frames: deque[NDArray[np.float32]] = deque(maxlen=self.capacity)
        self._initial: NDArray[np.float32] | None = None

    @property
    def observation_dim(self) -> int:
        return self.history_steps * self.encoder.observation_dim

    def manifest(self) -> dict[str, Any]:
        return {
            "history_steps": self.history_steps,
            "history_stride": self.history_stride,
            "order": "oldest_to_newest",
            "padding": "repeat_episode_initial_observation",
            "observation_dim": self.observation_dim,
        }

    def clear(self) -> None:
        self._frames.clear()
        self._initial = None

    def reset(self, observation: Any) -> NDArray[np.float32]:
        self.clear()
        self._initial = np.asarray(self.encoder.encode(observation), dtype=np.float32).copy()
        self._frames.append(self._initial.copy())
        return self._stack()

    def append(self, observation: Any) -> NDArray[np.float32]:
        if self._initial is None:
            return self.reset(observation)
        self._frames.append(np.asarray(self.encoder.encode(observation), dtype=np.float32).copy())
        return self._stack()

    def _stack(self) -> NDArray[np.float32]:
        if self._initial is None:
            raise RuntimeError("observation history has not been initialized")
        frames = list(self._frames)
        indices = [
            len(frames) - 1 - offset * self.history_stride
            for offset in range(self.history_steps - 1, -1, -1)
        ]
        return np.concatenate(
            [self._initial if index < 0 else frames[index] for index in indices]
        ).astype(np.float32, copy=False)


class PPOTrackingEnv(gym.Env):
    """Gymnasium bridge; normalized actions remain absolute pressure requests."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        environment: Any,
        encoder: PolicyObservationEncoder,
        *,
        config: PPOConfig | None = None,
        callback: EventCallback | None = None,
        on_step: StepCallback | None = None,
    ) -> None:
        super().__init__()
        self.environment = environment
        self.encoder = encoder
        self.config = config or PPOConfig()
        self.history = ObservationHistory(
            encoder, self.config.history_steps, self.config.history_stride
        )
        if environment.action_size != encoder.action_size:
            raise ValueError("environment and encoder action dimensions differ")
        self.action_space = spaces.Box(-1.0, 1.0, (encoder.action_size,), dtype=np.float32)
        limit = float(encoder.config.normalized_clip)
        self.observation_space = spaces.Box(
            -limit, limit, (self.history.observation_dim,), dtype=np.float32
        )
        self.callback = callback
        self.on_step = on_step
        self.result = TrainingResult()
        self.episode_return = 0.0
        self.episode_length = 0
        self.last_info: dict[str, Any] = {}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        observation, info = _reset_environment(self.environment, seed)
        self.episode_return = 0.0
        self.episode_length = 0
        info = _gym_info(info)
        self.last_info = info
        if self.callback is not None:
            self.callback("reset", {"info": info, "episode": len(self.result.episode_lengths)})
        return self.history.reset(observation), info

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        normalized = np.asarray(action, dtype=np.float32)
        if normalized.shape != self.action_space.shape or not np.all(np.isfinite(normalized)):
            raise ValueError("PPO action must have the configured shape and finite values")
        if np.any(normalized < -1.000001) or np.any(normalized > 1.000001):
            raise ValueError("PPO action must lie in [-1, 1]")
        pressure = self.encoder.denormalize_action(np.clip(normalized, -1.0, 1.0))
        observation, reward, terminated, truncated, info = _step_environment(
            self.environment, pressure
        )
        info = _gym_info(info)
        encoded = self.history.append(observation)
        self.result.total_steps += 1
        self.episode_length += 1
        self.episode_return += reward
        self.last_info = info
        # Deliver the terminal observation before DummyVecEnv can reset it.
        if self.on_step is not None:
            self.on_step(self.result.total_steps, observation)
        if terminated or truncated:
            self.result.episode_returns.append(self.episode_return)
            self.result.episode_lengths.append(self.episode_length)
            if self.callback is not None:
                self.callback(
                    "episode",
                    {
                        "step": self.result.total_steps,
                        "return": self.episode_return,
                        "length": self.episode_length,
                        "terminated": terminated,
                        "truncated": truncated,
                        "info": info,
                    },
                )
            self.episode_length = 0
            self.episode_return = 0.0
        return encoded, reward, terminated, truncated, info

    def finish(self) -> TrainingResult:
        """Include a final budget-limited partial episode exactly once."""
        if self.episode_length:
            self.result.episode_returns.append(self.episode_return)
            self.result.episode_lengths.append(self.episode_length)
            self.episode_length = 0
            self.episode_return = 0.0
        return self.result

    def close(self) -> None:
        self.environment.close()


class _ProjectPPO(PPO):
    """Small orchestration hooks around the official PPO implementation.

    No PPO objective or optimizer is replaced. Only the final rollout capacity
    is shortened to honor the requested step budget; SB3 computes its usual GAE
    bootstrap at this boundary. Update events are emitted after optimization,
    not at ``on_rollout_end`` (which occurs before optimization in SB3).
    """

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["_project_adapter", "_project_callback"]

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        remaining = self._total_timesteps - self.num_timesteps
        steps = min(n_rollout_steps, remaining)
        if steps != rollout_buffer.buffer_size:
            rollout_buffer = RolloutBuffer(
                steps,
                self.observation_space,
                self.action_space,
                device=self.device,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                n_envs=self.n_envs,
            )
            self.rollout_buffer = rollout_buffer
        return super().collect_rollouts(env, callback, rollout_buffer, steps)

    def train(self) -> None:
        previous_epochs = self._n_updates
        super().train()
        adapter = getattr(self, "_project_adapter", None)
        if adapter is None:
            return
        metrics = {
            key.removeprefix("train/"): float(value)
            for key, value in self.logger.name_to_value.items()
            if key.startswith("train/")
            and isinstance(value, (int, float, np.number))
            and np.isfinite(value)
        }
        metrics["optimization_epochs"] = float(self._n_updates - previous_epochs)
        adapter.result.updates += 1
        adapter.result.final_metrics = metrics
        if adapter.callback is not None:
            adapter.callback("update", {"step": self.num_timesteps, "metrics": dict(metrics)})


def train_ppo(
    environment: Any,
    encoder: PolicyObservationEncoder,
    total_steps: int,
    config: PPOConfig,
    *,
    callback: EventCallback | None = None,
    on_step: StepCallback | None = None,
) -> tuple[PPO, TrainingResult]:
    """Fresh PPO training; each reported update is one rollout optimization."""
    if isinstance(total_steps, bool) or int(total_steps) != total_steps or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    adapter = PPOTrackingEnv(
        environment, encoder, config=config, callback=callback, on_step=on_step
    )
    model = _ProjectPPO(
        "MlpPolicy",
        adapter,
        n_steps=config.rollout_steps,
        batch_size=config.batch_size,
        n_epochs=config.epochs,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.entropy_coef,
        use_sde=config.use_sde,
        sde_sample_freq=config.sde_sample_freq,
        policy_kwargs={
            "net_arch": {
                "pi": [config.hidden_dim, config.hidden_dim],
                "vf": [config.hidden_dim, config.hidden_dim],
            },
            "log_std_init": config.log_std_init,
            "squash_output": config.use_sde,
        },
        device=resolve_device(config.device),
        seed=config.seed,
        verbose=0,
    )
    model._project_adapter = adapter
    model.learn(total_timesteps=int(total_steps), log_interval=None)
    result = adapter.finish()
    if model.num_timesteps != result.total_steps or result.total_steps != total_steps:
        raise RuntimeError("PPO step accounting does not match the requested budget")
    return model, result


def save_ppo_checkpoint(model: PPO, path: str | Path, metadata: Mapping[str, Any]) -> Path:
    """Save one standard SB3 ZIP, including the deployment/training metadata."""
    destination = Path(path).expanduser().resolve()
    if destination.suffix.lower() != ".zip":
        raise ValueError("PPO checkpoints must use a .zip extension")
    if metadata.get("algorithm") != "ppo":
        raise ValueError("PPO checkpoint metadata must specify algorithm='ppo'")
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.course_project_metadata = dict(metadata)
    model.save(destination)
    return destination


def is_ppo_checkpoint(path: str | Path) -> bool:
    """Identify SB3's layout, not just ZIP format (PyTorch also saves ZIPs)."""
    try:
        with ZipFile(path) as archive:
            return {"data", "policy.pth", "_stable_baselines3_version"}.issubset(archive.namelist())
    except (BadZipFile, OSError):
        return False


def load_ppo_checkpoint(path: str | Path, *, device: str = "auto") -> tuple[PPO, dict[str, Any]]:
    """Load a trusted local checkpoint for frozen evaluation, without a plant."""
    model = PPO.load(Path(path).expanduser().resolve(), device=resolve_device(device))
    metadata = getattr(model, "course_project_metadata", None)
    if not isinstance(metadata, dict) or metadata.get("algorithm") != "ppo":
        raise ValueError("checkpoint does not contain this project's PPO metadata")
    return model, dict(metadata)


class PPOPolicyController:
    """Frozen deterministic PPO evaluation with exactly the training history."""

    def __init__(
        self,
        model: PPO,
        encoder: PolicyObservationEncoder,
        config: PPOConfig | None = None,
    ) -> None:
        if config is None:
            metadata = getattr(model, "course_project_metadata", {})
            config = PPOConfig(**metadata.get("ppo_config", {}))
        self.model = model
        self.encoder = encoder
        self.history = ObservationHistory(encoder, config.history_steps, config.history_stride)
        if model.observation_space.shape != (self.history.observation_dim,):
            raise ValueError("PPO model and observation-history dimensions differ")
        if model.action_space.shape != (encoder.action_size,):
            raise ValueError("PPO model and encoder action dimensions differ")

    def reset(self) -> None:
        self.history.clear()

    def compute(self, observation: Any) -> NDArray[np.float64]:
        encoded = self.history.append(observation)
        action, _ = self.model.predict(encoded, deterministic=True)
        return self.encoder.denormalize_action(np.asarray(action, dtype=np.float32))


__all__ = [
    "ObservationHistory",
    "PPOConfig",
    "PPOPolicyController",
    "PPOTrackingEnv",
    "is_ppo_checkpoint",
    "load_ppo_checkpoint",
    "save_ppo_checkpoint",
    "train_ppo",
]
'''

# ----- Original embedded file: course-project/src/course_project/rl/replay.py -----
_EMBEDDED_FILES['course-project/src/course_project/rl/replay.py'] = r'''"""Episode-aware replay for recurrent reinforcement learning.

The buffer stores the normalized action produced by the policy.  Any pressure
mapping, rate limiting, or other safety projection belongs in the environment;
the replayed action must remain the action on which the policy was trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SequenceBatch:
    """A padded batch with a fixed burn-in prefix and learning suffix."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid_mask: np.ndarray
    loss_mask: np.ndarray
    burn_in: int
    episode_indices: np.ndarray
    learning_starts: np.ndarray

    @property
    def dones(self) -> np.ndarray:
        return np.maximum(self.terminated, self.truncated)

    @property
    def batch_size(self) -> int:
        return int(self.actions.shape[0])

    @property
    def sequence_length(self) -> int:
        return int(self.actions.shape[1])


@dataclass
class _Episode:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


class EpisodicSequenceReplay:
    """Replay complete episodes and sample sequences without crossing them.

    Samples are aligned so that learning always begins at ``burn_in``.  Missing
    history near the beginning of an episode is left padded and marked invalid;
    short learning suffixes are right padded in the same way.
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        capacity: int = 100_000,
        seed: int | None = 0,
        *,
        strict_continuity: bool = True,
    ) -> None:
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("observation_dim and action_dim must be positive")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.capacity = int(capacity)
        self.strict_continuity = bool(strict_continuity)
        self._episodes: list[_Episode] = []
        self._size = 0
        self._rng = np.random.default_rng(seed)
        self._current_observations: list[np.ndarray] | None = None
        self._current_actions: list[np.ndarray] = []
        self._current_rewards: list[float] = []
        self._current_terminated: list[bool] = []
        self._current_truncated: list[bool] = []

    def __len__(self) -> int:
        """Number of sampleable transitions in completed episodes."""

        return self._size

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    @property
    def has_open_episode(self) -> bool:
        return self._current_observations is not None

    def _observation(self, value: Any) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != (self.observation_dim,):
            raise ValueError(
                f"expected observation shape ({self.observation_dim},), "
                f"got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError("observations must be finite")
        return array.copy()

    def _action(self, value: Any) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != (self.action_dim,):
            raise ValueError(
                f"expected action shape ({self.action_dim},), got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError("actions must be finite")
        if np.any(array < -1.00001) or np.any(array > 1.00001):
            raise ValueError("replay actions must be normalized to [-1, 1]")
        return array.copy()

    def begin_episode(self, initial_observation: Any) -> None:
        if self.has_open_episode:
            raise RuntimeError("an episode is already open")
        self._current_observations = [self._observation(initial_observation)]
        self._current_actions = []
        self._current_rewards = []
        self._current_terminated = []
        self._current_truncated = []

    def append(
        self,
        action: Any,
        reward: float,
        next_observation: Any,
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Append to the open episode and commit it when either flag is true."""

        if self._current_observations is None:
            raise RuntimeError("call begin_episode before append")
        reward_value = float(reward)
        if not np.isfinite(reward_value):
            raise ValueError("reward must be finite")
        self._current_actions.append(self._action(action))
        self._current_rewards.append(reward_value)
        self._current_observations.append(self._observation(next_observation))
        self._current_terminated.append(bool(terminated))
        self._current_truncated.append(bool(truncated))
        if terminated or truncated:
            self._commit_current()

    def add(
        self,
        observation: Any,
        action: Any,
        reward: float,
        next_observation: Any,
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Convenience transition API that still enforces episode continuity."""

        observation_array = self._observation(observation)
        if self._current_observations is None:
            self.begin_episode(observation_array)
        elif self.strict_continuity and not np.allclose(
            observation_array,
            self._current_observations[-1],
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError("observation does not match the open episode state")
        self.append(
            action,
            reward,
            next_observation,
            terminated=terminated,
            truncated=truncated,
        )

    def end_episode(self, *, truncated: bool = True) -> None:
        """Commit an externally stopped episode, marking its final transition."""

        if self._current_observations is None:
            raise RuntimeError("there is no open episode")
        if not self._current_actions:
            self.discard_open_episode()
            return
        if not (self._current_terminated[-1] or self._current_truncated[-1]):
            if truncated:
                self._current_truncated[-1] = True
            else:
                self._current_terminated[-1] = True
        self._commit_current()

    def discard_open_episode(self) -> None:
        self._current_observations = None
        self._current_actions = []
        self._current_rewards = []
        self._current_terminated = []
        self._current_truncated = []

    def add_episode(
        self,
        observations: Any,
        actions: Any,
        rewards: Any,
        *,
        terminated: Any | None = None,
        truncated: Any | None = None,
    ) -> None:
        """Add an already collected episode.

        ``observations`` must contain one more item than the transition arrays.
        """

        obs = np.asarray(observations, dtype=np.float32)
        act = np.asarray(actions, dtype=np.float32)
        rew = np.asarray(rewards, dtype=np.float32).reshape(-1)
        if obs.ndim != 2 or obs.shape[1] != self.observation_dim:
            raise ValueError("observations have the wrong shape")
        if act.ndim != 2 or act.shape[1] != self.action_dim:
            raise ValueError("actions have the wrong shape")
        length = act.shape[0]
        if length == 0:
            raise ValueError("an episode must contain at least one transition")
        if obs.shape[0] != length + 1 or rew.shape != (length,):
            raise ValueError("episode arrays have inconsistent lengths")
        if not np.isfinite(obs).all() or not np.isfinite(act).all() or not np.isfinite(rew).all():
            raise ValueError("episode values must be finite")
        if np.any(act < -1.00001) or np.any(act > 1.00001):
            raise ValueError("replay actions must be normalized to [-1, 1]")
        term = self._flag_array(terminated, length)
        trunc = self._flag_array(truncated, length)
        self._store_episode(
            _Episode(obs.copy(), act.copy(), rew.copy(), term, trunc)
        )

    @staticmethod
    def _flag_array(value: Any | None, length: int) -> np.ndarray:
        if value is None:
            return np.zeros(length, dtype=np.bool_)
        array = np.asarray(value, dtype=np.bool_).reshape(-1)
        if array.shape != (length,):
            raise ValueError("termination flags have the wrong length")
        return array.copy()

    def _commit_current(self) -> None:
        assert self._current_observations is not None
        episode = _Episode(
            observations=np.stack(self._current_observations),
            actions=np.stack(self._current_actions),
            rewards=np.asarray(self._current_rewards, dtype=np.float32),
            terminated=np.asarray(self._current_terminated, dtype=np.bool_),
            truncated=np.asarray(self._current_truncated, dtype=np.bool_),
        )
        self.discard_open_episode()
        self._store_episode(episode)

    def _store_episode(self, episode: _Episode) -> None:
        if episode.observations.shape != (episode.length + 1, self.observation_dim):
            raise ValueError("episode observations have the wrong shape")
        if episode.actions.shape != (episode.length, self.action_dim):
            raise ValueError("episode actions have the wrong shape")
        expected_vector_shape = (episode.length,)
        if episode.rewards.shape != expected_vector_shape:
            raise ValueError("episode rewards have the wrong shape")
        if episode.terminated.shape != expected_vector_shape or (
            episode.truncated.shape != expected_vector_shape
        ):
            raise ValueError("episode boundary flags have the wrong shape")
        boundaries = episode.terminated | episode.truncated
        if not bool(boundaries[-1]):
            raise ValueError("a completed episode must end at a boundary")
        if bool(np.any(boundaries[:-1])):
            raise ValueError("episode boundary flags may appear only at the final step")
        if episode.length > self.capacity:
            start = episode.length - self.capacity
            episode = _Episode(
                observations=episode.observations[start:].copy(),
                actions=episode.actions[start:].copy(),
                rewards=episode.rewards[start:].copy(),
                terminated=episode.terminated[start:].copy(),
                truncated=episode.truncated[start:].copy(),
            )
        while self._episodes and self._size + episode.length > self.capacity:
            removed = self._episodes.pop(0)
            self._size -= removed.length
        self._episodes.append(episode)
        self._size += episode.length

    def sample(
        self,
        batch_size: int,
        *,
        burn_in: int,
        unroll_length: int,
    ) -> SequenceBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if burn_in < 0 or unroll_length <= 0:
            raise ValueError("burn_in must be nonnegative and unroll_length positive")
        if not self._episodes:
            raise RuntimeError("cannot sample before a complete episode is stored")

        total_length = burn_in + unroll_length
        obs = np.zeros(
            (batch_size, total_length, self.observation_dim), dtype=np.float32
        )
        next_obs = np.zeros_like(obs)
        actions = np.zeros(
            (batch_size, total_length, self.action_dim), dtype=np.float32
        )
        rewards = np.zeros((batch_size, total_length, 1), dtype=np.float32)
        terminated = np.zeros_like(rewards)
        truncated = np.zeros_like(rewards)
        valid_mask = np.zeros_like(rewards)
        loss_mask = np.zeros_like(rewards)

        cumulative = np.cumsum([episode.length for episode in self._episodes])
        flat_starts = self._rng.integers(0, self._size, size=batch_size)
        episode_indices = np.searchsorted(cumulative, flat_starts, side="right")
        previous = np.concatenate((np.zeros(1, dtype=cumulative.dtype), cumulative[:-1]))
        learning_starts = flat_starts - previous[episode_indices]

        for row, (episode_index, learning_start) in enumerate(
            zip(episode_indices, learning_starts, strict=True)
        ):
            episode = self._episodes[int(episode_index)]
            start = int(learning_start)
            history = min(burn_in, start)
            source_start = start - history
            source_end = min(episode.length, start + unroll_length)
            count = source_end - source_start
            destination_start = burn_in - history
            destination_end = destination_start + count
            source = slice(source_start, source_end)
            destination = slice(destination_start, destination_end)
            obs[row, destination] = episode.observations[source]
            next_obs[row, destination] = episode.observations[
                source_start + 1 : source_end + 1
            ]
            actions[row, destination] = episode.actions[source]
            rewards[row, destination, 0] = episode.rewards[source]
            terminated[row, destination, 0] = episode.terminated[source]
            truncated[row, destination, 0] = episode.truncated[source]
            valid_mask[row, destination, 0] = 1.0
            learning_count = source_end - start
            loss_mask[row, burn_in : burn_in + learning_count, 0] = 1.0

        return SequenceBatch(
            observations=obs,
            actions=actions,
            rewards=rewards,
            next_observations=next_obs,
            terminated=terminated,
            truncated=truncated,
            valid_mask=valid_mask,
            loss_mask=loss_mask,
            burn_in=burn_in,
            episode_indices=episode_indices.astype(np.int64),
            learning_starts=learning_starts.astype(np.int64),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return replay contents and sampler RNG for exact continuation."""

        return {
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "capacity": self.capacity,
            "strict_continuity": self.strict_continuity,
            "episodes": [
                {
                    "observations": episode.observations.copy(),
                    "actions": episode.actions.copy(),
                    "rewards": episode.rewards.copy(),
                    "terminated": episode.terminated.copy(),
                    "truncated": episode.truncated.copy(),
                }
                for episode in self._episodes
            ],
            "open_episode": None
            if self._current_observations is None
            else {
                "observations": np.stack(self._current_observations),
                "actions": np.asarray(self._current_actions, dtype=np.float32),
                "rewards": np.asarray(self._current_rewards, dtype=np.float32),
                "terminated": np.asarray(self._current_terminated, dtype=np.bool_),
                "truncated": np.asarray(self._current_truncated, dtype=np.bool_),
            },
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["observation_dim"]) != self.observation_dim:
            raise ValueError("replay observation dimension does not match")
        if int(state["action_dim"]) != self.action_dim:
            raise ValueError("replay action dimension does not match")
        self._episodes = []
        self._size = 0
        self.discard_open_episode()
        for item in state["episodes"]:
            self._store_episode(
                _Episode(
                    observations=np.asarray(item["observations"], dtype=np.float32),
                    actions=np.asarray(item["actions"], dtype=np.float32),
                    rewards=np.asarray(item["rewards"], dtype=np.float32),
                    terminated=np.asarray(item["terminated"], dtype=np.bool_),
                    truncated=np.asarray(item["truncated"], dtype=np.bool_),
                )
            )
        current = state.get("open_episode")
        if current is not None:
            current_obs = np.asarray(current["observations"], dtype=np.float32)
            self._current_observations = [row.copy() for row in current_obs]
            self._current_actions = [
                row.copy()
                for row in np.asarray(current["actions"], dtype=np.float32)
            ]
            self._current_rewards = list(
                np.asarray(current["rewards"], dtype=np.float32)
            )
            self._current_terminated = list(
                np.asarray(current["terminated"], dtype=np.bool_)
            )
            self._current_truncated = list(
                np.asarray(current["truncated"], dtype=np.bool_)
            )
        self._rng.bit_generator.state = state["rng_state"]

    def episode_lengths(self) -> tuple[int, ...]:
        return tuple(episode.length for episode in self._episodes)
'''

# ----- Original embedded file: course-project/src/course_project/rl/sac.py -----
_EMBEDDED_FILES['course-project/src/course_project/rl/sac.py'] = r'''"""A compact recurrent Soft Actor-Critic implementation."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .networks import RecurrentActor, RecurrentCritic, require_torch
from .replay import EpisodicSequenceReplay, SequenceBatch

try:
    import torch
    from torch import Tensor
except ImportError:  # Kept optional until a controller is instantiated.
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]


@dataclass(frozen=True)
class RecurrentSACConfig:
    observation_dim: int
    action_dim: int
    hidden_dim: int = 128
    gamma: float = 0.997
    tau: float = 0.005
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    alpha_learning_rate: float = 3e-4
    initial_alpha: float = 0.2
    target_entropy: float | None = None
    burn_in: int = 128
    unroll_length: int = 128
    gradient_clip_norm: float | None = 10.0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.observation_dim <= 0 or self.action_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("network dimensions must be positive")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in (0, 1]")
        if min(
            self.actor_learning_rate,
            self.critic_learning_rate,
            self.alpha_learning_rate,
            self.initial_alpha,
        ) <= 0.0:
            raise ValueError("learning rates and initial_alpha must be positive")
        if self.burn_in < 0 or self.unroll_length <= 0:
            raise ValueError("burn_in must be nonnegative and unroll_length positive")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive when provided")


if torch is not None:

    class RecurrentSAC:
        """Recurrent SAC learner with twin critics and learned temperature."""

        def __init__(self, config: RecurrentSACConfig) -> None:
            self.config = config
            self.device = torch.device(config.device)
            self.actor = RecurrentActor(
                config.observation_dim, config.action_dim, config.hidden_dim
            ).to(self.device)
            self.critic1 = RecurrentCritic(
                config.observation_dim, config.action_dim, config.hidden_dim
            ).to(self.device)
            self.critic2 = RecurrentCritic(
                config.observation_dim, config.action_dim, config.hidden_dim
            ).to(self.device)
            self.target_critic1 = copy.deepcopy(self.critic1).to(self.device)
            self.target_critic2 = copy.deepcopy(self.critic2).to(self.device)
            for target in (self.target_critic1, self.target_critic2):
                target.requires_grad_(False)

            self.actor_optimizer = torch.optim.Adam(
                self.actor.parameters(), lr=config.actor_learning_rate
            )
            self.critic1_optimizer = torch.optim.Adam(
                self.critic1.parameters(), lr=config.critic_learning_rate
            )
            self.critic2_optimizer = torch.optim.Adam(
                self.critic2.parameters(), lr=config.critic_learning_rate
            )
            self.log_alpha = torch.nn.Parameter(
                torch.tensor(
                    np.log(config.initial_alpha),
                    dtype=torch.float32,
                    device=self.device,
                )
            )
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=config.alpha_learning_rate
            )
            self.target_entropy = float(
                -config.action_dim
                if config.target_entropy is None
                else config.target_entropy
            )
            self.update_steps = 0
            self.environment_steps = 0

        @property
        def alpha(self) -> Tensor:
            return self.log_alpha.exp()

        def reset_hidden(self) -> None:
            self.actor.reset_hidden()

        def act(
            self,
            observation: Any,
            *,
            deterministic: bool = False,
            reset: bool = False,
        ) -> np.ndarray:
            return self.actor.act(
                observation, deterministic=deterministic, reset=reset
            )

        @staticmethod
        def _masked_hidden(
            previous: Tensor, candidate: Tensor, valid: Tensor
        ) -> Tensor:
            condition = valid.reshape(1, valid.shape[0], 1).bool()
            return torch.where(condition, candidate, previous)

        def _burn_actor(
            self, observations: Tensor, valid: Tensor, burn_in: int
        ) -> Tensor:
            hidden = self.actor.initial_hidden(observations.shape[0])
            with torch.no_grad():
                for step in range(burn_in):
                    _, _, candidate = self.actor(observations[:, step], hidden)
                    hidden = self._masked_hidden(
                        hidden, candidate, valid[:, step]
                    )
            return hidden.detach()

        def _burn_critic(
            self,
            critic: RecurrentCritic,
            observations: Tensor,
            actions: Tensor,
            valid: Tensor,
            burn_in: int,
        ) -> Tensor:
            hidden = critic.initial_hidden(observations.shape[0])
            with torch.no_grad():
                for step in range(burn_in):
                    _, candidate = critic(
                        observations[:, step], actions[:, step], hidden
                    )
                    hidden = self._masked_hidden(
                        hidden, candidate, valid[:, step]
                    )
            return hidden.detach()

        def _tensor_batch(self, batch: SequenceBatch) -> dict[str, Tensor]:
            if batch.burn_in < 0 or batch.burn_in >= batch.sequence_length:
                raise ValueError("batch has an invalid burn-in boundary")
            if batch.actions.shape[-1] != self.config.action_dim:
                raise ValueError("batch action dimension does not match the agent")
            if batch.observations.shape[-1] != self.config.observation_dim:
                raise ValueError("batch observation dimension does not match the agent")
            tensors = {
                "observations": torch.as_tensor(
                    batch.observations, dtype=torch.float32, device=self.device
                ),
                "actions": torch.as_tensor(
                    batch.actions, dtype=torch.float32, device=self.device
                ),
                "rewards": torch.as_tensor(
                    batch.rewards, dtype=torch.float32, device=self.device
                ),
                "next_observations": torch.as_tensor(
                    batch.next_observations,
                    dtype=torch.float32,
                    device=self.device,
                ),
                "terminated": torch.as_tensor(
                    batch.terminated, dtype=torch.float32, device=self.device
                ),
                "valid_mask": torch.as_tensor(
                    batch.valid_mask, dtype=torch.float32, device=self.device
                ),
                "loss_mask": torch.as_tensor(
                    batch.loss_mask, dtype=torch.float32, device=self.device
                ),
            }
            if float(tensors["loss_mask"].sum().item()) <= 0.0:
                raise ValueError("batch does not contain any learning transitions")
            return tensors

        @staticmethod
        def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
            return (values * mask).sum() / mask.sum().clamp_min(1.0)

        def _target_values(
            self,
            observations: Tensor,
            actions: Tensor,
            rewards: Tensor,
            next_observations: Tensor,
            terminated: Tensor,
            valid: Tensor,
            burn_in: int,
        ) -> Tensor:
            actor_hidden = self._burn_actor(observations, valid, burn_in)
            critic1_hidden = self._burn_critic(
                self.target_critic1,
                observations,
                actions,
                valid,
                burn_in,
            )
            critic2_hidden = self._burn_critic(
                self.target_critic2,
                observations,
                actions,
                valid,
                burn_in,
            )
            targets: list[Tensor] = []
            with torch.no_grad():
                for step in range(burn_in, actions.shape[1]):
                    step_valid = valid[:, step]
                    _, _, actor_candidate = self.actor(
                        observations[:, step], actor_hidden
                    )
                    actor_after_current = self._masked_hidden(
                        actor_hidden, actor_candidate, step_valid
                    )
                    next_action, next_log_probability, _, _ = self.actor.sample(
                        next_observations[:, step], actor_after_current
                    )

                    _, critic1_candidate = self.target_critic1(
                        observations[:, step], actions[:, step], critic1_hidden
                    )
                    _, critic2_candidate = self.target_critic2(
                        observations[:, step], actions[:, step], critic2_hidden
                    )
                    critic1_after_current = self._masked_hidden(
                        critic1_hidden, critic1_candidate, step_valid
                    )
                    critic2_after_current = self._masked_hidden(
                        critic2_hidden, critic2_candidate, step_valid
                    )
                    next_q1, _ = self.target_critic1(
                        next_observations[:, step],
                        next_action,
                        critic1_after_current,
                    )
                    next_q2, _ = self.target_critic2(
                        next_observations[:, step],
                        next_action,
                        critic2_after_current,
                    )
                    next_q = torch.minimum(next_q1, next_q2)
                    entropy_adjusted = next_q - self.alpha.detach() * next_log_probability
                    targets.append(
                        rewards[:, step]
                        + self.config.gamma
                        * (1.0 - terminated[:, step])
                        * entropy_adjusted
                    )
                    actor_hidden = actor_after_current
                    critic1_hidden = critic1_after_current
                    critic2_hidden = critic2_after_current
            return torch.stack(targets, dim=1)

        def _critic_values(
            self,
            critic: RecurrentCritic,
            observations: Tensor,
            actions: Tensor,
            valid: Tensor,
            burn_in: int,
        ) -> Tensor:
            hidden = self._burn_critic(
                critic, observations, actions, valid, burn_in
            )
            values: list[Tensor] = []
            for step in range(burn_in, actions.shape[1]):
                value, candidate = critic(
                    observations[:, step], actions[:, step], hidden
                )
                hidden = self._masked_hidden(hidden, candidate, valid[:, step])
                values.append(value)
            return torch.stack(values, dim=1)

        def _policy_values(
            self,
            observations: Tensor,
            actions: Tensor,
            valid: Tensor,
            burn_in: int,
        ) -> tuple[Tensor, Tensor]:
            actor_hidden = self._burn_actor(observations, valid, burn_in)
            critic1_hidden = self._burn_critic(
                self.critic1, observations, actions, valid, burn_in
            )
            critic2_hidden = self._burn_critic(
                self.critic2, observations, actions, valid, burn_in
            )
            log_probabilities: list[Tensor] = []
            q_values: list[Tensor] = []
            for step in range(burn_in, actions.shape[1]):
                step_valid = valid[:, step]
                policy_action, log_probability, _, actor_candidate = self.actor.sample(
                    observations[:, step], actor_hidden
                )
                q1, _ = self.critic1(
                    observations[:, step], policy_action, critic1_hidden
                )
                q2, _ = self.critic2(
                    observations[:, step], policy_action, critic2_hidden
                )
                q_values.append(torch.minimum(q1, q2))
                log_probabilities.append(log_probability)
                actor_hidden = self._masked_hidden(
                    actor_hidden, actor_candidate, step_valid
                )
                # Advance critic memory with the replay action, not the newly
                # sampled policy action.  This preserves the sampled history.
                with torch.no_grad():
                    _, critic1_candidate = self.critic1(
                        observations[:, step], actions[:, step], critic1_hidden
                    )
                    _, critic2_candidate = self.critic2(
                        observations[:, step], actions[:, step], critic2_hidden
                    )
                    critic1_hidden = self._masked_hidden(
                        critic1_hidden, critic1_candidate, step_valid
                    )
                    critic2_hidden = self._masked_hidden(
                        critic2_hidden, critic2_candidate, step_valid
                    )
            return (
                torch.stack(q_values, dim=1),
                torch.stack(log_probabilities, dim=1),
            )

        def update(self, batch: SequenceBatch) -> dict[str, float]:
            """Perform one SAC update; burn-in and padding never enter losses."""

            data = self._tensor_batch(batch)
            observations = data["observations"]
            actions = data["actions"]
            valid = data["valid_mask"]
            burn_in = batch.burn_in
            loss_mask = data["loss_mask"][:, burn_in:]

            target = self._target_values(
                observations,
                actions,
                data["rewards"],
                data["next_observations"],
                data["terminated"],
                valid,
                burn_in,
            )
            q1 = self._critic_values(
                self.critic1, observations, actions, valid, burn_in
            )
            q2 = self._critic_values(
                self.critic2, observations, actions, valid, burn_in
            )
            critic1_loss = self._masked_mean((q1 - target).square(), loss_mask)
            critic2_loss = self._masked_mean((q2 - target).square(), loss_mask)
            self._optimizer_step(
                self.critic1_optimizer, critic1_loss, self.critic1.parameters()
            )
            self._optimizer_step(
                self.critic2_optimizer, critic2_loss, self.critic2.parameters()
            )

            self.critic1.requires_grad_(False)
            self.critic2.requires_grad_(False)
            try:
                policy_q, log_probability = self._policy_values(
                    observations, actions, valid, burn_in
                )
                actor_loss = self._masked_mean(
                    self.alpha.detach() * log_probability - policy_q,
                    loss_mask,
                )
                self._optimizer_step(
                    self.actor_optimizer, actor_loss, self.actor.parameters()
                )
            finally:
                self.critic1.requires_grad_(True)
                self.critic2.requires_grad_(True)

            alpha_loss = self._masked_mean(
                -self.log_alpha
                * (log_probability.detach() + self.target_entropy),
                loss_mask,
            )
            self._optimizer_step(
                self.alpha_optimizer, alpha_loss, [self.log_alpha]
            )
            self._polyak_update()
            self.update_steps += 1

            losses = {
                "critic1_loss": float(critic1_loss.detach().cpu()),
                "critic2_loss": float(critic2_loss.detach().cpu()),
                "actor_loss": float(actor_loss.detach().cpu()),
                "alpha_loss": float(alpha_loss.detach().cpu()),
                "alpha": float(self.alpha.detach().cpu()),
                "mean_q": float(
                    self._masked_mean(policy_q.detach(), loss_mask).cpu()
                ),
                "mean_log_probability": float(
                    self._masked_mean(log_probability.detach(), loss_mask).cpu()
                ),
            }
            if not all(np.isfinite(value) for value in losses.values()):
                raise FloatingPointError("SAC update produced a non-finite metric")
            return losses

        def _optimizer_step(
            self,
            optimizer: torch.optim.Optimizer,
            loss: Tensor,
            parameters: Any,
        ) -> None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    list(parameters), self.config.gradient_clip_norm
                )
            optimizer.step()

        @torch.no_grad()
        def _polyak_update(self) -> None:
            tau = self.config.tau
            pairs = (
                (self.critic1, self.target_critic1),
                (self.critic2, self.target_critic2),
            )
            for source, target in pairs:
                for source_parameter, target_parameter in zip(
                    source.parameters(), target.parameters(), strict=True
                ):
                    target_parameter.mul_(1.0 - tau).add_(
                        source_parameter, alpha=tau
                    )

        def checkpoint_state(
            self,
            *,
            replay: EpisodicSequenceReplay | None = None,
            extra: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            state: dict[str, Any] = {
                "version": 1,
                "config": asdict(self.config),
                "actor": self.actor.state_dict(),
                "critic1": self.critic1.state_dict(),
                "critic2": self.critic2.state_dict(),
                "target_critic1": self.target_critic1.state_dict(),
                "target_critic2": self.target_critic2.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic1_optimizer": self.critic1_optimizer.state_dict(),
                "critic2_optimizer": self.critic2_optimizer.state_dict(),
                "alpha_optimizer": self.alpha_optimizer.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "update_steps": self.update_steps,
                "environment_steps": self.environment_steps,
                "rng": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                },
                "extra": {} if extra is None else extra,
            }
            if torch.cuda.is_available():
                state["rng"]["torch_cuda"] = torch.cuda.get_rng_state_all()
            if self.device.type == "mps" and torch.backends.mps.is_available():
                state["rng"]["torch_mps"] = torch.mps.get_rng_state().cpu()
            if replay is not None:
                state["replay"] = replay.state_dict()
            return state

        def save_checkpoint(
            self,
            path: str | Path,
            *,
            replay: EpisodicSequenceReplay | None = None,
            extra: dict[str, Any] | None = None,
        ) -> None:
            torch.save(
                self.checkpoint_state(replay=replay, extra=extra), Path(path)
            )

        def load_checkpoint(
            self,
            path: str | Path,
            *,
            replay: EpisodicSequenceReplay | None = None,
            restore_rng: bool = True,
        ) -> dict[str, Any]:
            try:
                state = torch.load(
                    Path(path), map_location=self.device, weights_only=False
                )
            except TypeError:  # PyTorch versions before weights_only was added.
                state = torch.load(Path(path), map_location=self.device)
            saved_config = state["config"]
            if int(saved_config["observation_dim"]) != self.config.observation_dim:
                raise ValueError("checkpoint observation dimension does not match")
            if int(saved_config["action_dim"]) != self.config.action_dim:
                raise ValueError("checkpoint action dimension does not match")
            if int(saved_config["hidden_dim"]) != self.config.hidden_dim:
                raise ValueError("checkpoint hidden dimension does not match")
            self.actor.load_state_dict(state["actor"])
            self.critic1.load_state_dict(state["critic1"])
            self.critic2.load_state_dict(state["critic2"])
            self.target_critic1.load_state_dict(state["target_critic1"])
            self.target_critic2.load_state_dict(state["target_critic2"])
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.critic1_optimizer.load_state_dict(state["critic1_optimizer"])
            self.critic2_optimizer.load_state_dict(state["critic2_optimizer"])
            self.log_alpha.data.copy_(state["log_alpha"].to(self.device))
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
            self._optimizers_to_device()
            self.update_steps = int(state["update_steps"])
            self.environment_steps = int(state["environment_steps"])
            self.reset_hidden()
            if replay is not None and "replay" in state:
                replay.load_state_dict(state["replay"])
            if restore_rng:
                rng = state.get("rng", {})
                if "python" in rng:
                    random.setstate(rng["python"])
                if "numpy" in rng:
                    np.random.set_state(rng["numpy"])
                if "torch" in rng:
                    torch.set_rng_state(rng["torch"].cpu())
                if "torch_cuda" in rng and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(
                        [state.cpu() for state in rng["torch_cuda"]]
                    )
                if "torch_mps" in rng and torch.backends.mps.is_available():
                    torch.mps.set_rng_state(rng["torch_mps"].cpu())
            return dict(state.get("extra", {}))

        def _optimizers_to_device(self) -> None:
            optimizers = (
                self.actor_optimizer,
                self.critic1_optimizer,
                self.critic2_optimizer,
                self.alpha_optimizer,
            )
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    device_step = group.get("capturable", False) or group.get(
                        "fused", False
                    )
                    for parameter in group["params"]:
                        state = optimizer.state.get(parameter, {})
                        for key, value in state.items():
                            if torch.is_tensor(value):
                                # Ordinary Adam deliberately keeps scalar step
                                # counters on CPU to avoid per-parameter device
                                # synchronization. Moments follow the parameter.
                                device = (
                                    "cpu"
                                    if key == "step" and not device_step
                                    else parameter.device
                                )
                                state[key] = value.to(device)


else:

    class RecurrentSAC:  # pragma: no cover - exercised only without torch.
        def __init__(self, *_: Any, **__: Any) -> None:
            require_torch()


SACTrainer = RecurrentSAC

__all__ = ["RecurrentSAC", "RecurrentSACConfig", "SACTrainer"]
'''

# ----- Original embedded file: course-project/src/course_project/rl/train.py -----
_EMBEDDED_FILES['course-project/src/course_project/rl/train.py'] = r'''"""Small environment-agnostic orchestration loop for recurrent SAC."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .replay import EpisodicSequenceReplay


@dataclass(frozen=True)
class TrainConfig:
    total_steps: int
    batch_size: int = 32
    random_steps: int = 1_000
    update_after: int = 1_000
    updates_per_step: int = 1
    update_every: int = 1
    max_episode_steps: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.total_steps <= 0 or self.batch_size <= 0:
            raise ValueError("total_steps and batch_size must be positive")
        if self.random_steps < 0 or self.update_after < 0:
            raise ValueError("random_steps and update_after must be nonnegative")
        if self.updates_per_step <= 0:
            raise ValueError("updates_per_step must be positive")
        if self.update_every <= 0:
            raise ValueError("update_every must be positive")
        if self.max_episode_steps is not None and self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive when provided")


@dataclass
class TrainingResult:
    total_steps: int = 0
    updates: int = 0
    episode_returns: list[float] = field(default_factory=list)
    episode_lengths: list[int] = field(default_factory=list)
    final_metrics: dict[str, float] = field(default_factory=dict)


def _reset_environment(environment: Any, seed: int | None) -> tuple[Any, dict[str, Any]]:
    try:
        result = environment.reset(seed=seed)
    except TypeError:
        result = environment.reset()
    if isinstance(result, tuple) and len(result) == 2:
        observation, info = result
        return observation, dict(info)
    return result, {}


def _step_environment(
    environment: Any, action: Any
) -> tuple[Any, float, bool, bool, dict[str, Any]]:
    result = environment.step(action)
    try:
        values = tuple(result)
    except TypeError as exc:
        raise TypeError("environment.step must return or yield four or five values") from exc
    if len(values) == 5:
        observation, reward, terminated, truncated, info = values
    elif len(values) == 4:
        observation, reward, done, info = values
        terminated, truncated = bool(done), False
    else:
        raise ValueError("environment.step must return four or five values")
    return (
        observation,
        float(reward),
        bool(terminated),
        bool(truncated),
        dict(info),
    )


def train(
    agent: Any,
    environment: Any,
    replay: EpisodicSequenceReplay,
    config: TrainConfig,
    *,
    observation_encoder: Callable[[Any], Any] | None = None,
    action_adapter: Callable[[np.ndarray], Any] | None = None,
    callback: Callable[[str, dict[str, Any]], None] | None = None,
    on_step: Callable[[int, Any], None] | None = None,
) -> TrainingResult:
    """Train with any Gym-like environment exposing ``reset`` and ``step``.

    Replay deliberately stores the actor's normalized, unprojected action.  An
    ``action_adapter`` may map that action to physical units before ``step``;
    projection and safety remain environment responsibilities.  Likewise,
    ``observation_encoder`` can flatten and normalize a structured observation.
    ``on_step`` receives the step count and raw resulting observation for
    read-only monitoring; it must not mutate the environment or observation.
    """

    if replay.observation_dim != agent.config.observation_dim:
        raise ValueError("agent and replay observation dimensions differ")
    if replay.action_dim != agent.config.action_dim:
        raise ValueError("agent and replay action dimensions differ")
    if replay.has_open_episode:
        raise RuntimeError("training requires replay with no open episode")

    rng = np.random.default_rng(config.seed)
    raw_observation, reset_info = _reset_environment(environment, config.seed)
    encode = (
        (lambda value: np.asarray(value, dtype=np.float32).reshape(-1))
        if observation_encoder is None
        else observation_encoder
    )
    adapt_action = (lambda value: value) if action_adapter is None else action_adapter
    observation = np.asarray(encode(raw_observation), dtype=np.float32).reshape(-1)
    replay.begin_episode(observation)
    agent.reset_hidden()
    result = TrainingResult()
    episode_return = 0.0
    episode_length = 0
    if callback is not None:
        callback("reset", {"info": reset_info, "episode": 0})

    for local_step in range(config.total_steps):
        global_step = int(agent.environment_steps)
        if global_step < config.random_steps:
            # The actor recurrence depends on observations, so keep its hidden
            # state aligned even while a random action is used for exploration.
            agent.act(observation)
            action = rng.uniform(-1.0, 1.0, replay.action_dim).astype(np.float32)
        else:
            action = np.asarray(agent.act(observation), dtype=np.float32).reshape(-1)
        if action.shape != (replay.action_dim,):
            raise ValueError("agent returned an action with the wrong shape")
        action = np.clip(action, -1.0, 1.0).astype(np.float32, copy=False)

        environment_action = adapt_action(action.copy())
        raw_next_observation, reward, terminated, truncated, info = _step_environment(
            environment, environment_action
        )
        next_observation = np.asarray(encode(raw_next_observation), dtype=np.float32).reshape(-1)
        episode_length += 1
        episode_return += reward
        if (
            config.max_episode_steps is not None
            and episode_length >= config.max_episode_steps
            and not terminated
        ):
            truncated = True
        replay.append(
            action,
            reward,
            next_observation,
            terminated=terminated,
            truncated=truncated,
        )
        observation = next_observation
        agent.environment_steps += 1
        result.total_steps += 1
        if on_step is not None:
            on_step(int(agent.environment_steps), raw_next_observation)

        if (
            agent.environment_steps >= config.update_after
            and agent.environment_steps % config.update_every == 0
            and len(replay) > 0
        ):
            for _ in range(config.updates_per_step):
                batch = replay.sample(
                    config.batch_size,
                    burn_in=agent.config.burn_in,
                    unroll_length=agent.config.unroll_length,
                )
                result.final_metrics = agent.update(batch)
                result.updates += 1
                if callback is not None:
                    callback(
                        "update",
                        {
                            "step": agent.environment_steps,
                            "metrics": dict(result.final_metrics),
                        },
                    )

        if terminated or truncated:
            result.episode_returns.append(episode_return)
            result.episode_lengths.append(episode_length)
            if callback is not None:
                callback(
                    "episode",
                    {
                        "step": agent.environment_steps,
                        "return": episode_return,
                        "length": episode_length,
                        "terminated": terminated,
                        "truncated": truncated,
                        "info": info,
                    },
                )
            if local_step + 1 < config.total_steps:
                raw_observation, reset_info = _reset_environment(environment, None)
                observation = np.asarray(encode(raw_observation), dtype=np.float32).reshape(-1)
                replay.begin_episode(observation)
                agent.reset_hidden()
                episode_return = 0.0
                episode_length = 0

    # Treat stopping the training budget as a time-limit boundary so every
    # collected transition is sampleable and no sequence can cross a reset.
    if replay.has_open_episode:
        replay.end_episode(truncated=True)
        result.episode_returns.append(episode_return)
        result.episode_lengths.append(episode_length)
    return result


__all__ = ["TrainConfig", "TrainingResult", "train"]
'''


# %% SECTION 8 — Cartesian train/evaluate/plot orchestration
"""Cartesian sections inlined into the single-file Colab distribution.

These wrappers call the bundled, original Cartesian experiment code. They do
not replace its MuJoCo dynamics, learned parameters, pressure limits or scoring.
"""



@contextmanager
def _cartesian_csv_reference(module, reference):
    """Supply the original CSV interpolator to the original sealed runner."""
    if reference is None:
        yield
        return
    original = module.VectorReference
    module.VectorReference = lambda case: reference
    try:
        yield
    finally:
        module.VectorReference = original


def _cartesian_trace_columns(plant):
    if plant == "four":
        from rl_tracking.full_actuation import TRACE_COLUMNS

        return list(TRACE_COLUMNS)
    return [
        "time_s",
        "ref_x_mm",
        "ref_y_mm",
        "ref_z_mm",
        "tip_x_mm",
        "tip_y_mm",
        "tip_z_mm",
        "cmd_s2_psi",
        "cmd_s3_psi",
        "cmd_s4_psi",
        "measured_s2_psi",
        "measured_s3_psi",
        "measured_s4_psi",
        "faulted",
        "command_delta_squared",
        "bend_deg",
        "out_of_plane_deg",
    ]


def _plot_cartesian_comparison(traces, plant, output):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    labels = {"learned": "Learned CEM", "pid": "PID", "neutral": "Neutral hold"}
    colors = {"learned": "#2166ac", "pid": "#d27c20", "neutral": "#7b8790"}
    styles = {"learned": "-", "pid": "-", "neutral": ":"}
    reference_trace = max(traces.values(), key=len)
    figure = Figure(figsize=(11, 7.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    for axis_index, axis in enumerate(axes.flat):
        if axis_index < 3:
            axis.plot(
                reference_trace[:, 0],
                reference_trace[:, axis_index + 1],
                "k--",
                linewidth=1.2,
                label="Target",
            )
            axis.set_ylabel(f"{'XYZ'[axis_index]} offset (mm)")
        else:
            axis.set_ylabel("3D tracking error (mm)")
        for kind, trace in traces.items():
            values = (
                trace[:, axis_index + 4]
                if axis_index < 3
                else np.linalg.norm(trace[:, 1:4] - trace[:, 4:7], axis=1)
            )
            axis.plot(
                trace[:, 0],
                values,
                color=colors[kind],
                linestyle=styles[kind],
                linewidth=1.25,
                label=labels[kind],
            )
        axis.set_xlabel("Simulated time (s)")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle(
        "Cartesian tip tracking — "
        + (
            "four active columns"
            if plant == "four"
            else "sealed S1, three active columns"
        )
    )
    tracking_path = output / "tracking.png"
    figure.savefig(tracking_path, dpi=145)
    figure.clear()

    action_size = 4 if plant == "four" else 3
    applied_start = 11 if plant == "four" else 7
    channel_names = ("S1", "S2", "S3", "S4") if plant == "four" else ("S2", "S3", "S4")
    pressure_figure = Figure(figsize=(11, 2.0 * action_size), constrained_layout=True)
    FigureCanvasAgg(pressure_figure)
    pressure_axes = pressure_figure.subplots(action_size, 1, sharex=True)
    for channel, axis in enumerate(pressure_axes):
        for kind, trace in traces.items():
            axis.plot(
                trace[:, 0],
                trace[:, applied_start + channel],
                color=colors[kind],
                linestyle=styles[kind],
                linewidth=1.15,
                label=labels[kind],
            )
        axis.set_ylabel(f"{channel_names[channel]} (psi)")
        axis.grid(alpha=0.2)
    pressure_axes[0].legend(ncols=3, fontsize=8)
    pressure_axes[-1].set_xlabel("Simulated time (s)")
    pressure_figure.suptitle(
        "Applied pressure commands — original projection and slew limits"
    )
    pressure_path = output / "pressures.png"
    pressure_figure.savefig(pressure_path, dpi=145)
    pressure_figure.clear()
    return tracking_path, pressure_path


def _plot_cartesian_training(history_path, plot_path):
    """Plot the recorded original CEM objectives, not invented tracking RMSE."""
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    history = json.loads(Path(history_path).read_text(encoding="utf-8"))["history"]
    if not history:
        raise ValueError("No CEM generation history is available for the training plot")
    values = np.asarray(
        [
            [entry["generation"], entry["training_cost"], entry["validation_cost"]]
            for entry in history
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("CEM history contains non-finite objective costs")
    figure = Figure(figsize=(10, 4.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(
        values[:, 0],
        values[:, 1],
        "o-",
        color="#2166ac",
        label="Best training candidate (changing training cohort)",
    )
    axis.plot(
        values[:, 0],
        values[:, 2],
        "s-",
        color="#d27c20",
        label="Selected policy (fixed validation cohort)",
    )
    axis.set_title("Cartesian CEM learning history — lower cost is better")
    axis.set_xlabel("Generation")
    axis.set_ylabel("Original objective cost (not tracking RMSE)")
    axis.set_xticks(values[:, 0])
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    plot_path = Path(plot_path)
    figure.savefig(plot_path, dpi=145)
    figure.clear()
    return plot_path


def _display_cartesian_outputs(paths):
    try:
        from IPython import get_ipython
        from IPython.display import Image, display

        if get_ipython() is not None:
            for path in paths:
                display(Image(filename=str(path)))
    except ImportError:
        pass


def _run_cartesian(args, runtime_root):
    """Run current CEM Cartesian training, or one matched frozen-policy case.

    ``runtime_root`` is the extracted bundled source root. This function expects
    the bootstrap to have activated its original ``course-project`` and
    ``mujoco`` packages. All numerical controller values come from those sources
    and the supplied policy JSON, never from replacement hand-tuned parameters.
    """
    import numpy as np
    from rl_tracking import full_actuation as four
    from rl_tracking import tip_experiment as sealed
    from rl_tracking.follow_path import CartesianCSVReference
    from rl_tracking.random_evaluation import polynomial_axis_extrema
    from rl_tracking.tip_policy import TipPolicy

    plant = args.plant
    if plant not in ("four", "sealed"):
        raise ValueError("Cartesian plant must be 'four' or 'sealed'")
    action = args.action
    if action not in ("demo", "train", "evaluate"):
        raise ValueError("Cartesian action must be demo, train or evaluate")
    module = four if plant == "four" else sealed
    output = Path(args.output).expanduser().resolve()
    protected_names = (
        "results.json",
        "policy.json",
        "training.json",
        "training.png",
        "frozen-policy.json",
        "reference-manifest.json",
        "tracking.png",
        "pressures.png",
        "learned.npz",
        "pid.npz",
        "neutral.npz",
    )
    if output.exists() and not output.is_dir():
        raise ValueError("Cartesian output must be a directory")
    if any((output / name).exists() for name in protected_names):
        raise ValueError(
            f"Use a fresh output directory; earlier results exist at {output}"
        )
    if int(args.seed) < 0:
        raise ValueError("seed must be a nonnegative integer")

    if action == "train":
        if args.generations < 1 or args.population < 3 or args.workers < 1:
            raise ValueError(
                "CEM needs generations >= 1, population >= 3 and workers >= 1"
            )
        print(
            "Training the original Cartesian CEM policy on its original train/validation cases. "
            "This is CPU policy search; it does not use PPO or require a GPU.",
            flush=True,
        )
        module.train(
            SimpleNamespace(
                output=str(output),
                seed=int(args.seed),
                generations=int(args.generations),
                population=int(args.population),
                workers=int(args.workers),
            )
        )
        training_plot = _plot_cartesian_training(
            output / "training.json", output / "training.png"
        )
        _display_cartesian_outputs([training_plot])
        result = {
            "task": "cartesian",
            "action": "train",
            "plant": plant,
            "algorithm": "cartesian_cross_entropy_episode_policy_search",
            "device": "cpu",
            "policy": str(output / "policy.json"),
            "history": str(output / "training.json"),
            "training_plot": str(training_plot),
            "interpretation": "New training run; evaluate the new policy separately on held-out references.",
        }
        print(json.dumps(result, indent=2), flush=True)
        return result

    default_name = (
        "tip-four-cem-seed7.json" if plant == "four" else "tip-cem-seed7.json"
    )
    policy_path = (
        Path(args.policy).expanduser().resolve()
        if args.policy is not None
        else Path(runtime_root) / "course-project/rl_tracking/policies" / default_name
    )
    policy_bytes = policy_path.read_bytes()
    policy_document = json.loads(policy_bytes)
    policy = TipPolicy.load(policy_path)
    expected_size = 4 if plant == "four" else 3
    if policy.action_size != expected_size or not np.array_equal(
        policy.neutral_psi, module.NEUTRAL
    ):
        raise ValueError(
            f"The selected policy does not match the {plant} Cartesian plant"
        )
    if policy.integral_limit_m_s != 0.006:
        raise ValueError(
            "The original Cartesian experiment requires integral_limit_m_s=0.006"
        )

    # Original checkpoints normally omit PID gains. In that case use the
    # original runner's fixed default, not a newly tuned benchmark on this case.
    recorded_gains = policy_document.get("metadata", {}).get("pid_gains")
    pid_gains = np.asarray(
        recorded_gains
        if recorded_gains is not None
        else inspect.signature(module.run_case).parameters["pid_gains"].default,
        dtype=float,
    )
    if (
        pid_gains.shape != (3,)
        or not np.all(np.isfinite(pid_gains))
        or np.any(pid_gains < 0)
    ):
        raise ValueError("PID gains must contain three finite nonnegative values")

    duration = float(args.duration)
    if not np.isfinite(duration) or duration < 0.01:
        raise ValueError("Cartesian duration must be finite and at least 0.01 seconds")
    csv_path = getattr(args, "reference_csv", None)
    csv_reference = None
    reference_manifest = None
    if csv_path is not None:
        csv_path = Path(csv_path).expanduser().resolve()
        csv_bytes = csv_path.read_bytes()
        csv_reference = CartesianCSVReference.from_csv(csv_path)
        duration = float(np.ceil(csv_reference.duration_s * 100 - 1e-10) / 100)
        family = "waypoints"
        reference_manifest = {
            "family": "irregular_waypoints",
            "times_s": csv_reference.times.tolist(),
            "positions_m": csv_reference.positions.tolist(),
        }
        reference_description = {
            "kind": "custom_csv",
            "source": str(csv_path),
            "sha256": hashlib.sha256(csv_bytes).hexdigest(),
            "duration_s": csv_reference.duration_s,
            "maximum_axis_offsets_mm": (
                1000 * polynomial_axis_extrema(csv_reference)
            ).tolist(),
            "interpolation": "original C2 quintic Hermite interpolation; not clipped online",
        }
    else:
        family = args.reference
        if family not in (
            "ellipse",
            "multisine",
            "chirp",
            "waypoints",
            "complex",
            "sine",
            "quintic",
        ):
            raise ValueError("Unsupported Cartesian reference family")
        reference_description = {
            "kind": family,
            "reference_seed": int(args.seed),
            "duration_s": duration,
        }

    planned_outputs = (
        "results.json",
        "learned.npz",
        "pid.npz",
        "neutral.npz",
        "tracking.png",
        "pressures.png",
        "frozen-policy.json",
        "reference-manifest.json",
    )
    input_paths = {policy_path.resolve()}
    if csv_path is not None:
        input_paths.add(csv_path.resolve())
    if any((output / name).resolve() in input_paths for name in planned_outputs):
        raise ValueError(
            "Output files must not overwrite the input policy or reference"
        )
    output.mkdir(parents=True, exist_ok=True)
    case = sealed.TipCase(
        name=f"colab-{family}-{int(args.seed)}",
        family=family,
        reference_seed=int(args.seed),
        domain_seed=int(args.seed),
        duration_s=duration,
    )
    traces, records = {}, []
    columns = _cartesian_trace_columns(plant)
    for kind in ("learned", "pid", "neutral"):
        trace_path = output / f"{kind}.npz"
        if plant == "four":
            metrics = four.run_case(
                case,
                policy.parameters,
                policy.jacobian_m_per_psi,
                kind=kind,
                pid_gains=tuple(pid_gains),
                reference_manifest=reference_manifest,
                trace_path=trace_path,
            )
            with np.load(trace_path, allow_pickle=False) as archive:
                trace = archive["trace"].copy()
        else:
            with _cartesian_csv_reference(sealed, csv_reference):
                metrics, trace = sealed.run_case(
                    case,
                    policy.parameters,
                    policy.jacobian_m_per_psi,
                    kind=kind,
                    retain=True,
                    pid_gains=tuple(pid_gains),
                )
            np.savez_compressed(trace_path, trace=trace, columns=np.asarray(columns))
        if trace.ndim != 2 or not len(trace) or not np.all(np.isfinite(trace)):
            raise RuntimeError(
                "The original Cartesian runner returned an invalid trace"
            )
        traces[kind] = trace
        metrics["trace"] = str(trace_path)
        records.append(metrics)
        print(
            f"{kind}: 3D RMSE={metrics['rmse_mm']:.4f} mm; "
            f"completed={metrics['completed']}; reported faults={metrics['faults']}",
            flush=True,
        )
    for other in ("pid", "neutral"):
        common = min(len(traces["learned"]), len(traces[other]))
        np.testing.assert_array_equal(
            traces["learned"][:common, :4], traces[other][:common, :4]
        )
    if policy_path.read_bytes() != policy_bytes:
        raise RuntimeError("The frozen policy changed during evaluation")
    if csv_path is not None and csv_path.read_bytes() != csv_bytes:
        raise RuntimeError("The CSV reference changed during evaluation")

    figure_paths = _plot_cartesian_comparison(traces, plant, output)
    report = {
        "task": "3D Cartesian tip-position tracking",
        "action": action,
        "plant": plant,
        "algorithm": "cartesian_cross_entropy_episode_policy_search",
        "device": "cpu",
        "policy": str(policy_path),
        "frozen_policy_sha256": hashlib.sha256(policy_bytes).hexdigest(),
        "policy_metadata": policy_document.get("metadata", {}),
        "reference": reference_description,
        "case": asdict(case),
        "reference_axis_limits_mm": (1000 * sealed.AXIS_LIMITS_M).tolist(),
        "pid_gains": pid_gains.tolist(),
        "pid_gain_source": "saved policy metadata"
        if recorded_gains is not None
        else "original runner defaults; not retuned on this example",
        "trace_columns": columns,
        "control_hz": 100,
        "startup_included": True,
        "matching_reference_and_domain": True,
        "no_online_training_or_selection": True,
        "results": records,
        "plots": {"tracking": str(figure_paths[0]), "pressures": str(figure_paths[1])},
        "interpretation": "One matched simulation case, not the full held-out validation suite. "
        "Positions are millimetre offsets from settled home. Learned controller uses preview; "
        "PID uses current reference position and analytic velocity. Cartesian position and "
        "velocity are ideal simulator measurements. No hardware or universal-tracking claim.",
    }
    (output / "frozen-policy.json").write_bytes(policy_bytes)
    (output / "reference-manifest.json").write_text(
        json.dumps(
            {
                **reference_description,
                "case": asdict(case),
                "csv_interpolation": reference_manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    _display_cartesian_outputs(figure_paths)
    print(f"Cartesian results saved to {output}", flush=True)
    return report


# %% SECTION 9 — PPO train/evaluate/notebook progress orchestration
"""PPO entry point inlined by the standalone Colab exporter.

All robot, reference, reward, safety, observation-history, and PPO mathematics
come from the embedded original project. This section only orchestrates runs
and notebook-friendly outputs; it does not replace the simulation model.
"""


def _run_ppo(args, runtime_root):
    """Run original bend-angle PID/PPO routines after bundle activation."""
    import base64
    import csv
    import html
    import json
    import os
    import time
    from dataclasses import asdict, replace
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    import numpy as np
    from course_project.evaluation import rollout
    from course_project.experiment import (
        SimulationExperimentConfig,
        build_pid_controller,
        build_policy_encoder,
        build_tracking_environment,
    )
    from course_project.progress import TrainingProgressLogger
    from course_project.rl.devices import resolve_device
    from course_project.rl.ppo import (
        ObservationHistory,
        PPOConfig,
        PPOPolicyController,
        load_ppo_checkpoint,
        save_ppo_checkpoint,
        train_ppo,
    )
    from course_project.visualization import RolloutVideoRecorder, save_rollout_plot
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    action = str(args.action)
    if action not in {"demo", "train", "evaluate"}:
        raise ValueError("PPO action must be demo, train, or evaluate")
    if args.video and (not np.isfinite(args.fps) or not 0 < args.fps <= 100):
        raise ValueError(
            "video fps must be positive and no greater than the 100 Hz control rate"
        )
    if action == "evaluate" and args.policy is None:
        raise ValueError("PPO evaluation requires --policy /path/to/ppo_policy.zip")

    device = resolve_device(args.device)
    model = None
    metadata = {}
    saved_path = None
    training_result = None
    display_api = None
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

        shell = get_ipython()
        if shell is not None and getattr(shell, "kernel", None) is not None:
            display_api = (HTML, display)
    except ImportError:
        pass
    policy_path = (
        None if args.policy is None else Path(args.policy).expanduser().resolve()
    )
    default_policy_path = output / "ppo_policy.zip"
    if action == "demo" and policy_path is None and default_policy_path.is_file():
        policy_path = default_policy_path
    if action == "train" and policy_path is not None:
        raise ValueError(
            "--policy is for demo/evaluate; train starts a fresh PPO model"
        )
    if policy_path is not None:
        if not policy_path.is_file():
            raise FileNotFoundError(f"PPO policy was not found: {policy_path}")
        if policy_path.suffix.lower() != ".zip":
            raise ValueError(
                "PPO policies use the original project's .zip checkpoint format"
            )
        model, metadata = load_ppo_checkpoint(policy_path, device=device)
        saved_path = policy_path

    if model is None:
        simulation_config = SimulationExperimentConfig(
            action_mode=args.mode,
            control_hz=100.0,
            episode_duration_s=args.duration,
            seed=args.seed,
            reference_kind=args.reference,
            amplitude_deg=args.amplitude_deg,
            frequency_hz=args.frequency_hz,
        )
    else:
        if "simulation_config" not in metadata or "ppo_config" not in metadata:
            raise ValueError(
                "PPO checkpoint is missing its original simulation/deployment settings"
            )
        saved_simulation = SimulationExperimentConfig(**metadata["simulation_config"])
        # A learned policy's actuator layout cannot be changed at deployment.
        # Common target arguments may change the test, not the model interface.
        simulation_config = replace(
            saved_simulation,
            episode_duration_s=args.duration,
            seed=args.seed,
            reference_kind=args.reference,
            amplitude_deg=args.amplitude_deg,
            frequency_hz=args.frequency_hz,
        )
        if args.mode != saved_simulation.action_mode:
            print(
                "Loaded PPO uses its saved actuator layout "
                f"{saved_simulation.action_mode}; --mode is used for fresh training/demo only."
            )

    def atomic_json(path, value):
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=".json-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def save_policy_atomically(current_model, path, value):
        temporary = None
        try:
            with NamedTemporaryFile(
                dir=path.parent, prefix=".ppo-", suffix=".zip", delete=False
            ) as stream:
                temporary = Path(stream.name)
            save_ppo_checkpoint(current_model, temporary, value)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return path

    print(
        f"PPO workflow: action={action}, requested device={args.device}, selected device={device}"
    )
    print(
        f"Task: signed bend-angle tracking; mode={simulation_config.action_mode}; "
        f"reference={simulation_config.reference_kind}; duration={simulation_config.episode_duration_s:g}s"
    )
    if action == "train":
        if default_policy_path.exists():
            raise FileExistsError(
                f"A PPO model already exists at {default_policy_path}; choose a fresh --output directory"
            )
        ppo_config = PPOConfig(
            rollout_steps=args.rollout_steps,
            batch_size=args.batch_size,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            device=device,
            seed=args.seed,
        )
        training_config = {
            **asdict(ppo_config),
            "total_steps": args.steps,
            "random_steps": 0,
        }
        progress = TrainingProgressLogger(
            output / "training-progress",
            metadata={
                "algorithm": "ppo",
                "simulation_config": asdict(simulation_config),
                "training_config": training_config,
                "device": device,
            },
        )
        live_handle = None
        last_display = -float("inf")
        last_sample = {"step": 0, "target_deg": None, "actual_deg": None}

        def show_progress(force=False):
            nonlocal live_handle, last_display
            if display_api is None or (
                not force and time.monotonic() - last_display < 5.0
            ):
                return
            last_display = time.monotonic()
            label = (
                f"PPO training with exploration: step {last_sample['step']:,} / {args.steps:,}. "
                "These are training measurements, not held-out policy accuracy."
            )
            if last_sample["actual_deg"] is not None:
                label += (
                    f" Current target {last_sample['target_deg']:.2f}°, "
                    f"bend {last_sample['actual_deg']:.2f}°."
                )
            contents = "<p>" + html.escape(label) + "</p>"
            if progress.plot_path.is_file():
                encoded = base64.b64encode(progress.plot_path.read_bytes()).decode(
                    "ascii"
                )
                contents += f'<img alt="Recorded PPO training curves" style="max-width:100%" src="data:image/png;base64,{encoded}">'
            element = display_api[0](contents)
            if live_handle is None:
                live_handle = display_api[1](element, display_id=True)
            else:
                live_handle.update(element)

        def report(event, payload):
            progress(event, payload)
            if event == "episode":
                print(
                    f"episode={len(progress.episodes)} step={payload['step']} "
                    f"length={payload['length']} return={payload['return']:.4f}",
                    flush=True,
                )
            elif event == "update":
                metrics = payload.get("metrics", {})
                print(
                    f"PPO rollout update step={payload['step']} "
                    f"policy_loss={metrics.get('policy_gradient_loss', float('nan')):.5g} "
                    f"value_loss={metrics.get('value_loss', float('nan')):.5g}",
                    flush=True,
                )
            show_progress()

        def on_step(step, observation):
            progress.on_step(step, observation)
            last_sample["step"] = step
            try:
                target = float(np.rad2deg(observation.reference.position))
                actual = float(np.rad2deg(observation.bend_angle))
                if not np.isfinite([target, actual]).all():
                    raise ValueError("nonfinite display sample")
                last_sample["target_deg"], last_sample["actual_deg"] = target, actual
            except (AttributeError, TypeError, ValueError, OverflowError):
                last_sample["target_deg"] = last_sample["actual_deg"] = None
            show_progress()

        training_env = build_tracking_environment(simulation_config)
        try:
            encoder = build_policy_encoder(training_env)
            model, training_result = train_ppo(
                training_env,
                encoder,
                args.steps,
                ppo_config,
                callback=report,
                on_step=on_step,
            )
            progress.finish(training_result)
            metadata = {
                "algorithm": "ppo",
                "simulation_config": asdict(simulation_config),
                "encoding_manifest": encoder.manifest(),
                "history_manifest": ObservationHistory(
                    encoder, ppo_config.history_steps, ppo_config.history_stride
                ).manifest(),
                "ppo_config": asdict(ppo_config),
                "training_config": training_config,
                "training_result": asdict(training_result),
                "progress_dir": str(progress.output_dir),
                "standalone_export": True,
            }
            saved_path = save_policy_atomically(model, default_policy_path, metadata)
            atomic_json(output / "ppo_training_metadata.json", metadata)
            show_progress(force=True)
        finally:
            training_env.close()
        print(f"Saved PPO model: {saved_path}")
    elif model is None:
        print(
            "No pretrained PPO policy was provided. This demo runs PID and neutral hold only; "
            "it does not demonstrate learned PPO tracking. Use --action train to train PPO."
        )

    def make_controller(environment, controller_name):
        if controller_name == "PPO":
            encoder = build_policy_encoder(environment)
            expected = metadata.get("encoding_manifest")
            if expected is not None and expected != encoder.manifest():
                raise ValueError(
                    "evaluation does not match the saved PPO observation/action contract"
                )
            current_config = PPOConfig(**{**metadata["ppo_config"], "device": device})
            history = ObservationHistory(
                encoder, current_config.history_steps, current_config.history_stride
            )
            expected_history = metadata.get("history_manifest")
            if expected_history is not None and expected_history != history.manifest():
                raise ValueError(
                    "evaluation does not match the saved PPO observation-history contract"
                )
            return PPOPolicyController(model, encoder, current_config)
        if controller_name == "PID":
            return build_pid_controller(environment)
        neutral = environment.plant.neutral_action.copy()
        return lambda observation: neutral.copy()

    # Independent, freshly reset plants use exactly the same target and horizon.
    # If the primary controller stops early, comparisons use that actual horizon.
    names = (
        ["PPO", "PID", "Neutral hold"] if model is not None else ["PID", "Neutral hold"]
    )
    results = {}
    matched_steps = None
    for name in names:
        environment = build_tracking_environment(simulation_config)
        try:
            controller = make_controller(environment, name)
            settings = (
                {"duration_s": simulation_config.episode_duration_s}
                if matched_steps is None
                else {"steps": matched_steps}
            )
            results[name] = rollout(environment, controller, **settings)
            if matched_steps is None:
                matched_steps = len(results[name].samples)
        finally:
            environment.close()
        print(
            f"{name}: bend RMSE={results[name].metrics.angle_rmse_deg:.4f}°; samples={len(results[name].samples)}"
        )

    primary_name = names[0]
    primary = results[primary_name]
    primary_times = np.asarray([sample.time for sample in primary.samples])
    primary_targets = np.asarray([sample.reference_angle for sample in primary.samples])
    matches = {
        name: bool(
            np.array_equal(primary_times, [sample.time for sample in result.samples])
            and np.array_equal(
                primary_targets, [sample.reference_angle for sample in result.samples]
            )
        )
        for name, result in results.items()
    }
    comparison = (
        results.get("PID") if primary_name == "PPO" and matches.get("PID") else None
    )
    tracking_path = save_rollout_plot(
        primary,
        output / "ppo_tracking.png",
        title=(
            "Frozen PPO evaluation"
            if model is not None
            else "PID baseline — no trained PPO policy"
        ),
        comparison=comparison,
    )
    figure = Figure(figsize=(11, 6), constrained_layout=True)
    FigureCanvasAgg(figure)
    angle_axis, error_axis = figure.subplots(2, 1, sharex=True)
    angle_axis.plot(
        primary_times, np.rad2deg(primary_targets), "k--", label="Target", linewidth=1.3
    )
    colors = {"PPO": "#2464a5", "PID": "#c5771e", "Neutral hold": "#808890"}
    for name, result in results.items():
        times = np.asarray([sample.time for sample in result.samples])
        actual = np.rad2deg([sample.bend_angle for sample in result.samples])
        errors = np.rad2deg([sample.error for sample in result.samples])
        label = f"{name}: RMSE {result.metrics.angle_rmse_deg:.3f}°"
        if not matches[name]:
            label += " (shortened horizon)"
        angle_axis.plot(times, actual, color=colors[name], label=label)
        error_axis.plot(times, errors, color=colors[name], label=name)
        csv_path = output / (name.lower().replace(" ", "_") + "_rollout.csv")
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "time_s",
                    "target_deg",
                    "bend_deg",
                    "error_deg",
                    "out_of_plane_deg",
                    *[
                        f"pressure_{i}_psi"
                        for i in range(len(result.samples[0].applied_action))
                    ],
                ]
            )
            for sample in result.samples:
                writer.writerow(
                    [
                        sample.time,
                        np.rad2deg(sample.reference_angle),
                        np.rad2deg(sample.bend_angle),
                        np.rad2deg(sample.error),
                        np.rad2deg(sample.out_of_plane_angle),
                        *sample.applied_action.tolist(),
                    ]
                )
    angle_axis.set_ylabel("Bend angle (degrees)")
    angle_axis.legend(fontsize=8)
    error_axis.set_ylabel("Target − actual (degrees)")
    error_axis.set_xlabel("Simulated time (seconds)")
    error_axis.axhline(0, color="#808890", linewidth=0.7)
    error_axis.legend(fontsize=8)
    for axis in (angle_axis, error_axis):
        axis.grid(alpha=0.25)
    figure.suptitle("Deterministic bend-angle evaluation (not Cartesian tip tracking)")
    comparison_path = output / "ppo_comparison.png"
    figure.savefig(comparison_path, dpi=150)
    figure.clear()

    video_path = None
    video_error = None
    if args.video:
        video_environment = build_tracking_environment(simulation_config)
        try:
            with RolloutVideoRecorder(
                output / "ppo_evaluation.mp4",
                control_hz=simulation_config.control_hz,
                fps=args.fps,
            ) as recorder:
                rollout(
                    video_environment,
                    make_controller(video_environment, primary_name),
                    steps=len(primary.samples),
                    on_sample=recorder.on_sample,
                )
            video_path = str((output / "ppo_evaluation.mp4").resolve())
        # Optional rendering failures must not discard a trained policy or metrics.
        except Exception as error:  # noqa: BLE001
            video_error = f"{type(error).__name__}: {error}"
            print(f"Optional video could not be rendered: {video_error}")
        finally:
            video_environment.close()

    summary = {
        "algorithm": "ppo" if model is not None else "pid_and_neutral_baselines_only",
        "action": action,
        "task": "signed_bend_angle_tracking",
        "device": None if model is None else str(model.device),
        "selected_neural_device": device,
        "source_runtime": str(Path(runtime_root).resolve()),
        "simulation_config": asdict(simulation_config),
        "policy": None if saved_path is None else str(saved_path),
        "training_result": None if training_result is None else asdict(training_result),
        "evaluation": {
            name: {
                **result.metrics.as_dict(),
                "total_reward": result.total_reward,
                "terminated": bool(result.terminated),
                "truncated": bool(result.truncated),
                "matched_primary_reference_and_horizon": matches[name],
            }
            for name, result in results.items()
        },
        "artifacts": {
            "tracking_plot": str(tracking_path),
            "comparison_plot": str(comparison_path),
            "video": video_path,
            "video_error": video_error,
        },
        "interpretation": (
            "Evaluation is deterministic. Same seeded target, fresh plants, matched horizons where reported. "
            "Training and testing use the requested target; use a different seed for a held-out phase test. "
            "Short runs and finite losses do not establish converged PPO tracking."
        ),
    }
    atomic_json(output / "ppo_summary.json", summary)
    if display_api is not None:
        from IPython.display import Image, Video, display

        display(Image(filename=str(comparison_path)))
        if video_path is not None:
            display(Video(filename=video_path, embed=True, width=640))
    return summary



# %% SECTION 10 — Optional observed-motion video (no fake or interpolated poses)
class _CartesianVideo:
    def __init__(self, args):
        self.args = args
        self.original = self.first_plant = self.writer = None
        self.frames = 0
        self.deadline = None

    def __enter__(self):
        from course_project.plants import SoftArmPlant

        self.original = SoftArmPlant.step
        capture = self

        def observed_step(plant, command):
            result = capture.original(plant, command)
            if capture.first_plant is None:
                capture.first_plant = plant
            if plant is capture.first_plant:
                observation = (
                    result.observation if hasattr(result, "observation") else result
                )
                # SoftArmPlant.step returns ArmObservation, not an env StepResult.
                if capture.deadline is None:
                    capture.deadline = observation.time
                if observation.time + 1e-9 >= capture.deadline:
                    capture._frame(plant, observation)
                    capture.deadline += 1.0 / capture.args.fps
            return result

        SoftArmPlant.step = observed_step
        return self

    def _frame(self, plant, observation):
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw

        if self.writer is None:
            self.writer = imageio.get_writer(
                str(Path(self.args.output) / "cartesian_evaluation.mp4"),
                fps=self.args.fps,
                codec="libx264",
                pixelformat="yuv420p",
            )
        frame = Image.fromarray(plant.render_frame(width=640, height=480)).copy()
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 640, 45), fill=(18, 24, 32))
        draw.text(
            (12, 8),
            f"Actual simulated Cartesian controller | t={observation.time:.2f} s",
            fill=(245, 245, 245),
        )
        draw.text(
            (12, 25),
            "Frozen learned policy; unchanged MuJoCo pressure dynamics",
            fill=(220, 225, 235),
        )
        import numpy as np

        self.writer.append_data(np.asarray(frame))
        self.frames += 1

    def __exit__(self, *exception):
        from course_project.plants import SoftArmPlant

        if self.original is not None:
            SoftArmPlant.step = self.original
        if self.writer is not None:
            self.writer.close()
        self.first_plant = None


# %% SECTION 11 — Standalone physics self-test and deployment manifest
def _self_test(runtime, output):
    import mujoco
    import numpy as np
    from course_project.experiment import (
        SimulationExperimentConfig,
        build_policy_encoder,
        build_tracking_environment,
    )
    from soft_robotic_arm import RobotCalibration, build_arm_xml

    calibration = RobotCalibration.load()
    xml = build_arm_xml(calibration.make_arm_config())
    if xml != _CANONICAL_MJCF_XML:
        raise RuntimeError(
            "Canonical XML snapshot differs from the embedded measured model"
        )
    model = mujoco.MjModel.from_xml_string(xml)
    if model.nq != 15 or model.nv != 15:
        raise RuntimeError("Unexpected arm degrees of freedom")
    checks = []
    for mode, count in (
        ("calibrated_three", 3),
        ("segments_four", 4),
        ("pouches_twenty", 20),
    ):
        env = build_tracking_environment(
            SimulationExperimentConfig(
                action_mode=mode,
                settle_time_s=0.1,
                episode_duration_s=0.1,
                reference_kind="complex",
            )
        )
        try:
            observation = env.reset()
            encoder = build_policy_encoder(env)
            for _ in range(3):
                observation = env.step(env.plant.neutral_action).observation
                if not np.isfinite(encoder.encode(observation)).all():
                    raise RuntimeError("Nonfinite encoded observation")
            if env.action_size != count:
                raise RuntimeError("Wrong actuator dimensions")
            checks.append(
                {
                    "mode": mode,
                    "actions": count,
                    "observation_dim": encoder.observation_dim,
                }
            )
        finally:
            env.close()
    result = {
        "standalone_self_test": "passed",
        "nq": model.nq,
        "nv": model.nv,
        "mujoco_version": mujoco.__version__,
        "model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "origins": _assert_embedded_origins(runtime),
        "modes": checks,
        "embedded_files": len(_EMBEDDED_FILES),
        "bundle_id": _BUNDLE_ID,
    }
    (output / "self-test.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)
    return result


# %% SECTION 12 — Configuration and one-file entry point
def _parser():
    parser = argparse.ArgumentParser(
        description="Self-contained MuJoCo Cartesian CEM and angle PPO project"
    )
    parser.add_argument(
        "--controller", choices=("cartesian", "ppo"), default="cartesian"
    )
    parser.add_argument(
        "--action", choices=("demo", "train", "evaluate"), default="demo"
    )
    parser.add_argument(
        "--plant", choices=("four", "sealed"), default="four", help="Cartesian layout"
    )
    parser.add_argument(
        "--mode",
        choices=("segments_four", "calibrated_three", "pouches_twenty"),
        default="segments_four",
        help="PPO actuator layout",
    )
    parser.add_argument(
        "--reference",
        choices=(
            "ellipse",
            "sine",
            "multisine",
            "complex",
            "quintic",
            "chirp",
            "waypoints",
        ),
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        help="Optional Cartesian CSV with time_s,x_mm,y_mm,z_mm",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=20.0,
        help="Demo/evaluation/PPO horizon; CEM training retains its original cohorts",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--policy", type=Path, help="Optional Cartesian JSON or trained PPO ZIP"
    )
    parser.add_argument(
        "--output", type=Path, help="Fresh output directory; default is unique"
    )
    parser.add_argument(
        "--steps", type=int, default=4096, help="PPO training control steps"
    )
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument(
        "--amplitude-deg", type=float, default=4.0, help="Bend-angle target bound"
    )
    parser.add_argument("--frequency-hz", type=float, default=0.08)
    parser.add_argument(
        "--device",
        default="auto",
        help="PPO: auto = CUDA > Metal > CPU, or cpu/cuda[:N]/mps",
    )
    parser.add_argument(
        "--generations", type=int, default=2, help="CEM training generations"
    )
    parser.add_argument(
        "--population",
        type=int,
        default=6,
        help="CEM candidate policies per generation",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="CEM CPU worker processes"
    )
    parser.add_argument(
        "--video", action="store_true", help="Optional real simulated-arm MP4"
    )
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument(
        "--render-backend", choices=("auto", "egl", "osmesa", "glfw"), default="auto"
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="Fail rather than install absent dependencies",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Quick model/calibration/import check, not policy training",
    )
    return parser


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main(argv=None):
    if sys.version_info < (3, 11):
        raise RuntimeError("This project requires Python 3.11 or newer")
    parser = _parser()
    args = parser.parse_args(argv)
    args.reference = args.reference or (
        "ellipse" if args.controller == "cartesian" else "complex"
    )
    if not math.isfinite(args.duration) or args.duration < 0.01 or args.seed < 0:
        parser.error(
            "duration must be finite and at least .01 s; seed must be nonnegative"
        )
    if not math.isfinite(args.fps) or not 0 < args.fps <= 100:
        parser.error("fps must be finite and in (0,100]")
    if args.controller == "ppo" and args.reference not in {
        "sine",
        "multisine",
        "complex",
        "quintic",
    }:
        parser.error("Angle PPO references: sine, multisine, complex, quintic")
    if args.controller == "ppo" and args.reference_csv is not None:
        parser.error(
            "--reference-csv is for Cartesian tip tracking, not bend-angle PPO"
        )
    if args.action == "train" and args.policy is not None:
        parser.error(
            "Training starts a new policy; --policy is for demo/evaluate, not resume"
        )
    if args.controller == "cartesian" and args.video and args.action == "train":
        parser.error("Train the Cartesian policy first, then evaluate it with --video")
    if args.controller == "cartesian" and args.population < 3:
        parser.error("CEM population must be at least 3")
    if args.output is None:
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        args.output = (
            Path.cwd()
            / f"soft_arm_{args.controller}_{args.action}_{stamp}_{time.time_ns() % 1000000:06d}"
        )
    args.output = args.output.expanduser().resolve()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a fresh --output directory to preserve earlier results")
    _ensure_dependencies(args.controller, install=not args.no_install, video=args.video)
    backend = _configure_rendering(args.video, args.render_backend)
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".matplotlib-cache"))
    runtime = _activate_embedded_runtime()
    origins = _assert_embedded_origins(runtime)
    print(
        f"Embedded MuJoCo runtime ready: {len(_EMBEDDED_FILES)} files; backend={backend}",
        flush=True,
    )
    print(
        "Original source/model code is embedded; the working directory needs only this .py file.",
        flush=True,
    )
    if args.self_test:
        return _self_test(runtime, args.output)
    print("Selected workflow:", args.controller, args.action, flush=True)
    if args.controller == "cartesian":
        print(
            "Cartesian CEM/physics use CPU; GPU acceleration applies to the PPO neural network.",
            flush=True,
        )
        if args.video:
            with _CartesianVideo(args) as recording:
                result = _run_cartesian(args, runtime)
            result["video"] = str(args.output / "cartesian_evaluation.mp4")
            result["video_frames"] = recording.frames
        else:
            result = _run_cartesian(args, runtime)
    else:
        result = _run_ppo(args, runtime)
    manifest = {
        "controller": args.controller,
        "action": args.action,
        "bundle_id": _BUNDLE_ID,
        "render_backend": backend,
        "arguments": vars(args),
        "module_origins": origins,
        "source_hashes": _SOURCE_HASHES,
        "outputs": result,
    }
    (args.output / "run-manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_value, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Results saved in:", args.output, flush=True)
    # %run executes in the kernel, making the following displays notebook-native.
    try:
        from IPython import get_ipython
        from IPython.display import Image, Video, display

        if get_ipython() is not None:
            if args.controller == "ppo" and args.action != "train":
                display(Image(filename=str(args.output / "ppo_comparison.png")))
            for video in args.output.glob("*.mp4"):
                display(Video(filename=str(video), embed=True))
    except ImportError:
        pass
    return result


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        RuntimeError,
        OSError,
        ImportError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from error
