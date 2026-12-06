import inspect
import json
import os
from pathlib import Path

from competition.ledgerpay.modal_smoke import billing_evidence

os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
import modal

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
ENVIRONMENT = {"PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat:/inputs", "VLLM_SERVER_DEV_MODE": "0", "PYTHONDONTWRITEBYTECODE": "1"}
PROBE = r'''
import json, os, shutil, site, subprocess, sys, sysconfig
from pathlib import Path

payload = {"bootstrap_executable": sys.executable, "bootstrap_version": list(sys.version_info[:3]),
           "path": os.environ.get("PATH"), "site_packages": site.getsitepackages(),
           "purelib": sysconfig.get_path("purelib"), "platlib": sysconfig.get_path("platlib"),
           "which": {name: shutil.which(name) for name in ("python", "python3", "python3.12", "pip", "pip3")}}
code = "import sys,json,site,importlib.metadata as m; print('VERSION_JSON='+json.dumps({'version':list(sys.version_info[:3]),'executable':sys.executable,'prefix':sys.prefix,'path':sys.path,'site_packages':site.getsitepackages(),'sitecustomize':getattr(sys.modules.get('sitecustomize'),'__file__',None),'modal_version':m.version('modal')}))"

def command(arguments, environment=None):
    try:
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=35, env=environment)
        return {"arguments": arguments[:2], "returncode": result.returncode,
                "stdout": result.stdout[-8192:], "stderr": result.stderr[-8192:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"arguments": arguments[:2], "error_type": type(exc).__name__}

payload["commands"] = [command(["python", "--version"]), command(["python3", "--version"]),
                       command(["python3", "-c", code]), command(["python", "-c", code])]
payload["binary_paths"] = []
for candidate in ("/usr/bin/python", "/usr/bin/python3", "/usr/local/bin/python", "/usr/local/bin/python3"):
    path = Path(candidate)
    payload["binary_paths"].append({"path":candidate,"exists":path.exists(),"is_symlink":path.is_symlink(),"resolved":str(path.resolve())})
if payload["which"]["python"] is None and payload["which"]["python3"]:
    directory = Path("/tmp/halo-python-probe/bin")
    directory.mkdir(parents=True)
    (directory / "python").symlink_to(payload["which"]["python3"])
    environment = {**os.environ, "PATH": str(directory) + ":" + os.environ.get("PATH", "")}
    payload["temporary_alias_test"] = command(["python", "-c", code], environment)
print("HALO_PYTHON_PROBE_JSON="+json.dumps(payload, sort_keys=True))
'''


def main():
    assert modal.__version__ == "1.7.0"
    required = {"image", "app", "cpu", "memory", "timeout", "block_network"}
    if not required <= inspect.signature(modal.Sandbox.create).parameters.keys():
        raise RuntimeError("Sandbox SDK contract unsupported; no launch")
    billing_evidence(Path("/local/ledgerpay-modal-billing-evidence-eval20.json"), "dylanmoraes1502")
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != "dylanmoraes1502":
        raise RuntimeError("Wrong authenticated workspace; no launch")
    image = (modal.Image.from_registry(IMAGE, platform="linux/amd64").entrypoint([])
             .run_commands("python3 -m pip install --no-cache-dir 'modal==1.7.0'").env(ENVIRONMENT))
    app = modal.App("ledgerpay-serving-python-probe")
    result = {"workspace": workspace.name, "gpu": False, "volumes": False, "image": IMAGE,
              "resources": {"cpu": 1, "memory_mib": 4096, "timeout_seconds": 180}, "sandbox_count": 1}
    sandbox = None
    try:
        with app.run():
            result["app_id"] = app.app_id
            sandbox = modal.Sandbox.create("python3", "-S", "-c", PROBE, image=image, app=app,
                                           cpu=(1.0, 1.0), memory=(4096, 4096), timeout=180,
                                           block_network=True, include_oidc_identity_token=False)
            result["sandbox_id"] = sandbox.object_id
            sandbox.wait()
            stdout, stderr = sandbox.stdout.read(), sandbox.stderr.read()
            result["returncode"] = sandbox.returncode
            marker = "HALO_PYTHON_PROBE_JSON="
            line = next((line for line in stdout.splitlines() if line.startswith(marker)), None)
            if line is not None:
                result["probe"] = json.loads(line[len(marker):])
            else:
                result["probe_output_missing"] = True
                result["stdout_tail"] = stdout[-8192:]
            result["stderr_tail"] = stderr[-8192:]
    except Exception as exc:
        result["error_type"] = type(exc).__name__
        raise
    finally:
        if sandbox is not None:
            sandbox.terminate()
        Path("/local/ledgerpay-serving-python-probe.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"app_id": result.get("app_id"), "sandbox_id": result.get("sandbox_id"), "returncode": result.get("returncode"), "which": result.get("probe", {}).get("which")}))


if __name__ == "__main__":
    main()
