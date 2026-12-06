import inspect
import json
import os
from pathlib import Path

from competition.ledgerpay.modal_evaluate import IMAGE
from competition.ledgerpay.modal_smoke import billing_evidence
from competition.ledgerpay.serve_evaluate import server_command
from competition.ledgerpay.training_preflight import MODEL

os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
import modal

ENVIRONMENT = {"PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat:/inputs", "VLLM_SERVER_DEV_MODE": "0", "PYTHONDONTWRITEBYTECODE": "1"}
EXACT_ARGUMENTS = server_command(MODEL, MODEL)[3:]
PROBE = r'''
import importlib.metadata, json, re, subprocess, sys

arguments = json.loads(sys.argv[1])
parse_code = r"""
import json,sys,traceback
try:
    from vllm.entrypoints.launchers.cli_args import make_arg_parser,validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    parser=make_arg_parser(FlexibleArgumentParser(description='Bounded exact serving argument probe'))
    result=parser.parse_args(json.loads(sys.argv[1]))
    validate_parsed_serve_args(result)
    print('ARGPARSE_JSON='+json.dumps({'parsed':True,'model':result.model,'host':result.host,'port':result.port,'default_chat_template_kwargs':result.default_chat_template_kwargs}))
except BaseException as exc:
    print('ARGPARSE_JSON='+json.dumps({'parsed':False,'exception_type':type(exc).__name__,'exit_code':getattr(exc,'code',None)}))
    traceback.print_exc()
    sys.exit(2)
"""

def sanitize(value):
    value=re.sub(r'(?i)\bBearer\s+[^\s]+','Bearer [REDACTED]',value)
    value=re.sub(r'(?i)(https?://[^\s\"\'<>?]+)\?[^\s\"\'<>]*',r'\1?[REDACTED]',value)
    return value[-32768:]

commands = [
    ('entrypoint_import',[sys.executable,'-c',"import vllm.entrypoints.openai.api_server; print('ENTRYPOINT_IMPORT_OK')"]),
    ('entrypoint_help',[sys.executable,'-m','vllm.entrypoints.openai.api_server','--help']),
    ('exact_argument_parse',[sys.executable,'-c',parse_code,json.dumps(arguments)]),
]
payload={'exact_server_arguments':arguments,'engine_started':False,'model_downloads_attempted':False,'commands':[]}
for phase,command in commands:
    try:
        result=subprocess.run(command,capture_output=True,text=True,timeout=45)
        row={'phase':phase,'returncode':result.returncode,'stdout_tail':sanitize(result.stdout),'stderr_tail':sanitize(result.stderr)}
        marker='ARGPARSE_JSON='
        for line in result.stdout.splitlines():
            if line.startswith(marker):
                row['argparse_result']=json.loads(line[len(marker):])
        payload['commands'].append(row)
    except (OSError,subprocess.TimeoutExpired) as exc:
        payload['commands'].append({'phase':phase,'error_type':type(exc).__name__})
print('HALO_CLI_PROBE_JSON='+json.dumps(payload,sort_keys=True))
'''


def main():
    if modal.__version__ != "1.7.0" or not {"image","app","cpu","memory","timeout","block_network"} <= inspect.signature(modal.Sandbox.create).parameters.keys():
        raise RuntimeError("Unsupported Sandbox contract; no launch")
    billing_evidence(Path("/local/ledgerpay-modal-billing-evidence-eval20.json"), "dylanmoraes1502")
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != "dylanmoraes1502":
        raise RuntimeError("Wrong workspace; no launch")
    image = (modal.Image.from_registry(IMAGE, platform="linux/amd64").entrypoint([])
             .run_commands('if ! command -v python >/dev/null 2>&1; then ln -s "$(command -v python3)" /usr/local/bin/python; fi',
                           "python3 -m pip install --no-cache-dir 'modal==1.7.0'").env(ENVIRONMENT))
    app = modal.App("ledgerpay-serving-cli-probe")
    result = {"workspace":workspace.name,"gpu":False,"volumes":False,"network_blocked":True,
              "sandbox_count":1,"image":IMAGE,"resources":{"cpu":1,"memory_mib":8192,"timeout_seconds":180}}
    sandbox=None
    try:
        with app.run():
            result['app_id']=app.app_id
            sandbox=modal.Sandbox.create('python3','-S','-c',PROBE,json.dumps(EXACT_ARGUMENTS),image=image,app=app,
                                         cpu=(1.0,1.0),memory=(8192,8192),timeout=180,block_network=True,
                                         include_oidc_identity_token=False)
            result['sandbox_id']=sandbox.object_id
            sandbox.wait()
            stdout,stderr=sandbox.stdout.read(),sandbox.stderr.read()
            result['returncode']=sandbox.returncode
            marker='HALO_CLI_PROBE_JSON='
            line=next((line for line in stdout.splitlines() if line.startswith(marker)),None)
            if line:
                result['probe']=json.loads(line[len(marker):])
            else:
                result['stdout_tail']=stdout[-32768:]
            result['stderr_tail']=stderr[-32768:]
    except Exception as exc:
        result['error_type']=type(exc).__name__
        raise
    finally:
        if sandbox is not None:
            sandbox.terminate()
        Path('/local/ledgerpay-serving-cli-probe.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'app_id':result.get('app_id'),'sandbox_id':result.get('sandbox_id'),'phases':[{key:row.get(key) for key in ('phase','returncode','argparse_result','error_type')} for row in result.get('probe',{}).get('commands',[])]}))


if __name__=='__main__':
    main()
