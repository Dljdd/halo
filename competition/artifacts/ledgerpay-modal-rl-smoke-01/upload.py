"""Archive the verified RL smoke privately; never change repository visibility."""
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

repository = 'dylowisp/ledgerpay-gemma4-halo-rl-smoke'
stage = Path('/local/ledgerpay-private-rl-smoke-stage')
result = {'repository': repository, 'purpose': 'private_fresh_base_RL2_resume_smoke_storage', 'public_upload': False, 'checked_at_utc': datetime.now(UTC).isoformat()}
try:
    local = {str(path.relative_to(stage)): path for path in stage.rglob('*') if path.is_file()}
    assert local and all(not path.is_symlink() for path in stage.rglob('*'))
    api = HfApi()
    assert api.whoami()['name'] == 'dylowisp'
    try:
        info = api.model_info(repository)
        assert info.private is True
        assert {entry.rfilename for entry in info.siblings} <= {'.gitattributes'}, 'Archive repository must be empty before this first upload'
    except RepositoryNotFoundError:
        api.create_repo(repository, repo_type='model', private=True)
    assert api.model_info(repository).private is True
    commit = api.upload_folder(repo_id=repository, repo_type='model', folder_path=str(stage), commit_message='Archive private fresh-base Halo offline GRPO smoke and resume state')
    info = api.model_info(repository, revision=commit.oid, files_metadata=True)
    assert info.private is True and api.model_info(repository).private is True
    assert api.whoami()['name'] == 'dylowisp'
    remote = {entry.rfilename: entry for entry in info.siblings}
    assert set(remote) - {'.gitattributes'} == set(local)
    files = {}
    for name, path in local.items():
        data, entry = path.read_bytes(), remote[name]
        digest = hashlib.sha256(data).hexdigest()
        if entry.lfs:
            assert entry.lfs.sha256 == digest
        else:
            assert entry.blob_id == hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        files[name] = {'bytes':len(data), 'sha256':digest}
    result.update(uploaded=True, private=True, revision=commit.oid, remote_integrity_verified=True, files=files, primary_candidate=False, quality_gain_claimed=False)
except Exception as exc:
    result.update(uploaded=False, error_type=type(exc).__name__, http_status=getattr(getattr(exc,'response',None),'status_code',None))
Path('/local/ledgerpay-private-rl-smoke-upload.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({key: result[key] for key in result if key != 'files'},indent=2))
