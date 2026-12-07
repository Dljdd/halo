import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('v','/tmp/ledgerpe-v2-anonymous-verify.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
PLAN=Path('/tmp/ledgerpe-v2-hf-evaluation-upload-snapshot-r2/plan.json')
SOURCE=PLAN.parent/'files'
REV='a'*40

def fixture():
    plan,_=v.plan_at(PLAN)
    info={'sha':REV,'private':False,'siblings':[{'rfilename':name,'size':row['bytes'],'blobId':row['git_blob_sha1']} for name,row in plan['files'].items()]+[{'rfilename':'.gitattributes','size':0,'blobId':v.hashlib.sha1(b'blob 0\0').hexdigest()}]}
    def fetch(url,maximum):
        if '/api/' in url:return json.dumps(info).encode()
        name=unquote(url.split('/resolve/'+REV+'/')[1])
        raw=b'' if name=='.gitattributes' else (SOURCE/name).read_bytes()
        assert len(raw)<=maximum
        return raw
    return plan,info,fetch

class Tests(unittest.TestCase):
    def test_exact122file_fake_anonymous_roundtrip_and_byte_hashes(self):
        plan,_,fetch=fixture()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'new';result=v.download(PLAN,REV,out,fetch)
            self.assertEqual(result['status'],'passed');self.assertEqual(len(result['files']),122)
            for name,row in plan['files'].items():self.assertEqual(v.sha((out/'payload'/name).read_bytes()),row['sha256'])
            self.assertFalse(result['authorization_headers'])
    def test_wrong_public_revision_private_or_extra_file_is_refused(self):
        plan,info,_=fixture()
        for mode in ('revision','private','extra','hash','size'):
            value=copy.deepcopy(info)
            if mode=='revision':value['sha']='b'*40
            elif mode=='private':value['private']=True
            elif mode=='extra':value['siblings'].append({'rfilename':'unexpected.bin','size':0})
            elif mode=='hash':value['siblings'][0]['blobId']='0'*40
            else:value['siblings'][0]['size']+=1
            with self.assertRaises(ValueError):v.remote_files(value,REV,plan['files'])
    def test_corrupt_payload_cannot_pass_download_receipt(self):
        _,_,fetch=fixture()
        def corrupt(url,maximum):
            raw=fetch(url,maximum)
            return b'X'+raw[1:] if url.endswith('/README.md') else raw
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'new'
            with self.assertRaises(ValueError):v.download(PLAN,REV,out,corrupt)
            self.assertEqual(json.loads((out/'anonymous-download-review.json').read_text())['status'],'failed')
    def test_modified_snapshot_or_nonimmutable_revision_refused_before_network(self):
        with tempfile.TemporaryDirectory() as d:
            changed=Path(d)/'plan.json';changed.write_bytes(PLAN.read_bytes()+b' ')
            with self.assertRaises(ValueError):v.plan_at(changed)
            with self.assertRaises(ValueError):v.download(PLAN,'main',Path(d)/'new',lambda *_:self.fail('network was called'))
    def test_corrupt_download_is_rejected_before_offline_execution(self):
        _,_,fetch=fixture()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'new';v.download(PLAN,REV,out,fetch)
            (out/'payload/README.md').write_text('changed')
            with patch.object(v.subprocess,'run',side_effect=AssertionError('must not execute')):
                with self.assertRaises(ValueError):v.check(out,Path('/workspace/halo-private'),'b'*40,Path(d)/'check')

if __name__=='__main__':unittest.main()
