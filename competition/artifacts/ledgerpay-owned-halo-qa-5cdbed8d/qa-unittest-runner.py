"""Run every owned unittest and retain machine-readable native/skip outcomes."""
import json,sys,unittest
from pathlib import Path
loader=unittest.TestLoader()
suite=loader.discover("competition/ledgerpay/tests",pattern="test*.py",top_level_dir=".")
count=suite.countTestCases()
result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
torch=sys.modules.get("torch")
metadata={"discovered_test_count":count,"tests_run":result.testsRun,"successful":result.wasSuccessful(),
 "failures":[{"test":test.id(),"traceback":trace} for test,trace in result.failures],
 "errors":[{"test":test.id(),"traceback":trace} for test,trace in result.errors],
 "skipped":[{"test":test.id(),"reason":reason} for test,reason in result.skipped],
 "expected_failures":[{"test":test.id(),"traceback":trace} for test,trace in result.expectedFailures],
 "unexpected_successes":[test.id() for test in result.unexpectedSuccesses],"loader_errors":loader.errors,
 "cuda_initialized":bool(torch and torch.cuda.is_initialized())}
Path(sys.argv[1]).write_text(json.dumps(metadata,indent=2,sort_keys=True)+"\n")
raise SystemExit(0 if metadata["successful"] and not metadata["cuda_initialized"] else 1)
