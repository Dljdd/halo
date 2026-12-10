# Native observer companion — source only

The active `PROBE.py` and `SYNTHETIC.py` have source hygiene changes: standard
library imports are at the top, import order and formatting follow the release
configuration, and the two optional verified frontend imports remain deferred.
Their narrow `PLC0415` comments keep model-free observer checks independent of an
installed competition frontend. Every function and all non-import module ASTs
match the exact R8 helper sources. The active input document pins these changed
helper bytes and all 34 current frontend files; this is a new source cohort, not a
claim that R8 executed it.

Actual R8 component, envelope and controller bytes remain separately preserved in
`release-evidence/public-native-r8/`. That execution used the public ECR digest
through a Modal Sandbox with a metadata-only `ENTRYPOINT[]` override. It is not a
bare-image, GPU or serving-process claim. `reference.zip` contains the byte-exact
R1 and actually executed R8 helper/input/contract snapshots, including the original
R8 probe hash `479dc6e22dc6f3e7cea4245f3cdc9f08c2b2d3425f4391546f90cd031a59d647`.
The top `historical-component.json` is the unchanged expected scientific cohort,
not a fresh execution result.

The observer still requires actual live callable code to equal independently
compiled exact pinned installed-module bytes under the current Python, qualname
and first line. Compilation never executes the module. Typed immutable
CodeType-tree hashes avoid marshal intern flags; historical marshal values remain
diagnostic-only. Source-only tests reject changed code, constants, source and
expected-source pins. All original vendor version, installed-source, real-call,
decoder and native checks remain in the probe.

`../historical-public42.zip` preserves all 43 original public evaluator source and
metadata files as archival duplicates; its closed inventory pins every byte.
`reference.zip` and its inventory likewise preserve all 10 R1/R8 reference files.
These archives do not supply active evaluation or grading code. `archives.py`
checks the externally pinned descriptor, whole ZIP, closed file roster, each
member hash and safe plain-file paths before returning bytes or extracting into a
fresh directory outside this assembly. No reference code is imported in place.

Run the three model-free checks from the source root:

```sh
python -B native-public/check_archives.py
python -B native-public/check_observer.py
python -B native-public/check_contract.py
```

Each emits one JSON document followed by a newline. The archive check exercises
byte-deterministic reconstruction and tamper/path rejection. The observer check
compares the five K utility ASTs and rejects altered callable/source fixtures.
The contract check verifies both historical and current 34-file inventories,
the original R1-to-R8 observer delta, active helper AST equivalence, unchanged
native validator/public consumer ASTs, and byte-exact native claims and schema.
They neither import native packages nor call `PROBE.execute`, models or providers.

The input document retains intended container paths. A future execution must use
explicit relocated paths, fresh outputs and exact source/asset pins. The active
`proof-contract.json` is an expected-output contract and records historical R8
pins separately. No new native execution was performed for this cleanup.
