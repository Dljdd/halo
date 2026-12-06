# Exact mixed training-source audit

The combined source is the byte-for-byte concatenation of the original 600
training trajectories and the filtered 479 primitive trajectories. Its SHA256 is
`7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f`:
4,727,979 bytes, 1,079 distinct case IDs and 2,518 decision targets. No source row
was regenerated, replaced, deduplicated or reordered.

The unchanged case-group split uses seed 42 and 216 validation cases. Independent
hash-sort and original-line checks reproduce 863 training cases with 2,011 targets
and 216 validation cases with 507 targets. Case-ID and exact decision-prefix
intersections are zero. Validation omits the source action `match_deposit`, which
is present in the training split; this fixed split was retained.

The two training components share one original structural signature and two
supplemental signatures under the frozen aa7e normalizer, involving 200 legacy
cases and six primitive cases. Identifiers and exact source rows do not intersect.
This mixture intentionally reuses known teaching primitives and families. The
1,079 unique IDs count rows, rather than 1,079 independent causal problems. The
case-disjoint validation set supports known-family teacher-forced CE only; it is
not structurally independent or evidence of final-task generalization.

Final-data clearance is separate. The bound c197 audit cleared all 600 original
TRAIN cases and all 479 retained primitive cases against the same frozen final
pool under the same identifier, original and supplemental signatures. The paired
source-binding receipt pins the exact original 600 and primitive 479 source hashes.
Those unchanged components' zero intersections therefore compose for their exact
union. The prior receipt's `prior_overlap` fields compare each prior dataset with
the final pool; they do not assert zero overlap between the training components.
The separate `complete-old600-audit.json` concerns old EVAL600, so it is not the
basis for this TRAIN600 clearance.

This audit used only training histories and existing aggregate receipts. It did
not load final examples or gold, invoke a scenario generator, score a model, call
an API or launch a remote job. Only hashes were read from final-freeze metadata.
The underlying frozen signature helper was imported without loading final data.
The blind, unchanged final 72 remains the unseen-composition gate.

`audit_train_union.py` is the exact executed read-only auditor. It uses the
existing normalizer in
`competition/artifacts/ledgerpay-primitive-curriculum-62001-audit/semantic_structure.py`
and the existing trajectory/split helpers. Raw training rows and final fixtures
are excluded from this archive. TRAIN collision IDs and split IDs are metadata.
The source paths in the auditor identify the local immutable preparation inputs.
No Arrow export, native collator proof, training launch, model gain or candidate
selection is established by this data-integrity receipt.
