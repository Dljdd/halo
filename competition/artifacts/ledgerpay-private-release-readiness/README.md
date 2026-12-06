# Private submission review packet

The manifest, one-page summary, writeup and X draft are prepared for participant
review. All four proposed Hugging Face assets remain private; the public fork
has no work branch and no X post has been made. `final_review` remains false.

The selected model improves canonical task success from 37/216 to 63/216 while
required settlements regress from 86/207 to 82/207 and unsupported certainty rises
from 46 to 55. The separate clean-checkout measurement reproduces those points.
There are 72 unique incidents and 24 anatomy questions, each repeated three times.
This is a research prototype, with no production-reliability claim.

Targeted native tests and owned Ruff checks passed at the unchanged runtime.
The broader Halo conventions gate remains failed; its reports and the unresolved
GPT-OSS bf16 cosine assertion remain linked in the manifest. Public anonymous
access is unverified while assets are private.

packet.json binds the five review files and exact private asset revisions. The
stored RL reward groups can be recovered using human-docs/ledgerpay-rl-recovery.md,
so the original historical dataset and unselected checkpoints need not become
public for that route. Old direct-download commands still require those assets.

The competition judges one submission per track: the last public commit on the
named branch at cutoff. Final review requires a public writeup, public model and
data, a real X-post URL, and matching final code in the public fork. The GitHub
App observes pushed branches about every 30 minutes. The website currently shows
Dec 1–13 without an exact verified cutoff time; the internal target remains
December 10. No publication authorization is recorded in this packet.
