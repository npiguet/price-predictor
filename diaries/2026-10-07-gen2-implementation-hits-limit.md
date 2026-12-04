# October 7, 2026 — Gen-2 implementation hits limit

**TL;DR:** I started `/speckit.implement` on feature 024 and Claude fanned the
work out to parallel agents, two of which used the Fable model I had ruled out.
Then the session limit hit and three tracks died mid-work.

In the evening I ran the implement command. Claude did the Python foundation
itself, then launched four agents at once: one for the Java converter track
and three forks for the tokenizer, curation and training tracks. The Java
converter and the Python tokenizer and training tracks finished. The
tokenizer track settled that `Choices$` stays a whole label list only on
charm-style APIs and is a selector elsewhere, so it splits normally there. The
training track removed the old fixed encoder noise, added the covariance
noise, the value head and option-row embeddings, and wired in the verdict and
created-objects heads, which had no caller before.

Claude then launched the evaluation, collector and knowledge-probe tracks. At
20:21 I asked whether it had used Fable, because Fable is off limits and
Claude must stick to Opus. It had: the Java converter track and the Java
collector track were launched on Fable. The answer never came, because the
session limit hit right then. The evaluation, collector and knowledge-probe
agents all died on the rate limit (the knowledge-probe agent while checking a
suspiciously low 4% join rate). Nothing I wrote that day changed the plan; the
remaining work waits on the limit reset.
