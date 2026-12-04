# October 10, 2026 — Stage 3 collection babysitting

**TL;DR:** The gen-2 stage-3 collection kept getting disrupted by memory
pressure and a computer crash. I ended up running the driver script myself and
tuning its worker count to the machine.

The Claude Code memory-pressure reaper killed the background driver twice. Each
time the collection degraded: the old worker kept being targeted for recycling
and no new Forge JVM could start, though the data written stayed fine. I did not
set the environment variable that disables the reaper. I told Claude to kill
what was still alive and give me a command to run myself, then asked for it in
PowerShell form. Claude pointed out that a plain bash in PowerShell resolves to
WSL's bash, so the command names Git's bash.exe explicitly. I also had trouble
killing the WSL process, and Claude identified it as the WSL VM and shut it
down with wsl --shutdown.

I restarted the collection manually and asked Claude to move it to 8 workers
and the shorter 3,150-row target for the full-strength run. Later I saw a
parent Python process at 6 GB. Claude checked and found the collection
supervisor was small, at 18 MB and a 613 MB peak. The big process was Stable
Diffusion WebUI Forge Neo, which I had launched. That ran at about 550 matches
an hour with 8 workers, faster than Claude's estimate.

My computer then crashed at 14:54, with the depleted run 36 rows short of its
9,860 target. Claude checked that both sealed files ended on complete lines,
that the last shards validated, and removed a stale lock. When I started and
stopped the script again, Claude noticed the second start had left 26 rows that
would have been filed into the full-strength run on the next start. They came
from the depleted pool, which excludes the held-out cards, so that would have
contaminated the full-strength data. Claude filed them by hand and made the
script record which run is current. I also asked it to drop to 6 workers
because of memory pressure from other tasks.

At 22:04 I asked for 12 workers again and started the full-strength run. The
script kept printing a harmless file-not-found warning, caused by a redirect
order Claude then fixed. Full-strength was moving at about 9 matches a minute,
so roughly 6 hours for its 3,150 rows.
