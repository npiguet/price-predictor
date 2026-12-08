# November 26, 2026 — Gen-3 review fixes coordination

**TL;DR:** I spent the day coordinating Claude and its subagents through the
gen-3 review fixes while my collection ran. The real decisions were about
face-down cards and whether the model should hide information.

I mostly acted as the person answering questions while Claude coordinated
subagents through the review-fix plan. Most of the commits came from those
subagents, so the diary only covers the points where I had to decide something.

The first was B55, where some face-down cards' real-face lines came through
with `active: null` instead of `false`. I asked Claude for more detail. When it
tried to find a matching record in the new pilot, I said that was unlikely to
work and that it should already have the details in context. It did: 22 of
about 31,300 real-face lines were affected, roughly 0.07%. I decided not to
touch the reader, because changing it could break other things for such a rare
case. I chose to fix the collector instead, scheduled at the end, and not to
re-run the current collection runs just for that.

That led to the G05d question about adding a face-down card's real subtypes. I
said the model should only know about the face-down side when the card belongs
to the point-of-view player, and chose option (b). I then asked whether the
model had always been meant to hide information, since gen-1. Claude checked
the specs and found that every generation had been omniscient. I confirmed
that the collection was always meant to be omniscient, but the model itself
was not. I put the point-of-view idea into gen-4 as a note. I told Claude to do
G05d (b) now, since it only touches the reader and not the Java code. When
that came back needing a call, I picked the "marked" version and folded it
into B55.

Later I questioned Claude's report of "12 processes and 2 supervisors", since I
had started one supervisor with 6 workers. It was right to check: the extras
were launcher stubs for the real interpreter and the six JVMs.

Near the end I asked Claude to put its open question to me again with more
context. It was whether to start J03 and the code-health block now or wait for
the collection to finish. I paused the collection, saying I would resume it
later, and told Claude I did not care what went first as long as it got done.
I asked it to prepare the rest of the plan, update the handoff and give me a
resume prompt, so I could `/clear` and continue from a fresh session.
