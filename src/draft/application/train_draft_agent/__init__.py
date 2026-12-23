"""Training the draft agent, from imitation to online self-play.

Three commands, a subpackage each, and importing one loads none of the others:

- ``imitation``: ``train-draft-agent`` (gen-1);
- ``rl``: ``train-draft-agent-rl`` (gen-2);
- ``online``: ``train-draft-agent-online`` (gen-3).

``_examples`` and ``_schedule`` are what the three share, and nothing outside this
folder uses them.
"""
