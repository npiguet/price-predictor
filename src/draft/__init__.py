"""The draft agent: a policy over the cards of the current pack and a critic, trained by
imitation, by reinforcement learning on a recorded corpus, or online against Forge.

``domain`` is what a draft is, ``application`` what each command does, ``infrastructure``
the files, the Java workers and the command line. The package builds on ``sealed``, which
never imports it.
"""
