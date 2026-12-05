package com.pricepredictor.connector;

import java.util.Set;

/**
 * What the worker's system properties say, read once at start-up.
 *
 * @param agentMixSpec   the raw {@code draft.agent.mix} value
 * @param setCode        the one set every draft uses, or null for a random one per draft
 * @param externalAgents the agent names routed through the pick side-channel
 * @param requiredAgent  the label every pod must carry, or null for none
 */
record DraftWorkerConfig(
        String agentMixSpec, String setCode, Set<String> externalAgents,
        String requiredAgent) {

    static DraftWorkerConfig fromProperties() {
        return new DraftWorkerConfig(
                WorkerProperties.require(DraftWorkerMain.AGENT_MIX),
                WorkerProperties.optional(DraftWorkerMain.SET).orElse(null),
                Set.copyOf(WorkerProperties.listProperty(DraftWorkerMain.EXTERNAL_AGENTS)),
                WorkerProperties.optional(DraftWorkerMain.REQUIRED_AGENT).orElse(null));
    }

    /**
     * The configured mix, every label of it and the required agent known, so a
     * misspelt label fails the run at start rather than at every pick of the
     * drafter that carries it.
     *
     * @throws ToolMain.Exit with {@link ExitCode#BAD_CONFIG}, the label named
     */
    AgentMix knownMix() {
        AgentMix mix;
        try {
            mix = AgentMix.parse(agentMixSpec);
            DraftAgent.requireKnown(mix.labels(), externalAgents);
        } catch (IllegalArgumentException e) {
            throw ToolMain.badConfig("-D" + DraftWorkerMain.AGENT_MIX + " " + e.getMessage());
        }
        requireKnownRequiredAgent();
        return mix;
    }

    private void requireKnownRequiredAgent() {
        if (requiredAgent == null || requiredAgent.isBlank()) {
            return;
        }
        try {
            DraftAgent.requireKnown(java.util.List.of(requiredAgent), externalAgents);
        } catch (IllegalArgumentException e) {
            throw ToolMain.badConfig("-D" + DraftWorkerMain.REQUIRED_AGENT + " " + e.getMessage());
        }
    }
}
