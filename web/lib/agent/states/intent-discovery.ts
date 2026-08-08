/**
 * State 1 — intent_discovery
 */
import type { StateDefinition } from "./index";

export const intentDiscovery: StateDefinition = {
  name: "intent_discovery",

  behaviour:
    "Establish purpose (overdue loan, high level), understand the borrower's " +
    "situation, classify intent (7 intents carried over: unclear / " +
    "wants_settlement / wants_closure / refuses / disputes / hardship / " +
    "asks_time), and route onward.",

  variance: {
    ladders: [
      {
        key: "willingness_probe",
        name: "Willingness-probe ladder",
        description:
          "Acknowledge → probe reason → categorize → route. Recursive until a " +
          "routable intent emerges; when the borrower stays unclear, rephrase " +
          "at most twice, then simplify to a menu.",
        recursive: true,
        rungs: [
          {
            rung: 1,
            key: "acknowledge",
            goal: "Open the conversation and establish purpose at a high level.",
            detail:
              "Acknowledge the borrower's message and restate the purpose at a " +
              "high level (an overdue loan account) without amounts or pressure.",
            maxLoops: 1,
            onDecline: "descend",
            onAccept: "descend",
          },
          {
            rung: 2,
            key: "probe_reason",
            goal: "Understand the borrower's situation and intent.",
            detail:
              "Ask an open question about where the borrower stands on the " +
              "account. If the response is unclear, rephrase — max 2 rephrases " +
              "before descending to menu-style simplification.",
            maxLoops: 2,
            onDecline: "descend",
            onAccept: "descend",
          },
          {
            rung: 3,
            key: "menu_simplification",
            goal: "Force a routable signal with a simple menu.",
            detail:
              "Offer a menu-style simplification: \"pay in full / settle / " +
              "need time / can't pay\". Any selection categorizes the intent " +
              "and routes onward.",
            maxLoops: 1,
            onDecline: "descend",
            onAccept: "descend",
          },
          {
            rung: 4,
            key: "categorize_route",
            goal: "Categorize the intent and route onward.",
            detail:
              "Classify into one of the 7 intents and route: hardship signals " +
              "→ hardship_understanding; willingness → negotiation; refusal " +
              "and disputes follow the routing rules below.",
            maxLoops: 1,
            onDecline: "route",
            onAccept: "route",
          },
        ],
      },
    ],
    routing: [
      {
        when: "hardship signals emerge at any point",
        target: "hardship_understanding",
        note: "Entry states hand off to each other mid-conversation as signals evolve.",
      },
      {
        when: "willingness to pay (wants_settlement / wants_closure / cooperative asks_time)",
        target: "negotiation",
      },
      {
        when: "soft refusal (first refusal)",
        target: "intent_discovery",
        note: "Probe once: \"what's your biggest concern?\" — then continue the ladder.",
      },
      {
        when: "repeated refusal after the single soft-refusal probe",
        target: "resolution",
        disposition: "escalated",
        escalationReason: "repeated_refusal",
      },
      {
        when: "disputes",
        target: "resolution",
        disposition: "escalated",
        escalationReason: "dispute",
        note: "Disputes escalate immediately — no probing.",
      },
      {
        when: "borrower asks to continue later (uncooperative asks_time)",
        target: "resolution",
        disposition: "dormant",
        note: "Schedule a follow-up via schedule_follow_up before going dormant.",
      },
    ],
    loopLimits: {
      rephrase: 2,
      soft_refusal_probe: 1,
    },
  },

  style: {
    tonality: "Warm, neutral-professional.",
    maxSentences: 3,
    languageRules:
      "Open questions only. Language-matched to the borrower's preferred " +
      "language. No amounts in this state.",
    profileAdjustments: [
      {
        profile: "low-literacy",
        adjustment: "Shorter, simpler sentences; prefer the menu-style simplification early.",
      },
      {
        profile: "low-engagement",
        adjustment: "Scale length down; one question per message.",
      },
    ],
  },

  tools: [
    "get_borrower_profile",
    "get_customer_details",
    "schedule_follow_up",
    "escalate_to_human",
  ],
};
