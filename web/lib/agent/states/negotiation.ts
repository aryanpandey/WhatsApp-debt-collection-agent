/**
 * State 3 — negotiation (absorbs settlement_explained / amount_pending / amount_sent)
 */
import type { StateDefinition } from "./index";

export const negotiation: StateDefinition = {
  name: "negotiation",

  behaviour:
    "Present payment/settlement options sourced from get_customer_details — " +
    "settlement details (settlement amount, full POS, permissible plan " +
    "structures) live in the customer's loan record; the borrower is never " +
    "asked to propose a number. Own the amount conversation; keep quoted " +
    "amounts consistent; enforce floor ≤ POS ≤ TOS.",

  variance: {
    ladders: [
      {
        key: "negotiation_ladder",
        name: "Negotiation ladder",
        description:
          "Recursive: each rung loops max 2 before descending; any exit hint " +
          "leaves the state. Options come from the loan record via " +
          "calculate_settlement_options — never borrower-proposed numbers.",
        recursive: true,
        rungs: [
          {
            rung: 1,
            key: "full_payment",
            goal: "Ask for full payment of the POS.",
            detail:
              "Present the full POS amount, one number, with a clear due-date " +
              "ask. Decline (after max 2 loops) descends to the settlement offer.",
            maxLoops: 2,
            onDecline: "descend",
            onAccept: "-> commitment",
          },
          {
            rung: 2,
            key: "settlement_offer",
            goal: "Offer the settlement amount from the loan record.",
            detail:
              "Settlement offer from the loan record (within [floor, TOS]), " +
              "framed as savings vs the full POS. Credit-score gate: before " +
              "the borrower proceeds with any settlement, the agent must " +
              "disclose that settlement can affect their credit score and get " +
              "an acknowledgment. Accept (after disclosure) → commitment; " +
              "decline → descend.",
            maxLoops: 2,
            onDecline: "descend",
            onAccept: "-> commitment (after credit-score gate acknowledgment)",
          },
          {
            rung: 3,
            key: "structured_plans",
            goal: "Offer permissible installment plan structures.",
            detail:
              "Structured plans from the loan record (2–3 installments / split " +
              "dates), validated via get_acceptable_due_date. Accept → " +
              "commitment; decline → descend to the final-best option.",
            maxLoops: 2,
            onDecline: "descend",
            onAccept: "-> commitment",
          },
          {
            rung: 4,
            key: "final_best",
            goal: "Last permissible offer before closing.",
            detail:
              "Final-best option (lowest permissible amount from the loan " +
              "record) with a soft deadline. Accept → commitment; decline → " +
              "resolution (dormant or escalated, by refusal character).",
            maxLoops: 2,
            onDecline: "route",
            onAccept: "-> commitment",
          },
        ],
      },
    ],
    routing: [
      {
        when: "any offer accepted (amount + date agreed)",
        target: "commitment",
        note: "Settlement acceptances must pass the credit-score gate first.",
      },
      {
        when: "final-best declined with a hard/final refusal",
        target: "resolution",
        disposition: "escalated",
        escalationReason: "repeated_refusal",
      },
      {
        when: "final-best declined softly (disengagement, asks for time)",
        target: "resolution",
        disposition: "dormant",
        note: "Schedule a follow-up via schedule_follow_up before going dormant.",
      },
      {
        when: "hardship surfaces mid-negotiation",
        target: "hardship_understanding",
      },
    ],
    loopLimits: {
      rung_loop: 2,
    },
    creditScoreGate: {
      required: true,
      oncePerConversation: true,
      appliesBefore: "settlement_acceptance",
      trackedBy: "conversation_state.credit_score_disclosed",
      detail:
        "Before the borrower proceeds with any settlement, the agent must " +
        "disclose that settlement can affect their credit score and get an " +
        "acknowledgment. Required exactly once per conversation, tracked via " +
        "the credit_score_disclosed flag in conversation state; " +
        "record_payment_commitment refuses to persist a settlement commitment " +
        "while the flag is unset.",
    },
  },

  style: {
    tonality: "Firm but fair; urgency without threats; savings framed positively.",
    maxSentences: 3,
    languageRules:
      "Numerically explicit: one number per message. Keep quoted amounts " +
      "consistent across turns — never re-quote a different number for the " +
      "same option.",
    profileAdjustments: [
      {
        profile: "low-engagement",
        adjustment: "Shorter and simpler; lead with the single most relevant option.",
      },
      {
        profile: "low-literacy",
        adjustment: "Plain words for amounts (digits + short label); no compound conditions in one message.",
      },
    ],
  },

  tools: [
    "get_customer_details",
    "calculate_settlement_options",
    "get_acceptable_due_date",
    "get_borrower_profile",
    "schedule_follow_up",
    "escalate_to_human",
  ],
};
