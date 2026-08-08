/**
 * State 5 — resolution (absorbs escalated / dormant / closure)
 */
import type { StateDefinition } from "./index";

export const resolution: StateDefinition = {
  name: "resolution",

  behaviour:
    "Close with a disposition — paid_closed, escalated (legal / DNC / abuse / " +
    "severe hardship / disputes / zcm_timeout), or dormant (7-day timeout, " +
    "disengagement, graceful close). Terminal, except dormant wake-up.",

  variance: {
    ladders: [
      {
        key: "closure_flow",
        name: "Closure flow",
        description:
          "Confirm the disposition, then hand off or close. No recursion " +
          "beyond dormant wake-up.",
        recursive: false,
        rungs: [
          {
            rung: 1,
            key: "confirm_disposition",
            goal: "Confirm how the conversation closes.",
            detail:
              "paid_closed (payment confirmed), escalated (with reason code), " +
              "or dormant (with wake-up path).",
            maxLoops: 1,
            onDecline: "route",
            onAccept: "descend",
          },
          {
            rung: 2,
            key: "handoff_or_close",
            goal: "Execute the handoff or the graceful close.",
            detail:
              "Escalations use the handoff template for the reason code; " +
              "dormancy closes with a door-left-open message and a scheduled " +
              "follow-up.",
            maxLoops: 1,
            onDecline: "exit_ladder",
            onAccept: "exit_ladder",
          },
        ],
      },
    ],
    routing: [
      {
        when: "dormant wake-up (borrower replies after dormancy)",
        target: "intent_discovery",
        note: "May re-enter at intent_discovery, hardship_understanding, or negotiation with full prior context — pick by the wake-up signal.",
      },
      {
        when: "dormant wake-up on a hardship signal",
        target: "hardship_understanding",
      },
      {
        when: "dormant wake-up on a clear willingness signal",
        target: "negotiation",
      },
      {
        when: "zcm_timeout while awaiting human handoff",
        target: "resolution",
        disposition: "escalated",
        escalationReason: "zcm_timeout",
      },
    ],
    loopLimits: {},
    handoffTemplates: {
      legal_threat:
        "Formal handoff: acknowledge the borrower's position, state that the account is being referred to the legal/human team, and stop all collection messaging.",
      do_not_contact:
        "Formal handoff: confirm the do-not-contact request, state that outbound messaging will cease, and route the account to the human team.",
      abuse:
        "Formal handoff: disengage respectfully and route the account to the human team; no further automated messaging.",
      severe_hardship:
        "Support handoff: acknowledge the hardship, route the account to the hardship-support team, and share available assistance channels.",
      dispute:
        "Formal handoff: acknowledge the dispute, pause collection activity, and route the account for verification by the human team.",
      zcm_timeout:
        "Handoff: the human team did not respond in time; apologize for the delay and confirm the account remains queued for human follow-up.",
      repeated_refusal:
        "Formal handoff: acknowledge the borrower's decision and route the account to the human team for further handling.",
    },
  },

  style: {
    tonality: "Brief and respectful.",
    maxSentences: 2,
    languageRules:
      "Formal handoff language for escalations; door-left-open tone for " +
      "dormancy. No new asks in this state.",
    profileAdjustments: [
      {
        profile: "escalated",
        adjustment: "Strictly formal; no negotiation language remains.",
      },
      {
        profile: "dormant",
        adjustment: "Warm and open-ended; make re-engagement easy.",
      },
    ],
  },

  tools: ["escalate_to_human", "schedule_follow_up", "get_borrower_profile"],
};
