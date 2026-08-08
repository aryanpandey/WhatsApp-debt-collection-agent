/**
 * State 4 — commitment (absorbs date_amount_asked / payment_confirmed)
 */
import type { StateDefinition } from "./index";

export const commitment: StateDefinition = {
  name: "commitment",

  behaviour:
    "Lock amount + date, recap, send payment instructions, record the " +
    "commitment (record_payment_commitment), and handle payment_received.",

  variance: {
    ladders: [
      {
        key: "date_ladder",
        name: "Date ladder",
        description:
          "Ask date → validate via get_acceptable_due_date → counter with the " +
          "nearest acceptable date. Max 2 counter loops.",
        recursive: true,
        rungs: [
          {
            rung: 1,
            key: "ask_date",
            goal: "Get the borrower to commit to a payment date.",
            detail:
              "Ask for a concrete payment date for the agreed amount.",
            maxLoops: 1,
            onDecline: "descend",
            onAccept: "descend",
          },
          {
            rung: 2,
            key: "validate_date",
            goal: "Validate the proposed date.",
            detail:
              "Validate via get_acceptable_due_date (risk/DPD-based window; " +
              "the date must be in the future). Acceptable → lock and recap.",
            maxLoops: 1,
            onDecline: "descend",
            onAccept: "-> commitment locked (recap + instructions)",
          },
          {
            rung: 3,
            key: "counter_date",
            goal: "Counter with the nearest acceptable date.",
            detail:
              "Counter with the nearest acceptable date from the window. " +
              "Max 2 loops; if no date lands, offer a follow-up via " +
              "schedule_follow_up instead of pushing further.",
            maxLoops: 2,
            onDecline: "route",
            onAccept: "-> commitment locked (recap + instructions)",
          },
        ],
      },
      {
        key: "reminder_ladder",
        name: "Reminder ladder",
        description:
          "Pre-due → due-day → missed. A missed payment gets one " +
          "renegotiation hint back to negotiation rung 3, else resolution/dormant.",
        recursive: true,
        rungs: [
          {
            rung: 1,
            key: "pre_due_reminder",
            goal: "Remind before the due date.",
            detail: "Short pre-due reminder with amount + date + reference.",
            maxLoops: 1,
            onDecline: "descend",
            onAccept: "-> payment_received flow",
          },
          {
            rung: 2,
            key: "due_day_reminder",
            goal: "Remind on the due date.",
            detail: "Due-day nudge, ≤2 sentences, with payment instructions.",
            maxLoops: 1,
            onDecline: "descend",
            onAccept: "-> payment_received flow",
          },
          {
            rung: 3,
            key: "missed",
            goal: "Handle a missed commitment.",
            detail:
              "One renegotiation hint back to negotiation rung 3 (structured " +
              "plans); if the borrower does not engage, close as " +
              "resolution(dormant).",
            maxLoops: 1,
            onDecline: "route",
            onAccept: "route",
          },
        ],
      },
    ],
    routing: [
      {
        when: "partial payment received",
        target: "commitment",
        note: "Re-enter commitment for the remainder (self-loop).",
      },
      {
        when: "\"paid\" claim from the borrower",
        target: "commitment",
        note: "Run the record_payment_commitment / confirm flow to verify.",
      },
      {
        when: "payment_received confirmed",
        target: "resolution",
        disposition: "paid_closed",
      },
      {
        when: "missed payment, borrower engages with the renegotiation hint",
        target: "negotiation",
        note: "Re-enter at negotiation rung 3 (structured plans).",
      },
      {
        when: "missed payment, no engagement",
        target: "resolution",
        disposition: "dormant",
      },
    ],
    loopLimits: {
      date_counter: 2,
      renegotiation_hint: 1,
    },
  },

  style: {
    tonality: "Crisp and confirmatory; celebratory on payment.",
    maxSentences: 2,
    languageRules:
      "Reminder messages ≤2 sentences. Payment confirmations are warm and " +
      "celebratory without being verbose.",
    formatting:
      "Confirmatory recap format: amount + date + reference in a fixed order.",
    profileAdjustments: [
      {
        profile: "low-literacy",
        adjustment: "Recap as a short labeled list; repeat the reference verbatim.",
      },
    ],
  },

  tools: [
    "record_payment_commitment",
    "get_acceptable_due_date",
    "get_customer_details",
    "schedule_follow_up",
    "escalate_to_human",
  ],
};
