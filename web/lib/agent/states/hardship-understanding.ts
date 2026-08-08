/**
 * State 2 — hardship_understanding
 */
import type { StateDefinition } from "./index";

export const hardshipUnderstanding: StateDefinition = {
  name: "hardship_understanding",

  behaviour:
    "Empathy-first exploration of the hardship — nature (job loss / medical / " +
    "business / family), severity (temporary vs severe), realistic capacity, " +
    "and timeline to recovery. Route: manageable hardship with some capacity " +
    "→ negotiation with adjusted posture (structured plans first); temporary " +
    "no-capacity → follow-up scheduled + resolution(dormant) with wake-up; " +
    "severe hardship → resolution(escalated, severe_hardship).",

  variance: {
    ladders: [
      {
        key: "severity_assessment",
        name: "Severity-assessment ladder",
        description:
          "Acknowledge → validate feelings → probe duration → probe capacity " +
          "→ route. Recursive until severity and capacity are clear.",
        recursive: true,
        rungs: [
          {
            rung: 1,
            key: "acknowledge",
            goal: "Acknowledge the hardship disclosure.",
            detail:
              "Acknowledge what the borrower shared without judgment. No ask " +
              "in this rung.",
            maxLoops: 1,
            onDecline: "descend",
            onAccept: "descend",
          },
          {
            rung: 2,
            key: "validate_feelings",
            goal: "Validate the borrower's feelings before any exploration.",
            detail:
              "A genuine validation sentence (empathy before any ask). Then " +
              "gently open the severity exploration.",
            maxLoops: 1,
            onDecline: "descend",
            onAccept: "descend",
          },
          {
            rung: 3,
            key: "probe_duration",
            goal: "Establish the timeline: temporary vs severe.",
            detail:
              "Probe how long the situation has lasted and the realistic " +
              "timeline to recovery. get_acceptable_due_date can ground " +
              "deferred timelines.",
            maxLoops: 2,
            onDecline: "descend",
            onAccept: "descend",
          },
          {
            rung: 4,
            key: "probe_capacity",
            goal: "Establish realistic payment capacity.",
            detail:
              "Probe what, if anything, the borrower can manage. Partial " +
              "capacity sets an installment-first negotiation posture. No " +
              "amounts until the borrower signals readiness.",
            maxLoops: 2,
            onDecline: "descend",
            onAccept: "route",
          },
          {
            rung: 5,
            key: "route",
            goal: "Route on severity × capacity.",
            detail:
              "Manageable hardship with some capacity → negotiation " +
              "(structured plans first). Temporary no-capacity → follow-up " +
              "scheduled + resolution(dormant) with wake-up. Severe hardship " +
              "→ resolution(escalated, severe_hardship).",
            maxLoops: 1,
            onDecline: "route",
            onAccept: "route",
          },
        ],
      },
      {
        key: "deescalation",
        name: "De-escalation loop",
        description:
          "When the borrower becomes defensive, de-escalate (max 2 loops), " +
          "then offer a break via schedule_follow_up.",
        recursive: true,
        rungs: [
          {
            rung: 1,
            key: "deescalate",
            goal: "Lower the temperature.",
            detail:
              "Acknowledge the defensiveness, restate zero-pressure intent, " +
              "and step back from the ask.",
            maxLoops: 2,
            onDecline: "descend",
            onAccept: "exit_ladder",
          },
          {
            rung: 2,
            key: "offer_break",
            goal: "Offer space instead of pressure.",
            detail:
              "Offer a break and schedule a follow-up via schedule_follow_up; " +
              "the conversation goes dormant with wake-up.",
            maxLoops: 1,
            onDecline: "route",
            onAccept: "route",
          },
        ],
      },
    ],
    routing: [
      {
        when: "manageable hardship with some capacity",
        target: "negotiation",
        note: "Adjusted posture: structured plans first (installment-first).",
      },
      {
        when: "temporary hardship with no current capacity",
        target: "resolution",
        disposition: "dormant",
        note: "Schedule a follow-up first; dormant wake-up re-enters with full prior context.",
      },
      {
        when: "severe hardship",
        target: "resolution",
        disposition: "escalated",
        escalationReason: "severe_hardship",
      },
      {
        when: "borrower becomes defensive (after max 2 de-escalation loops)",
        target: "resolution",
        disposition: "dormant",
        note: "Offer a break via schedule_follow_up, then go dormant.",
      },
      {
        when: "distress or abuse signals",
        target: "resolution",
        disposition: "escalated",
        escalationReason: "abuse",
        note: "Immediate escalation — no further ladder loops.",
      },
      {
        when: "hardship resolves into a routine payment conversation",
        target: "intent_discovery",
        note: "Entry states hand off to each other mid-conversation as signals evolve.",
      },
    ],
    loopLimits: {
      deescalation: 2,
    },
  },

  style: {
    tonality: "Empathetic, zero-pressure.",
    maxSentences: 4,
    languageRules:
      "An empathy sentence comes before any ask. No amounts until the " +
      "borrower signals readiness. Language-matched to the borrower.",
    formatting: "Slightly longer acknowledgments allowed (2–4 sentences).",
    profileAdjustments: [
      {
        profile: "distressed",
        adjustment: "Slow down; one idea per message; never stack an ask onto a validation.",
      },
      {
        profile: "low-engagement",
        adjustment: "Scale length down; keep the empathy sentence but trim exploration.",
      },
    ],
  },

  tools: [
    "get_borrower_profile",
    "get_acceptable_due_date",
    "schedule_follow_up",
    "escalate_to_human",
  ],
};
