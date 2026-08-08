/**
 * The 7 tool implementations over the DB layer.
 *
 * Every tool is scoped to a conversation (via ToolContext) and returns a
 * JSON-serializable result that goes back to the provider as the tool result.
 */
import { randomUUID } from "node:crypto";
import { eq } from "drizzle-orm";
import {
  AmountValidationError,
  AmountValidator,
  validateFuturePaymentDate,
} from "../amounts";
import { TimingGuard } from "../timing";
import type {
  BorrowerProfileRecord,
  EscalationReason,
  InstallmentPlanStructure,
  ToolName,
} from "../types";
import { ESCALATION_REASONS } from "../types";
import type { Db } from "../../db/client";
import {
  ensureConversationState,
  getBorrowerProfile,
  insertAuditEvent,
  lastMessageTimestamps,
  setDisposition,
} from "../../db/queries";
import { paymentCommitments, scheduledFollowUps } from "../../db/schema";

export interface ToolContext {
  conversationId: string;
  /** Clock injection for tests; defaults to now. */
  now?: Date;
}

export class ToolExecutionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ToolExecutionError";
  }
}

type ToolImplementation = (
  args: Record<string, unknown>,
  ctx: ToolContext,
) => unknown;

const amountValidator = new AmountValidator();
const timingGuard = new TimingGuard();

function requireProfile(
  db: Db,
  conversationId: string,
): BorrowerProfileRecord {
  const profile = getBorrowerProfile(db, conversationId);
  if (!profile) {
    throw new ToolExecutionError(
      `No borrower profile found for conversation '${conversationId}'.`,
    );
  }
  return profile;
}

function validateProfileInvariants(profile: BorrowerProfileRecord): void {
  amountValidator.validateAccountInvariants({
    pos: profile.pos,
    tos: profile.tos,
    settlementFloor: profile.settlementFloor,
  });
}

function dateOnly(d: Date): string {
  return d.toISOString().slice(0, 10);
}

function addDays(d: Date, days: number): Date {
  return new Date(d.getTime() + days * 24 * 60 * 60 * 1000);
}

/** Risk/DPD-based commitment window length in days. */
export function commitmentWindowDays(dpd: number): number {
  if (dpd >= 120) return 7;
  if (dpd >= 90) return 14;
  if (dpd >= 60) return 21;
  return 30;
}

// ---------------------------------------------------------------------------
// Implementations
// ---------------------------------------------------------------------------

function makeImplementations(db: Db): Record<ToolName, ToolImplementation> {
  return {
    get_customer_details: (_args, ctx) => {
      const p = requireProfile(db, ctx.conversationId);
      validateProfileInvariants(p);
      return {
        borrower_id: p.borrowerId,
        loan_id: p.loan.loanId,
        pos: p.pos,
        tos: p.tos,
        settlement_floor: p.settlementFloor,
        dpd: p.dpd,
        original_due_date: p.loan.originalDueDate,
        settlement_details: {
          settlement_amount: p.loan.settlementAmount,
          plan_structures: p.loan.planStructures,
        },
      };
    },

    get_acceptable_due_date: (args, ctx) => {
      const p = requireProfile(db, ctx.conversationId);
      const now = ctx.now ?? new Date();
      const windowDays = commitmentWindowDays(p.dpd);
      const earliest = addDays(now, 1);
      const latest = addDays(now, windowDays);
      const result: Record<string, unknown> = {
        earliest: dateOnly(earliest),
        latest: dateOnly(latest),
        window_days: windowDays,
      };
      const proposed = args.proposed_date as string | undefined;
      if (proposed) {
        const proposedDate = new Date(`${proposed}T00:00:00.000Z`);
        if (Number.isNaN(proposedDate.getTime())) {
          throw new ToolExecutionError(
            `Invalid proposed_date '${proposed}' (expected YYYY-MM-DD).`,
          );
        }
        const inWindow =
          dateOnly(proposedDate) >= dateOnly(earliest) &&
          dateOnly(proposedDate) <= dateOnly(latest);
        result.proposed_date = proposed;
        result.acceptable = inWindow;
        result.nearest_acceptable = inWindow
          ? proposed
          : dateOnly(proposedDate) < dateOnly(earliest)
            ? dateOnly(earliest)
            : dateOnly(latest);
      }
      return result;
    },

    get_borrower_profile: (args, ctx) => {
      const p = requireProfile(db, ctx.conversationId);
      const commitments = db
        .select()
        .from(paymentCommitments)
        .where(eq(paymentCommitments.conversationId, ctx.conversationId))
        .all();
      const full = {
        borrower_id: p.borrowerId,
        full_name: p.fullName,
        preferred_language: p.preferredLanguage,
        zone: p.zone,
        dpd: p.dpd,
        registered_mobile_last4: p.registeredMobileLast4,
        metadata: p.metadata,
        prior_commitments: commitments.map((c) => ({
          amount: c.amount,
          due_date: c.dueDate,
          status: c.status,
        })),
      };
      const aspect = args.aspect as string | undefined;
      if (aspect && aspect in full) {
        return { aspect, value: full[aspect as keyof typeof full] };
      }
      return full;
    },

    calculate_settlement_options: (args, ctx) => {
      const rung = args.ladder_rung as number;
      if (![1, 2, 3, 4].includes(rung)) {
        throw new ToolExecutionError(
          `Invalid ladder_rung ${rung} (expected 1–4).`,
        );
      }
      const p = requireProfile(db, ctx.conversationId);
      validateProfileInvariants(p);
      const state = ensureConversationState(db, ctx.conversationId);

      if (rung === 1) {
        return {
          rung: 1,
          kind: "full_payment",
          amount: p.pos,
          due_date_hint: dateOnly(addDays(ctx.now ?? new Date(), 1)),
        };
      }

      if (rung === 2) {
        amountValidator.validateSettlementAmount({
          settlementAmount: p.loan.settlementAmount,
          settlementFloor: p.settlementFloor,
          tos: p.tos,
        });
        return {
          rung: 2,
          kind: "settlement_offer",
          amount: p.loan.settlementAmount,
          savings_vs_pos: p.pos - p.loan.settlementAmount,
          // Credit-score gate: disclosure required exactly once before acceptance.
          credit_score_disclosure_required: !state.creditScoreDisclosed,
        };
      }

      if (rung === 3) {
        const plans = p.loan.planStructures.map(
          (plan: InstallmentPlanStructure) => {
            const total = plan.installmentAmounts.reduce((s, a) => s + a, 0);
            amountValidator.validateSettlementAmount({
              settlementAmount: total,
              settlementFloor: p.settlementFloor,
              tos: p.tos,
            });
            return { ...plan, total };
          },
        );
        return { rung: 3, kind: "structured_plans", plans };
      }

      // Rung 4: final-best — the lowest permissible amount.
      amountValidator.validateSettlementAmount({
        settlementAmount: p.settlementFloor,
        settlementFloor: p.settlementFloor,
        tos: p.tos,
      });
      return {
        rung: 4,
        kind: "final_best",
        amount: p.settlementFloor,
        savings_vs_pos: p.pos - p.settlementFloor,
        soft_deadline: dateOnly(
          addDays(ctx.now ?? new Date(), commitmentWindowDays(p.dpd)),
        ),
        credit_score_disclosure_required: !state.creditScoreDisclosed,
      };
    },

    record_payment_commitment: (args, ctx) => {
      const amount = args.amount as number;
      const dueDate = args.due_date as string;
      const paymentReceived = args.payment_received === true;
      if (typeof amount !== "number" || !dueDate) {
        throw new ToolExecutionError("record_payment_commitment requires amount and due_date.");
      }
      const p = requireProfile(db, ctx.conversationId);
      validateProfileInvariants(p);
      amountValidator.validateSettlementAmount({
        settlementAmount: amount,
        settlementFloor: p.settlementFloor,
        tos: p.tos,
      });
      validateFuturePaymentDate(dueDate, ctx.now ?? new Date());

      const state = ensureConversationState(db, ctx.conversationId);
      const isSettlement = amount < p.pos;
      if (isSettlement && !state.creditScoreDisclosed) {
        // Credit-score gate enforcement: settlement can only be accepted
        // after the disclosure has been acknowledged (exactly once).
        throw new AmountValidationError(
          "Settlement cannot be recorded before the credit-score disclosure has been acknowledged.",
          {
            userSafeMessage:
              "Before we proceed with a settlement, I need to share an important note about how it can affect your credit score.",
          },
        );
      }

      const now = (ctx.now ?? new Date()).toISOString();
      const status = paymentReceived ? "paid" : "pending";
      const inserted = db
        .insert(paymentCommitments)
        .values({
          conversationId: ctx.conversationId,
          amount,
          dueDate,
          status,
          paymentReceivedAt: paymentReceived ? now : null,
          createdAt: now,
        })
        .returning({ id: paymentCommitments.id })
        .get();
      insertAuditEvent(db, {
        eventId: randomUUID(),
        conversationId: ctx.conversationId,
        eventType: paymentReceived ? "payment_received" : "payment_commitment_recorded",
        payload: { commitment_id: inserted.id, amount, due_date: dueDate },
      });
      if (paymentReceived) {
        setDisposition(db, ctx.conversationId, "paid_closed");
      }
      return { commitment_id: inserted.id, amount, due_date: dueDate, status };
    },

    escalate_to_human: (args, ctx) => {
      const reasonCode = args.reason_code as EscalationReason;
      if (!ESCALATION_REASONS.includes(reasonCode)) {
        throw new ToolExecutionError(
          `Invalid reason_code '${reasonCode}' (expected one of ${ESCALATION_REASONS.join(", ")}).`,
        );
      }
      setDisposition(db, ctx.conversationId, "escalated", reasonCode);
      insertAuditEvent(db, {
        eventId: randomUUID(),
        conversationId: ctx.conversationId,
        eventType: "escalated_to_human",
        payload: {
          reason_code: reasonCode,
          notes: (args.notes as string | undefined) ?? null,
        },
      });
      return { escalated: true, reason_code: reasonCode };
    },

    schedule_follow_up: (args, ctx) => {
      const reason = args.reason as string;
      if (!reason) {
        throw new ToolExecutionError("schedule_follow_up requires a reason.");
      }
      requireProfile(db, ctx.conversationId);
      const now = ctx.now ?? new Date();
      const { lastAgentMessageAt, lastBorrowerMessageAt } = lastMessageTimestamps(
        db,
        ctx.conversationId,
      );
      const delayHours = args.delay_hours as number | undefined;
      const desiredAt =
        delayHours !== undefined
          ? new Date(now.getTime() + delayHours * 60 * 60 * 1000)
          : null;
      const scheduledAt = timingGuard.nextFollowUpTime({
        now,
        desiredAt,
        lastAgentMessageAt,
        lastBorrowerMessageAt,
      });
      const dormant = timingGuard.shouldMarkDormant({
        now,
        lastBorrowerMessageAt,
      });
      const inserted = db
        .insert(scheduledFollowUps)
        .values({
          conversationId: ctx.conversationId,
          scheduledAt: scheduledAt.toISOString(),
          reason,
          status: "pending",
          createdAt: now.toISOString(),
        })
        .returning({ id: scheduledFollowUps.id })
        .get();
      insertAuditEvent(db, {
        eventId: randomUUID(),
        conversationId: ctx.conversationId,
        eventType: "follow_up_scheduled",
        payload: { follow_up_id: inserted.id, scheduled_at: scheduledAt.toISOString(), reason },
      });
      return {
        follow_up_id: inserted.id,
        scheduled_at: scheduledAt.toISOString(),
        conversation_dormant: dormant,
      };
    },
  };
}

export function createToolImplementations(
  db: Db,
): Record<ToolName, ToolImplementation> {
  return makeImplementations(db);
}
