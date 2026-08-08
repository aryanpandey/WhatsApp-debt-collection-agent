/**
 * Amount invariants and validation guardrails.
 *
 * 1:1 port of `src/state/amount_rules.py`, plus the future payment-date
 * validation carried over from the Python action engine
 * (`test_confirm_payment_requires_future_date`).
 */

export const DEFAULT_ACCOUNT_DATA_ISSUE_MESSAGE =
  "There seems to be an issue with your account details. " +
  "We will validate this and get back to you shortly.";

/**
 * Amount validation failure that preserves user-safe fallback messaging.
 * Deterministic guards fail fast; caller layers can recover gracefully by
 * sending `userSafeMessage` to the borrower.
 */
export class AmountValidationError extends Error {
  readonly userSafeMessage: string;

  constructor(
    technicalMessage: string,
    options: { userSafeMessage?: string } = {},
  ) {
    super(technicalMessage);
    this.name = "AmountValidationError";
    this.userSafeMessage =
      options.userSafeMessage ?? DEFAULT_ACCOUNT_DATA_ISSUE_MESSAGE;
  }
}

/** Validates POS/TOS/floor consistency and settlement amount bounds. */
export class AmountValidator {
  /** Validate static account invariants: floor ≤ POS ≤ TOS. */
  validateAccountInvariants(args: {
    pos: number;
    tos: number;
    settlementFloor: number;
  }): void {
    const { pos, tos, settlementFloor } = args;
    if (pos > tos) {
      throw new AmountValidationError(
        "Invalid account data: POS cannot be greater than TOS.",
      );
    }
    if (settlementFloor > pos) {
      throw new AmountValidationError(
        "Invalid account data: settlement floor cannot be greater than POS.",
      );
    }
  }

  /** Validate quoted settlement amount is within [settlementFloor, TOS]. */
  validateSettlementAmount(args: {
    settlementAmount: number;
    settlementFloor: number;
    tos: number;
  }): void {
    const { settlementAmount, settlementFloor, tos } = args;
    if (settlementAmount < settlementFloor || settlementAmount > tos) {
      throw new AmountValidationError(
        "Invalid settlement amount: must be between floor and TOS (inclusive).",
      );
    }
  }

  /**
   * Check if a borrower offer can be accepted directly.
   * Offers below floor require counter/escalation instead.
   */
  canAcceptBorrowerOffer(args: {
    offeredAmount: number;
    settlementFloor: number;
  }): boolean {
    return args.offeredAmount >= args.settlementFloor;
  }
}

/** Normalize a Date or ISO date string to a YYYY-MM-DD date-only string (UTC). */
function toDateOnly(value: Date | string): string {
  if (value instanceof Date) return value.toISOString().slice(0, 10);
  return value.slice(0, 10);
}

/**
 * Validate that a committed payment date is strictly in the future.
 * Port of the Python action-engine rule: payment_date must be > today.
 */
export function validateFuturePaymentDate(
  paymentDate: Date | string,
  today: Date | string = new Date(),
): void {
  if (toDateOnly(paymentDate) <= toDateOnly(today)) {
    throw new AmountValidationError(
      "Invalid payment date: committed payment date must be in the future.",
    );
  }
}
