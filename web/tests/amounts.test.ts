/**
 * Amount invariant tests — port of the AmountValidator coverage in
 * `tests/test_block1_deterministic_engine.py`, plus the future payment-date
 * rule from the Python action engine (`test_confirm_payment_requires_future_date`).
 */
import { describe, expect, it } from "vitest";
import {
  AmountValidationError,
  AmountValidator,
  validateFuturePaymentDate,
} from "../lib/agent/amounts";

const validator = new AmountValidator();

describe("account invariants (floor ≤ POS ≤ TOS)", () => {
  it("accepts valid account data", () => {
    expect(() =>
      validator.validateAccountInvariants({ pos: 50000, tos: 65000, settlementFloor: 30000 }),
    ).not.toThrow();
  });

  it("rejects POS > TOS", () => {
    expect(() =>
      validator.validateAccountInvariants({ pos: 70000, tos: 65000, settlementFloor: 30000 }),
    ).toThrow(AmountValidationError);
  });

  it("rejects settlement floor > POS", () => {
    expect(() =>
      validator.validateAccountInvariants({ pos: 50000, tos: 65000, settlementFloor: 60000 }),
    ).toThrow(AmountValidationError);
  });

  it("error carries a user-safe fallback message", () => {
    try {
      validator.validateAccountInvariants({ pos: 70000, tos: 65000, settlementFloor: 30000 });
      expect.unreachable();
    } catch (err) {
      expect(err).toBeInstanceOf(AmountValidationError);
      expect(
        (err as AmountValidationError).userSafeMessage.toLowerCase(),
      ).toContain("issue with your account details");
    }
  });
});

describe("settlement amount bounds [floor, TOS]", () => {
  it("rejects amounts below the floor", () => {
    expect(() =>
      validator.validateSettlementAmount({
        settlementAmount: 25000,
        settlementFloor: 30000,
        tos: 65000,
      }),
    ).toThrow(AmountValidationError);
  });

  it("rejects amounts above TOS", () => {
    expect(() =>
      validator.validateSettlementAmount({
        settlementAmount: 70000,
        settlementFloor: 30000,
        tos: 65000,
      }),
    ).toThrow(AmountValidationError);
  });

  it("accepts the inclusive boundaries", () => {
    expect(() =>
      validator.validateSettlementAmount({
        settlementAmount: 30000,
        settlementFloor: 30000,
        tos: 65000,
      }),
    ).not.toThrow();
    expect(() =>
      validator.validateSettlementAmount({
        settlementAmount: 65000,
        settlementFloor: 30000,
        tos: 65000,
      }),
    ).not.toThrow();
  });
});

describe("borrower offers", () => {
  it("only offers at or above the floor can be accepted directly", () => {
    expect(validator.canAcceptBorrowerOffer({ offeredAmount: 30000, settlementFloor: 30000 })).toBe(true);
    expect(validator.canAcceptBorrowerOffer({ offeredAmount: 29999, settlementFloor: 30000 })).toBe(false);
  });
});

describe("future payment-date validation", () => {
  const today = new Date("2026-01-01T12:00:00Z");

  it("rejects a same-day payment date", () => {
    expect(() => validateFuturePaymentDate("2026-01-01", today)).toThrow(
      AmountValidationError,
    );
  });

  it("rejects a past payment date", () => {
    expect(() => validateFuturePaymentDate("2025-12-31", today)).toThrow(
      AmountValidationError,
    );
  });

  it("accepts a future payment date", () => {
    expect(() => validateFuturePaymentDate("2026-01-02", today)).not.toThrow();
  });
});
