/**
 * Demo borrower seed data.
 *
 * Port of `src/local_runtime/demo_profiles.py` (DEMO_BORROWERS), extended
 * with a loan record per borrower: settlement amount within [floor, TOS]
 * and 2–3 permissible installment plan structures. The `aadhaar_last4`
 * field is deliberately dropped (identity verification is out of the revamp).
 */
import { AmountValidator } from "../agent/amounts";
import type { BorrowerProfileRecord } from "../agent/types";

export const DEMO_BORROWERS: BorrowerProfileRecord[] = [
  {
    conversationId: "aryan-pandey",
    borrowerId: "borrower-aryan-pandey",
    fullName: "Aryan Pandey",
    preferredLanguage: "hinglish",
    zone: "north",
    dpd: 118,
    pos: 84500,
    tos: 103200,
    settlementFloor: 62000,
    registeredMobileLast4: "2387",
    metadata: { city: "Gurugram", product: "personal_loan" },
    loan: {
      loanId: "LN-N-118004",
      originalDueDate: "2025-04-15",
      settlementAmount: 71800,
      planStructures: [
        { installments: 2, installmentAmounts: [42250, 42250], intervalDays: 30 },
        { installments: 3, installmentAmounts: [28200, 28200, 28100], intervalDays: 30 },
      ],
    },
  },
  {
    conversationId: "yash-pandey",
    borrowerId: "borrower-yash-pandey",
    fullName: "Yash Pandey",
    preferredLanguage: "english",
    zone: "west",
    dpd: 76,
    pos: 129750,
    tos: 147900,
    settlementFloor: 98000,
    registeredMobileLast4: "9041",
    metadata: { city: "Mumbai", product: "credit_card" },
    loan: {
      loanId: "LN-W-076511",
      originalDueDate: "2025-05-28",
      settlementAmount: 110000,
      planStructures: [
        { installments: 2, installmentAmounts: [64875, 64875], intervalDays: 30 },
        { installments: 3, installmentAmounts: [43250, 43250, 43250], intervalDays: 30 },
      ],
    },
  },
  {
    conversationId: "atman-soni",
    borrowerId: "borrower-atman-soni",
    fullName: "Atman Soni",
    preferredLanguage: "hinglish",
    zone: "west",
    dpd: 142,
    pos: 215000,
    tos: 248500,
    settlementFloor: 166000,
    registeredMobileLast4: "6712",
    metadata: { city: "Ahmedabad", product: "business_loan" },
    loan: {
      loanId: "LN-W-142207",
      originalDueDate: "2025-03-22",
      settlementAmount: 182000,
      planStructures: [
        { installments: 2, installmentAmounts: [107500, 107500], intervalDays: 30 },
        { installments: 3, installmentAmounts: [71700, 71700, 71600], intervalDays: 30 },
      ],
    },
  },
  {
    conversationId: "adya-soni",
    borrowerId: "borrower-adya-soni",
    fullName: "Adya Soni",
    preferredLanguage: "english",
    zone: "south",
    dpd: 53,
    pos: 58200,
    tos: 64150,
    settlementFloor: 43500,
    registeredMobileLast4: "4509",
    metadata: { city: "Bengaluru", product: "consumer_durable_loan" },
    loan: {
      loanId: "LN-S-053890",
      originalDueDate: "2025-06-20",
      settlementAmount: 49900,
      planStructures: [
        { installments: 2, installmentAmounts: [29100, 29100], intervalDays: 30 },
        { installments: 3, installmentAmounts: [19400, 19400, 19400], intervalDays: 45 },
      ],
    },
  },
];

export const DEFAULT_DEMO_CONVERSATION_ID = DEMO_BORROWERS[0].conversationId;

/**
 * Assert every demo borrower satisfies floor ≤ POS ≤ TOS, the settlement
 * amount is within [floor, TOS], and each plan structure sums to POS.
 * Runs at module load so bad seed data fails fast.
 */
function validateDemoBorrowers(): void {
  const validator = new AmountValidator();
  for (const p of DEMO_BORROWERS) {
    validator.validateAccountInvariants({
      pos: p.pos,
      tos: p.tos,
      settlementFloor: p.settlementFloor,
    });
    validator.validateSettlementAmount({
      settlementAmount: p.loan.settlementAmount,
      settlementFloor: p.settlementFloor,
      tos: p.tos,
    });
    for (const plan of p.loan.planStructures) {
      const total = plan.installmentAmounts.reduce((sum, a) => sum + a, 0);
      if (plan.installments !== plan.installmentAmounts.length) {
        throw new Error(
          `Seed data error (${p.conversationId}): plan installment count mismatch.`,
        );
      }
      if (Math.abs(total - p.pos) > 0.01) {
        throw new Error(
          `Seed data error (${p.conversationId}): plan total ${total} != POS ${p.pos}.`,
        );
      }
    }
  }
}

validateDemoBorrowers();
