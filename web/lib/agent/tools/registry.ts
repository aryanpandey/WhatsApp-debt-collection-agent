/**
 * Tool registry: JSON-schema definitions suitable for LLM native tool-use
 * APIs, per-state allowlist filtering, and executor dispatch.
 *
 * Each state definition carries a `tools` allowlist; the orchestrator passes
 * only those tools to the provider while in that state. No state sees every
 * tool. `executeTool` re-enforces the allowlist server-side.
 */
import type { AgentState, ToolName } from "../types";
import { getStateDefinition } from "../states";
import { createToolImplementations, type ToolContext } from "./implementations";
import type { Db } from "../../db/client";

export class ToolNotAllowedError extends Error {
  constructor(state: AgentState, tool: string) {
    super(`Tool '${tool}' is not allowed in state '${state}'.`);
    this.name = "ToolNotAllowedError";
  }
}

export class UnknownToolError extends Error {
  constructor(tool: string) {
    super(`Unknown tool '${tool}'.`);
    this.name = "UnknownToolError";
  }
}

// ---------------------------------------------------------------------------
// JSON-schema tool definitions (passed to the provider's native tool-use API)
// ---------------------------------------------------------------------------

export interface JsonSchemaObject {
  type: "object";
  properties: Record<string, unknown>;
  required?: string[];
  additionalProperties?: boolean;
}

export interface ToolDefinition {
  name: ToolName;
  description: string;
  parameters: JsonSchemaObject;
}

export const TOOL_DEFINITIONS: Record<ToolName, ToolDefinition> = {
  get_customer_details: {
    name: "get_customer_details",
    description:
      "Loan details for the current borrower: POS, TOS, settlement floor, " +
      "DPD, due dates, loan id, and settlement details (permissible " +
      "settlement amount and plan structures from the loan record).",
    parameters: { type: "object", properties: {}, additionalProperties: false },
  },
  get_acceptable_due_date: {
    name: "get_acceptable_due_date",
    description:
      "Acceptable commitment-date window for this customer (risk/DPD-based). " +
      "Optionally validates a proposed date and returns the nearest " +
      "acceptable date when it falls outside the window.",
    parameters: {
      type: "object",
      properties: {
        proposed_date: {
          type: "string",
          description: "ISO date (YYYY-MM-DD) the borrower proposed, if any.",
        },
      },
      additionalProperties: false,
    },
  },
  get_borrower_profile: {
    name: "get_borrower_profile",
    description:
      "Any profile aspect of the borrower: language, segment, zone, risk " +
      "tier (DPD), contact metadata, and prior commitments.",
    parameters: {
      type: "object",
      properties: {
        aspect: {
          type: "string",
          description:
            "Optional aspect to focus on (e.g. 'language', 'risk', 'contact').",
        },
      },
      additionalProperties: false,
    },
  },
  calculate_settlement_options: {
    name: "calculate_settlement_options",
    description:
      "Selects and validates the permissible offer for a negotiation ladder " +
      "rung from the loan record, against floor ≤ POS ≤ TOS invariants. The " +
      "borrower is never asked to propose a number. Rungs: 1 = full POS, " +
      "2 = settlement offer (credit-score disclosure gate), 3 = structured " +
      "installment plans, 4 = final-best lowest permissible amount.",
    parameters: {
      type: "object",
      properties: {
        ladder_rung: {
          type: "integer",
          enum: [1, 2, 3, 4],
          description: "Negotiation ladder rung to compute the option for.",
        },
      },
      required: ["ladder_rung"],
      additionalProperties: false,
    },
  },
  record_payment_commitment: {
    name: "record_payment_commitment",
    description:
      "Persist an amount + date commitment; also marks payment_received " +
      "confirmations. Settlement commitments (amount < POS) are refused " +
      "until the credit-score disclosure has been acknowledged.",
    parameters: {
      type: "object",
      properties: {
        amount: { type: "number", description: "Committed amount (within [floor, TOS])." },
        due_date: { type: "string", description: "Committed payment date (YYYY-MM-DD, must be future)." },
        payment_received: {
          type: "boolean",
          description: "Set true to record a payment_received confirmation.",
        },
      },
      required: ["amount", "due_date"],
      additionalProperties: false,
    },
  },
  escalate_to_human: {
    name: "escalate_to_human",
    description:
      "ZCM/human handoff with a reason code; drives resolution(escalated).",
    parameters: {
      type: "object",
      properties: {
        reason_code: {
          type: "string",
          enum: [
            "legal_threat",
            "do_not_contact",
            "abuse",
            "severe_hardship",
            "dispute",
            "zcm_timeout",
            "repeated_refusal",
          ],
        },
        notes: { type: "string", description: "Optional handoff notes." },
      },
      required: ["reason_code"],
      additionalProperties: false,
    },
  },
  schedule_follow_up: {
    name: "schedule_follow_up",
    description:
      "Schedule the next outbound follow-up, respecting quiet hours " +
      "(19:00–08:00 IST), 4h spacing from the last agent message, and the " +
      "7-day dormancy threshold.",
    parameters: {
      type: "object",
      properties: {
        reason: { type: "string", description: "Why the follow-up is scheduled." },
        delay_hours: {
          type: "number",
          description: "Desired delay from now in hours (defaults to the minimum permissible time).",
        },
      },
      required: ["reason"],
      additionalProperties: false,
    },
  },
};

// ---------------------------------------------------------------------------
// Per-state allowlist enforcement
// ---------------------------------------------------------------------------

/** Whether a tool is on the allowlist for a state. */
export function isToolAllowed(state: AgentState, tool: ToolName): boolean {
  return getStateDefinition(state).tools.includes(tool);
}

/**
 * The tool definitions to pass to the provider while in a state —
 * the state's allowlist, in registry order.
 */
export function toolsForState(state: AgentState): ToolDefinition[] {
  return getStateDefinition(state).tools.map((name) => TOOL_DEFINITIONS[name]);
}

// ---------------------------------------------------------------------------
// Executor dispatch
// ---------------------------------------------------------------------------

export interface ToolExecutor {
  execute(
    state: AgentState,
    name: ToolName,
    args: Record<string, unknown>,
    ctx: ToolContext,
  ): unknown;
}

/**
 * Build the tool executor over a DB handle. Enforces the per-state
 * allowlist before dispatching to the implementation.
 */
export function createToolExecutor(db: Db): ToolExecutor {
  const implementations = createToolImplementations(db);
  return {
    execute(state, name, args, ctx) {
      const implementation = implementations[name];
      if (!implementation) throw new UnknownToolError(name);
      if (!isToolAllowed(state, name)) throw new ToolNotAllowedError(state, name);
      return implementation(args, ctx);
    },
  };
}
