/**
 * AES-GCM key encryption: roundtrip, tamper detection, wrong-key failure,
 * and the dev-only fallback warning.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  decryptSecret,
  encryptSecret,
  usingDevEncryptionSecret,
} from "../lib/agent/providers/crypto";

const ORIGINAL_SECRET = process.env.KEY_ENCRYPTION_SECRET;

beforeEach(() => {
  delete process.env.KEY_ENCRYPTION_SECRET;
});

afterEach(() => {
  if (ORIGINAL_SECRET === undefined) delete process.env.KEY_ENCRYPTION_SECRET;
  else process.env.KEY_ENCRYPTION_SECRET = ORIGINAL_SECRET;
  vi.restoreAllMocks();
});

describe("encryptSecret / decryptSecret", () => {
  it("roundtrips a key", () => {
    process.env.KEY_ENCRYPTION_SECRET = "test-secret";
    const blob = encryptSecret("sk-ant-test-key-123");
    expect(blob).not.toContain("sk-ant-test-key-123");
    expect(decryptSecret(blob)).toBe("sk-ant-test-key-123");
  });

  it("produces a different blob each time (random IV)", () => {
    process.env.KEY_ENCRYPTION_SECRET = "test-secret";
    expect(encryptSecret("same")).not.toBe(encryptSecret("same"));
  });

  it("throws on a tampered blob", () => {
    process.env.KEY_ENCRYPTION_SECRET = "test-secret";
    const blob = encryptSecret("sk-live-key");
    const raw = Buffer.from(blob, "base64");
    raw[raw.length - 1] ^= 0xff;
    expect(() => decryptSecret(raw.toString("base64"))).toThrow();
  });

  it("fails to decrypt under a different secret", () => {
    process.env.KEY_ENCRYPTION_SECRET = "secret-a";
    const blob = encryptSecret("sk-live-key");
    process.env.KEY_ENCRYPTION_SECRET = "secret-b";
    expect(() => decryptSecret(blob)).toThrow();
  });

  it("rejects malformed blobs", () => {
    process.env.KEY_ENCRYPTION_SECRET = "test-secret";
    expect(() => decryptSecret(Buffer.from("short").toString("base64"))).toThrow(
      /Invalid encrypted key blob/,
    );
  });
});

describe("dev-only fallback", () => {
  it("works without the env var but warns loudly", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    expect(usingDevEncryptionSecret()).toBe(true);
    const blob = encryptSecret("sk-dev-key");
    expect(decryptSecret(blob)).toBe("sk-dev-key");
    expect(warn).toHaveBeenCalledWith(
      expect.stringContaining("KEY_ENCRYPTION_SECRET"),
    );
  });

  it("does not warn when the env var is set", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    process.env.KEY_ENCRYPTION_SECRET = "test-secret";
    expect(usingDevEncryptionSecret()).toBe(false);
    encryptSecret("sk-key");
    expect(warn).not.toHaveBeenCalled();
  });
});
