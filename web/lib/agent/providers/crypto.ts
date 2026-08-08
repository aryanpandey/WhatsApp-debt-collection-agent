/**
 * AES-256-GCM encryption for BYOK API keys at rest (node:crypto only).
 *
 * The key is derived (SHA-256) from KEY_ENCRYPTION_SECRET. When the env var
 * is unset a dev-only default is used with a loud warning — never rely on
 * the fallback outside local development.
 *
 * Blob format (base64): iv (12 bytes) | auth tag (16 bytes) | ciphertext.
 */
import { createCipheriv, createDecipheriv, createHash, randomBytes } from "node:crypto";

const DEV_FALLBACK_SECRET = "dev-only-insecure-key-encryption-secret";
const IV_BYTES = 12;
const TAG_BYTES = 16;

let warnedAboutFallback = false;

/** Whether the dev-only fallback secret is in use. */
export function usingDevEncryptionSecret(): boolean {
  return !process.env.KEY_ENCRYPTION_SECRET;
}

function keyMaterial(): Buffer {
  const secret = process.env.KEY_ENCRYPTION_SECRET;
  if (!secret && !warnedAboutFallback) {
    warnedAboutFallback = true;
    console.warn(
      "[crypto] KEY_ENCRYPTION_SECRET is not set — using a DEV-ONLY default " +
        "to encrypt API keys. Set KEY_ENCRYPTION_SECRET before storing real keys.",
    );
  }
  return createHash("sha256")
    .update(secret ?? DEV_FALLBACK_SECRET)
    .digest();
}

/** Encrypt a plaintext secret; returns a base64 blob. */
export function encryptSecret(plaintext: string): string {
  const iv = randomBytes(IV_BYTES);
  const cipher = createCipheriv("aes-256-gcm", keyMaterial(), iv);
  const ciphertext = Buffer.concat([cipher.update(plaintext, "utf8"), cipher.final()]);
  const tag = cipher.getAuthTag();
  return Buffer.concat([iv, tag, ciphertext]).toString("base64");
}

/** Decrypt a blob produced by encryptSecret. Throws on tampering/wrong key. */
export function decryptSecret(blob: string): string {
  const raw = Buffer.from(blob, "base64");
  if (raw.length <= IV_BYTES + TAG_BYTES) {
    throw new Error("Invalid encrypted key blob (too short).");
  }
  const iv = raw.subarray(0, IV_BYTES);
  const tag = raw.subarray(IV_BYTES, IV_BYTES + TAG_BYTES);
  const ciphertext = raw.subarray(IV_BYTES + TAG_BYTES);
  const decipher = createDecipheriv("aes-256-gcm", keyMaterial(), iv);
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(ciphertext), decipher.final()]).toString("utf8");
}
