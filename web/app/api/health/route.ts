/**
 * Health check — available in both modes (useful for deploy probes).
 */
import { getAppMode } from "@/lib/mode";

export function GET() {
  return Response.json({
    ok: true,
    mode: getAppMode(),
    timestamp: new Date().toISOString(),
  });
}
