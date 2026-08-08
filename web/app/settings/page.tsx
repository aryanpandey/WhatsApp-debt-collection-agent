/**
 * Settings (agent mode only): BYOK key management. Showcase mode redirects
 * to the read-only gallery — the deployment has no keys and no inference.
 */
import { redirect } from "next/navigation";
import { isShowcaseMode } from "@/lib/mode";
import SettingsClient from "./settings-client";

export default function SettingsPage() {
  if (isShowcaseMode()) {
    redirect("/showcase");
  }
  return <SettingsClient />;
}
