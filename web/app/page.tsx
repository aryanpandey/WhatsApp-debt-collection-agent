/**
 * Home page: the chat UI in agent mode; showcase mode redirects to the
 * read-only gallery (the deployment has no live chat).
 */
import { redirect } from "next/navigation";
import { isShowcaseMode } from "@/lib/mode";
import ChatApp from "./chat-app";

export default function Home() {
  if (isShowcaseMode()) {
    redirect("/showcase");
  }
  return <ChatApp />;
}
