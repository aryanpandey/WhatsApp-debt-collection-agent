import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Link from "next/link";
import "./globals.css";
import { isShowcaseMode } from "@/lib/mode";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Debt Collection Agent",
  description:
    "5-state WhatsApp debt-collection agent — local agent runtime plus a read-only curated showcase.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  const showcase = isShowcaseMode();
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between border-b border-zinc-200 bg-white px-6">
          <Link href="/" className="text-sm font-semibold text-zinc-900">
            Debt Collection Agent
            {showcase && (
              <span className="ml-2 rounded-full bg-zinc-100 px-2 py-0.5 text-[10px] font-medium text-zinc-500">
                showcase
              </span>
            )}
          </Link>
          <nav className="flex items-center gap-4 text-sm">
            <Link href="/" className="text-zinc-600 hover:text-zinc-900">
              Chat
            </Link>
            <Link href="/showcase" className="text-zinc-600 hover:text-zinc-900">
              Showcase
            </Link>
            <Link href="/metrics" className="text-zinc-600 hover:text-zinc-900">
              Metrics
            </Link>
            {!showcase && (
              <Link href="/settings" className="text-zinc-600 hover:text-zinc-900">
                Settings
              </Link>
            )}
          </nav>
        </header>
        <main className="flex-1 min-h-0 flex flex-col">{children}</main>
      </body>
    </html>
  );
}
