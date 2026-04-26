"""Rebuild the BiLSTM intent dataset with 6-message conversation windows.

Sources:
  1. data/production_logs.jsonl  — real conversations with bot_classifications
  2. Hand-crafted seed examples  — embedded below for gaps in production data

Output:
  experiments/datasets/borrower_intent_bilstm_seed.jsonl  (overwritten)
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PRODUCTION_LOGS = PROJECT_ROOT / "data" / "production_logs.jsonl"
OUTPUT = PROJECT_ROOT / "experiments" / "datasets" / "borrower_intent_bilstm_seed.jsonl"

LABELS = [
    "unclear", "clear_response", "wants_settlement", "wants_closure",
    "refuses", "disputes", "hardship", "asks_time",
]

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
CURRENCY_RE = re.compile(r"₹[\d,]+")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def redact_pii(text: str) -> str:
    text = EMAIL_RE.sub("<email>", text)
    text = CURRENCY_RE.sub("<amount>", text)
    return text


def extract_conv_window(
    messages: list[dict[str, Any]],
    target_turn: int,
    window_size: int = 6,
) -> list[dict[str, str]]:
    """Extract deduplicated conversation window ending at target_turn."""
    eligible: list[dict[str, str]] = []
    seen_texts: set[str] = set()

    for msg in messages:
        if msg["turn"] > target_turn:
            break
        role = "agent" if msg["role"] == "bot" else "borrower"
        text = msg["text"].strip()
        normalized = text.lower().strip()
        if normalized in seen_texts:
            continue
        seen_texts.add(normalized)
        eligible.append({"role": role, "text": text})

    if not eligible:
        return []

    window = eligible[-window_size:]

    if window[-1]["role"] != "borrower":
        for i in range(len(eligible) - window_size - 1, -1, -1):
            end = i + window_size
            if end > len(eligible):
                continue
            candidate = eligible[i:end]
            if candidate and candidate[-1]["role"] == "borrower":
                window = candidate
                break

    return window


def window_is_natural(window: list[dict[str, str]]) -> bool:
    """Check that a window has reasonable conversational structure."""
    if len(window) < 2:
        return False
    if window[-1]["role"] != "borrower":
        return False
    borrower_msgs = [m["text"] for m in window if m["role"] == "borrower"]
    agent_msgs = [m["text"] for m in window if m["role"] == "agent"]
    if not borrower_msgs or not agent_msgs:
        return False
    unique_borrower = len(set(t.lower().strip() for t in borrower_msgs))
    if unique_borrower < len(borrower_msgs) * 0.5:
        return False
    return True


def get_spec_state_at_turn(
    state_transitions: list[dict[str, Any]], target_turn: int
) -> str:
    state = "new"
    for t in state_transitions:
        if t["turn"] <= target_turn:
            state = t["to_state"]
        else:
            break
    return state


def build_production_rows(conversations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    row_id = 0

    for conv in conversations:
        conv_id = conv["conversation_id"]
        messages = conv["messages"]
        classifications = conv.get("bot_classifications", [])
        state_transitions = conv.get("state_transitions", [])
        language = conv.get("metadata", {}).get("language", "english")

        for clf in classifications:
            turn = clf["turn"]
            label = clf["classification"]
            confidence = clf["confidence"]

            if label not in LABELS:
                continue

            window = extract_conv_window(messages, turn, window_size=6)
            if not window_is_natural(window):
                continue

            for msg in window:
                msg["text"] = redact_pii(msg["text"])

            borrower_text = redact_pii(window[-1]["text"])
            spec_state = get_spec_state_at_turn(state_transitions, turn)
            source_suffix = "high" if confidence == "high" else "medium"
            row_id += 1

            rows.append({
                "id": f"intent-prod-{row_id:06d}",
                "conversation_id": conv_id,
                "conversation_window": window,
                "text": borrower_text,
                "turn": turn,
                "spec_state": spec_state,
                "label": label,
                "language": language,
                "source": f"production_log_bot_classification_{source_suffix}",
                "split": "train",
            })

    return rows


# ---------------------------------------------------------------------------
# Hand-crafted seed examples for gaps in production data.
# Each is a natural 6-message conversation window.
# ---------------------------------------------------------------------------

HAND_CRAFTED_SEEDS: list[dict[str, Any]] = [
    # --- wants_closure / english (0 in production data) ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, this is Priya from Riverline Financial Services. I'm calling about your account ending in 3B7F."},
            {"role": "borrower", "text": "Hi Priya. Yes, I've been meaning to clear this up."},
            {"role": "agent", "text": "That's great to hear. Your account shows an outstanding of a certain amount. We have full payment and settlement options. Which would you prefer?"},
            {"role": "borrower", "text": "I don't want any settlement or discount. I want to pay the full amount and be done with it."},
            {"role": "agent", "text": "Understood. Full payment clears your record completely. Shall I share the exact payable amount?"},
            {"role": "borrower", "text": "Yes please. I want complete closure. No pending balance at all."},
        ],
        "text": "Yes please. I want complete closure. No pending balance at all.",
        "spec_state": "intent_asked", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good morning. I'm Priya from Riverline Financial Services, calling regarding your pending account."},
            {"role": "borrower", "text": "Morning. I know about the dues. I've arranged the funds."},
            {"role": "agent", "text": "That's wonderful. Would you like to explore a settlement at a reduced amount, or pay the full outstanding?"},
            {"role": "borrower", "text": "No discount needed. I want to pay everything in full."},
            {"role": "agent", "text": "Perfect. Full payment will close your account with zero balance remaining. When can you make the transfer?"},
            {"role": "borrower", "text": "Today itself. Just send me the full closure amount and payment link."},
        ],
        "text": "Today itself. Just send me the full closure amount and payment link.",
        "spec_state": "amount_sent", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi there. Priya from Riverline Financial Services. How are you doing today?"},
            {"role": "borrower", "text": "Fine, thanks. Look, I just want to get this loan off my back."},
            {"role": "agent", "text": "I completely understand. We can help you with that. Would you like the settlement option or full closure?"},
            {"role": "borrower", "text": "Full closure. I don't want this showing up on my credit report as settled."},
            {"role": "agent", "text": "Good thinking. Full closure is the cleanest option for your credit history. I'll get the final amount."},
            {"role": "borrower", "text": "Please do. I want the foreclosure letter and NOC as soon as the payment goes through."},
        ],
        "text": "Please do. I want the foreclosure letter and NOC as soon as the payment goes through.",
        "spec_state": "settlement_explained", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello, this is Priya from Riverline Financial Services. I'm reaching out about your outstanding balance."},
            {"role": "borrower", "text": "Yes, I got your message. I want to handle this properly."},
            {"role": "agent", "text": "Great. Your account has an overdue amount. We can offer a settlement discount or you can pay in full. What works for you?"},
            {"role": "borrower", "text": "I'd rather pay full dues. My CIBIL score matters to me."},
            {"role": "agent", "text": "That's a wise approach. Paying in full means your account closes with no adverse mark. Let me confirm the exact amount."},
            {"role": "borrower", "text": "Go ahead. I want to clear it completely and get the closure receipt."},
        ],
        "text": "Go ahead. I want to clear it completely and get the closure receipt.",
        "spec_state": "intent_asked", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, Priya calling from Riverline Financial Services regarding your account."},
            {"role": "borrower", "text": "Hi. I've been putting this off but I'm ready now."},
            {"role": "agent", "text": "Glad to hear it. So the total outstanding on your account is ready for resolution. Would you prefer a reduced settlement or full payment?"},
            {"role": "borrower", "text": "Full payment. No half measures. Tell me the total and I'll transfer."},
            {"role": "agent", "text": "Absolutely. I'll share the complete closure amount right away."},
            {"role": "borrower", "text": "Perfect. Once I pay, I expect the account to be fully closed with zero balance."},
        ],
        "text": "Perfect. Once I pay, I expect the account to be fully closed with zero balance.",
        "spec_state": "amount_sent", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good afternoon. I'm Priya from Riverline Financial Services."},
            {"role": "borrower", "text": "Hello. Yes, I was expecting your call about the pending amount."},
            {"role": "agent", "text": "Thanks for taking the call. Your account has a balance that we'd like to help you resolve. Any preference on how?"},
            {"role": "borrower", "text": "I want the whole thing cleared. No partial, no settlement. Full and final."},
            {"role": "agent", "text": "Full and final it is. That'll close out your account completely. Ready to proceed?"},
            {"role": "borrower", "text": "Yes. Share the final payable amount and I'll arrange the transfer today."},
        ],
        "text": "Yes. Share the final payable amount and I'll arrange the transfer today.",
        "spec_state": "intent_asked", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, this is Priya from Riverline Financial Services. I wanted to discuss your account status."},
            {"role": "borrower", "text": "Sure. I've arranged the money and I'm ready to pay."},
            {"role": "agent", "text": "That's great news. Would you like to discuss settlement options, or are you looking at full payment?"},
            {"role": "borrower", "text": "No settlement. I want my account completely closed. Send the full closure amount."},
            {"role": "agent", "text": "Understood. I'll share the total payable for full closure."},
            {"role": "borrower", "text": "Good. Please send the foreclosure letter once the payment is confirmed."},
        ],
        "text": "Good. Please send the foreclosure letter once the payment is confirmed.",
        "spec_state": "amount_sent", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello. Priya from Riverline Financial Services here. Hope I'm not catching you at a bad time."},
            {"role": "borrower", "text": "No, it's fine. I know why you're calling."},
            {"role": "agent", "text": "Your account shows an overdue balance. We'd like to help you resolve it. We have a couple of options."},
            {"role": "borrower", "text": "I don't need options. Just tell me the total so I can pay it all off."},
            {"role": "agent", "text": "Sure. The total outstanding is what I'll confirm. Full payment clears everything."},
            {"role": "borrower", "text": "That's what I want. Close the loan after full payment. No loose ends."},
        ],
        "text": "That's what I want. Close the loan after full payment. No loose ends.",
        "spec_state": "intent_asked", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good day. I'm calling from Riverline Financial Services about your pending account."},
            {"role": "borrower", "text": "Hi. I got my bonus this month and I want to use it to clear this."},
            {"role": "agent", "text": "That's a great plan. We can do a full closure or a settlement. Which would you prefer?"},
            {"role": "borrower", "text": "Full closure. I want the entire outstanding paid off and account closed."},
            {"role": "agent", "text": "Perfect. Full closure means zero balance and clean records. Let me get the final number."},
            {"role": "borrower", "text": "Please. And I'll need a closure certificate for my records."},
        ],
        "text": "Please. And I'll need a closure certificate for my records.",
        "spec_state": "settlement_explained", "label": "wants_closure", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi. Priya from Riverline Financial Services. I have an update on your account."},
            {"role": "borrower", "text": "OK. What's the update?"},
            {"role": "agent", "text": "Your outstanding balance is still pending. We'd love to help you resolve it. We have full payment and settlement options."},
            {"role": "borrower", "text": "I've told my CA to handle this. I want complete closure, not settlement."},
            {"role": "agent", "text": "Full closure it is. I'll share the details with you."},
            {"role": "borrower", "text": "Yes, send the total amount. I want to close this account permanently."},
        ],
        "text": "Yes, send the total amount. I want to close this account permanently.",
        "spec_state": "intent_asked", "label": "wants_closure", "language": "english",
    },

    # --- wants_closure / hinglish ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, Priya from Riverline Financial Services. Aapke account ke baare mein baat karni thi."},
            {"role": "borrower", "text": "Haan, pata hai mujhe. I want to finish this off."},
            {"role": "agent", "text": "Great. Aapke paas do options hain — settlement at lower amount ya full payment to close everything."},
            {"role": "borrower", "text": "No settlement. Pura amount batao, I'll pay full and close it."},
            {"role": "agent", "text": "Full closure means aapka account zero balance ho jayega. Let me share the amount."},
            {"role": "borrower", "text": "Haan, full closure chahiye. Mujhe NOC bhi chahiye payment ke baad."},
        ],
        "text": "Haan, full closure chahiye. Mujhe NOC bhi chahiye payment ke baad.",
        "spec_state": "intent_asked", "label": "wants_closure", "language": "hinglish",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello, Priya from Riverline Financial Services. Hope you're doing well."},
            {"role": "borrower", "text": "Hi. I'm fine. Yeh pending amount clear karna hai."},
            {"role": "agent", "text": "Sure. Settlement ya full payment — kya prefer karenge?"},
            {"role": "borrower", "text": "Full payment karunga. Mujhe discount ki zaroorat nahi hai."},
            {"role": "agent", "text": "Understood. Full payment se account cleanly close hoga."},
            {"role": "borrower", "text": "Bilkul. Total kya hai batao, aaj hi pay kar deta hun."},
        ],
        "text": "Bilkul. Total kya hai batao, aaj hi pay kar deta hun.",
        "spec_state": "amount_sent", "label": "wants_closure", "language": "hinglish",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, I'm Priya from Riverline Financial Services. Aapke account mein pending amount hai."},
            {"role": "borrower", "text": "Haan, I know about it. Salary aayi hai, clear karna hai."},
            {"role": "agent", "text": "That's great. Settlement option bhi hai, ya pura pay karna chahenge?"},
            {"role": "borrower", "text": "Pura pay karunga. Settlement nahi chahiye, CIBIL kharab hota hai."},
            {"role": "agent", "text": "Full payment is the best option for your credit score. Amount share karti hun."},
            {"role": "borrower", "text": "Haan please. Complete closure karo and receipt bhejo."},
        ],
        "text": "Haan please. Complete closure karo and receipt bhejo.",
        "spec_state": "settlement_explained", "label": "wants_closure", "language": "hinglish",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good morning. Priya from Riverline Financial Services. Account ke baare mein baat karni thi."},
            {"role": "borrower", "text": "Good morning. Haan, pending hai pata hai. I've arranged funds."},
            {"role": "agent", "text": "Perfect. Kaise resolve karna chahenge — settlement ya full closure?"},
            {"role": "borrower", "text": "Full closure. I don't want any settlement mark on my record."},
            {"role": "agent", "text": "Absolutely right. Full closure means clean exit. Let me confirm the total."},
            {"role": "borrower", "text": "Please do. Account band karna hai with full payment."},
        ],
        "text": "Please do. Account band karna hai with full payment.",
        "spec_state": "intent_asked", "label": "wants_closure", "language": "hinglish",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi there. Priya from Riverline. Aapke account ke regarding call kar rahi hun."},
            {"role": "borrower", "text": "Hi. Finally decided to clear this. Bas bata do kitna dena hai."},
            {"role": "agent", "text": "I appreciate that. Settlement offer bhi hai if you'd like a reduced amount."},
            {"role": "borrower", "text": "No no, full amount hi dena hai. Mujhe clean closure chahiye."},
            {"role": "agent", "text": "Understood. Full and final payment close everything permanently."},
            {"role": "borrower", "text": "Haan. Send me the total. I'll transfer today and want the NOC."},
        ],
        "text": "Haan. Send me the total. I'll transfer today and want the NOC.",
        "spec_state": "amount_sent", "label": "wants_closure", "language": "hinglish",
    },

    # --- wants_closure / romanized_hindi ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Namaste. Main Priya bol rahi hun Riverline Financial Services se."},
            {"role": "borrower", "text": "Namaste. Haan, mujhe pata hai pending hai."},
            {"role": "agent", "text": "Aap kaise resolve karna chahenge? Settlement ya pura payment?"},
            {"role": "borrower", "text": "Pura payment karunga. Koi settlement nahi chahiye."},
            {"role": "agent", "text": "Theek hai. Pura payment se aapka account saaf ho jayega."},
            {"role": "borrower", "text": "Haan. Total amount batao. Loan khatam karna hai."},
        ],
        "text": "Haan. Total amount batao. Loan khatam karna hai.",
        "spec_state": "intent_asked", "label": "wants_closure", "language": "romanized_hindi",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Namaste ji. Priya yahan se Riverline Financial Services."},
            {"role": "borrower", "text": "Namaste. Main ready hun payment ke liye."},
            {"role": "agent", "text": "Bahut achhi baat. Pura pay karna chahenge ya settlement lena chahenge?"},
            {"role": "borrower", "text": "Pura pay karunga. Mujhe discount ya settlement nahi chahiye."},
            {"role": "agent", "text": "Samajh gayi. Pura payment se account band ho jayega permanently."},
            {"role": "borrower", "text": "Haan. Account band karna hai. Final amount bhejo."},
        ],
        "text": "Haan. Account band karna hai. Final amount bhejo.",
        "spec_state": "amount_sent", "label": "wants_closure", "language": "romanized_hindi",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Namaste. Priya hun Riverline se. Aapke account ke baare mein call hai."},
            {"role": "borrower", "text": "Haan bolo. Main janta hun pending hai kuch."},
            {"role": "agent", "text": "Ji. Aapke account mein overdue hai. Settlement ya pura clear karna chahenge?"},
            {"role": "borrower", "text": "Pura clear karunga. Mujhe puri closure chahiye."},
            {"role": "agent", "text": "Bahut badhiya. Pura payment ke baad aapko closure certificate milega."},
            {"role": "borrower", "text": "Theek hai. NOC chahiye mujhe. Pura paisa de dunga."},
        ],
        "text": "Theek hai. NOC chahiye mujhe. Pura paisa de dunga.",
        "spec_state": "settlement_explained", "label": "wants_closure", "language": "romanized_hindi",
    },

    # --- refuses / english (only 36 in production) ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, this is Priya from Riverline Financial Services calling about your account."},
            {"role": "borrower", "text": "I know who you are. You call every week."},
            {"role": "agent", "text": "I understand it can be frustrating. We're trying to find a solution that works for you."},
            {"role": "borrower", "text": "There's no solution. I'm not paying."},
            {"role": "agent", "text": "I hear you. But non-payment can affect your credit score. Would you like to discuss options?"},
            {"role": "borrower", "text": "I don't care about options. Stop calling me. My answer is no."},
        ],
        "text": "I don't care about options. Stop calling me. My answer is no.",
        "spec_state": "intent_asked", "label": "refuses", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good morning. I'm Priya from Riverline Financial Services regarding your pending account."},
            {"role": "borrower", "text": "Morning. What do you want now?"},
            {"role": "agent", "text": "Your account still has an outstanding balance. We'd love to help you resolve it."},
            {"role": "borrower", "text": "I've told you before. I refuse to pay this amount."},
            {"role": "agent", "text": "Is there a specific reason? We might be able to work something out."},
            {"role": "borrower", "text": "No reason needed. I said I won't pay, and that's final."},
        ],
        "text": "No reason needed. I said I won't pay, and that's final.",
        "spec_state": "intent_asked", "label": "refuses", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello, Priya from Riverline Financial Services. I'm calling about your overdue account."},
            {"role": "borrower", "text": "Yes, I got your messages."},
            {"role": "agent", "text": "We'd like to discuss resolution options. We have settlement and full payment paths."},
            {"role": "borrower", "text": "Neither. I'm not giving you any money."},
            {"role": "agent", "text": "I understand your frustration. Even a small payment plan could help your situation."},
            {"role": "borrower", "text": "Not interested. Don't call me again about this."},
        ],
        "text": "Not interested. Don't call me again about this.",
        "spec_state": "settlement_explained", "label": "refuses", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi. Priya here from Riverline Financial Services. Quick call about your account."},
            {"role": "borrower", "text": "I already told the last person who called."},
            {"role": "agent", "text": "I apologize if there's been repeated outreach. Could you tell me what you discussed?"},
            {"role": "borrower", "text": "I said I'm not paying. That hasn't changed."},
            {"role": "agent", "text": "I understand. Would it help if we looked at a smaller settlement amount?"},
            {"role": "borrower", "text": "No settlement, no payment, nothing. Remove my number from your list."},
        ],
        "text": "No settlement, no payment, nothing. Remove my number from your list.",
        "spec_state": "settlement_explained", "label": "refuses", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello, this is Priya from Riverline Financial Services."},
            {"role": "borrower", "text": "How many times are you going to call?"},
            {"role": "agent", "text": "I apologize for the inconvenience. I'm reaching out because there's still an outstanding balance on your account."},
            {"role": "borrower", "text": "I know there's a balance. And I'm telling you clearly — I will not pay."},
            {"role": "agent", "text": "I understand this is difficult. We do have flexible options if your situation changes."},
            {"role": "borrower", "text": "My situation won't change. I refuse to pay this. Please stop contacting me."},
        ],
        "text": "My situation won't change. I refuse to pay this. Please stop contacting me.",
        "spec_state": "intent_asked", "label": "refuses", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good afternoon. I'm calling from Riverline Financial Services about a pending matter."},
            {"role": "borrower", "text": "What pending matter?"},
            {"role": "agent", "text": "Your account has an overdue balance. We'd like to help you find a way to resolve it."},
            {"role": "borrower", "text": "There's nothing to resolve. I'm not paying a single penny."},
            {"role": "agent", "text": "Is there a financial difficulty we should know about? We have hardship programs."},
            {"role": "borrower", "text": "It's not about difficulty. I simply refuse to pay. End of discussion."},
        ],
        "text": "It's not about difficulty. I simply refuse to pay. End of discussion.",
        "spec_state": "intent_asked", "label": "refuses", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi there. This is Priya from Riverline Financial Services regarding your account ending in 4C2A."},
            {"role": "borrower", "text": "I recognize the number. What now?"},
            {"role": "agent", "text": "We still have an outstanding balance on your account. I wanted to see if we could work on a resolution."},
            {"role": "borrower", "text": "No resolution needed. I told you last time — no payment from me."},
            {"role": "agent", "text": "I understand. Continued non-payment may result in further escalation though."},
            {"role": "borrower", "text": "Escalate all you want. I'm not giving you money. Period."},
        ],
        "text": "Escalate all you want. I'm not giving you money. Period.",
        "spec_state": "intent_asked", "label": "refuses", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello. Priya from Riverline Financial Services. We need to discuss your outstanding account."},
            {"role": "borrower", "text": "There's nothing to discuss."},
            {"role": "agent", "text": "I understand your position, but the balance is significant. Even a partial payment would help."},
            {"role": "borrower", "text": "I said no. Not partial, not full, not anything."},
            {"role": "agent", "text": "Would you at least like to hear about the settlement option? It's significantly reduced."},
            {"role": "borrower", "text": "No means no. Don't call this number anymore."},
        ],
        "text": "No means no. Don't call this number anymore.",
        "spec_state": "settlement_explained", "label": "refuses", "language": "english",
    },

    # --- refuses / hinglish ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, Priya from Riverline Financial Services. Aapke account ke baare mein baat karni thi."},
            {"role": "borrower", "text": "Kitni baar phone karoge? I've said my answer already."},
            {"role": "agent", "text": "I apologize for the repeated calls. But there's a pending balance we need to discuss."},
            {"role": "borrower", "text": "Mujhe kuch discuss nahi karna. I won't pay anything."},
            {"role": "agent", "text": "We have flexible options. Settlement amount bhi bahut reduced hai."},
            {"role": "borrower", "text": "No settlement, no payment. Mere ko phone mat karo ab."},
        ],
        "text": "No settlement, no payment. Mere ko phone mat karo ab.",
        "spec_state": "settlement_explained", "label": "refuses", "language": "hinglish",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello, Priya from Riverline. Aapke account mein pending hai."},
            {"role": "borrower", "text": "I know. Aur main clearly bol raha hun — nahi dunga."},
            {"role": "agent", "text": "I understand. But non-payment se aapka credit score affect hoga."},
            {"role": "borrower", "text": "Credit score se mujhe koi farak nahi padta."},
            {"role": "agent", "text": "Kya koi aur option hai jo aapke liye kaam karega?"},
            {"role": "borrower", "text": "Koi option nahi chahiye. Stop calling. Paisa nahi milega."},
        ],
        "text": "Koi option nahi chahiye. Stop calling. Paisa nahi milega.",
        "spec_state": "intent_asked", "label": "refuses", "language": "hinglish",
    },

    # --- disputes / english (additional) ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, Priya from Riverline Financial Services. Calling about your account."},
            {"role": "borrower", "text": "What account? I don't have any account with you."},
            {"role": "agent", "text": "We show an account ending in 2F8A under your name. Can you verify your registered phone number?"},
            {"role": "borrower", "text": "That's not my account. You have the wrong person entirely."},
            {"role": "agent", "text": "I understand. Let me double-check the details to make sure there's no mistake."},
            {"role": "borrower", "text": "Please do check. I have no loan with Riverline and I dispute this completely."},
        ],
        "text": "Please do check. I have no loan with Riverline and I dispute this completely.",
        "spec_state": "verification", "label": "disputes", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello. I'm calling from Riverline Financial Services about a pending balance on your account."},
            {"role": "borrower", "text": "I already paid this off three months ago."},
            {"role": "agent", "text": "I see. Our records still show a balance. Do you have the payment confirmation?"},
            {"role": "borrower", "text": "Yes, I have the receipt. Your system clearly hasn't updated."},
            {"role": "agent", "text": "If you can share the payment reference, we can verify and update our records."},
            {"role": "borrower", "text": "I'll send it. But this is incorrect — I've already cleared this debt."},
        ],
        "text": "I'll send it. But this is incorrect — I've already cleared this debt.",
        "spec_state": "intent_asked", "label": "disputes", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good afternoon. Priya from Riverline Financial Services regarding your account."},
            {"role": "borrower", "text": "The amount you're showing is wrong."},
            {"role": "agent", "text": "Can you tell me more? What amount were you expecting?"},
            {"role": "borrower", "text": "I made a partial payment of 50,000 last month. Your records don't show it."},
            {"role": "agent", "text": "Let me check our payment records. Do you have the transaction reference?"},
            {"role": "borrower", "text": "I'll dig it up. But your outstanding figure is definitely incorrect."},
        ],
        "text": "I'll dig it up. But your outstanding figure is definitely incorrect.",
        "spec_state": "intent_asked", "label": "disputes", "language": "english",
    },

    # --- hardship / english (additional) ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, Priya from Riverline Financial Services. I'm calling about your outstanding account."},
            {"role": "borrower", "text": "Hi. I want to pay, but my situation has changed a lot."},
            {"role": "agent", "text": "I'm sorry to hear that. Can you tell me what's going on?"},
            {"role": "borrower", "text": "I got laid off two months ago. I've been looking for work but nothing yet."},
            {"role": "agent", "text": "I understand that must be very stressful. We have provisions for situations like this."},
            {"role": "borrower", "text": "I genuinely cannot pay right now. I have no income at all."},
        ],
        "text": "I genuinely cannot pay right now. I have no income at all.",
        "spec_state": "intent_asked", "label": "hardship", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good morning. Priya from Riverline Financial Services about your pending balance."},
            {"role": "borrower", "text": "Morning. Yes, I know about it. Things have been rough."},
            {"role": "agent", "text": "I'm here to help. What's been going on?"},
            {"role": "borrower", "text": "My wife was hospitalized last month. Medical bills wiped us out completely."},
            {"role": "agent", "text": "That sounds incredibly difficult. I'm sorry you're going through this."},
            {"role": "borrower", "text": "We're barely managing daily expenses. There's nothing left for any loan payment."},
        ],
        "text": "We're barely managing daily expenses. There's nothing left for any loan payment.",
        "spec_state": "intent_asked", "label": "hardship", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello. Priya from Riverline Financial Services. I'm following up on your account."},
            {"role": "borrower", "text": "Look, I want to be honest with you about my situation."},
            {"role": "agent", "text": "Of course. Please go ahead, I'm listening."},
            {"role": "borrower", "text": "My business shut down during the slowdown. I have zero revenue now."},
            {"role": "agent", "text": "That's a very tough situation. We want to work with you, not against you."},
            {"role": "borrower", "text": "I appreciate that, but I truly cannot make any payment. Business band ho gaya hai completely."},
        ],
        "text": "I appreciate that, but I truly cannot make any payment. Business band ho gaya hai completely.",
        "spec_state": "settlement_explained", "label": "hardship", "language": "english",
    },

    # --- asks_time / english (additional to ensure English coverage) ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, Priya from Riverline Financial Services. Calling about your account."},
            {"role": "borrower", "text": "Hi. Yes, I've been meaning to address this."},
            {"role": "agent", "text": "Glad to hear it. Your account has an overdue balance. How would you like to handle it?"},
            {"role": "borrower", "text": "I want to pay, but I need a bit more time."},
            {"role": "agent", "text": "I understand. Can you give me a rough timeline?"},
            {"role": "borrower", "text": "My salary comes next week Friday. Can I pay then?"},
        ],
        "text": "My salary comes next week Friday. Can I pay then?",
        "spec_state": "intent_asked", "label": "asks_time", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello. Priya from Riverline Financial Services about your pending account."},
            {"role": "borrower", "text": "Yes, I know about it. I'm working on arranging the funds."},
            {"role": "agent", "text": "That's positive. Do you have a date in mind for the payment?"},
            {"role": "borrower", "text": "Not exactly. I'm waiting on a client payment."},
            {"role": "agent", "text": "I see. Any idea when that might come through?"},
            {"role": "borrower", "text": "Give me two weeks. I should have everything sorted by then."},
        ],
        "text": "Give me two weeks. I should have everything sorted by then.",
        "spec_state": "date_amount_asked", "label": "asks_time", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Good afternoon. Priya calling from Riverline Financial Services."},
            {"role": "borrower", "text": "Hi Priya. I was actually going to call you."},
            {"role": "agent", "text": "Oh great. What did you want to discuss?"},
            {"role": "borrower", "text": "I can definitely pay, just not right now. Things are tight this month."},
            {"role": "agent", "text": "I understand. When do you think would be realistic?"},
            {"role": "borrower", "text": "End of next month. That's when I'll have enough to cover it."},
        ],
        "text": "End of next month. That's when I'll have enough to cover it.",
        "spec_state": "intent_asked", "label": "asks_time", "language": "english",
    },

    # --- wants_settlement / additional diverse examples ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi, Priya here from Riverline Financial Services about your account."},
            {"role": "borrower", "text": "Hi. I've been thinking about this and I want to negotiate."},
            {"role": "agent", "text": "Of course. We're open to finding a solution. What do you have in mind?"},
            {"role": "borrower", "text": "The full amount is too much for me. Is there a way to pay less and close it?"},
            {"role": "agent", "text": "Yes, we have a settlement option where you can pay a reduced amount. Want me to check?"},
            {"role": "borrower", "text": "Please do. I want the lowest settlement amount possible."},
        ],
        "text": "Please do. I want the lowest settlement amount possible.",
        "spec_state": "settlement_explained", "label": "wants_settlement", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Namaste. Main Priya bol rahi hun Riverline Financial Services se."},
            {"role": "borrower", "text": "Namaste. Haan, mujhe call ki umeed thi."},
            {"role": "agent", "text": "Aapke account mein pending hai. Kaise resolve karna chahenge?"},
            {"role": "borrower", "text": "Pura to nahi de paunga. Kuch kam ho sakta hai?"},
            {"role": "agent", "text": "Haan, settlement option hai jismein kam amount mein close ho jayega."},
            {"role": "borrower", "text": "Settlement kara do. Kam se kam kitna lagega?"},
        ],
        "text": "Settlement kara do. Kam se kam kitna lagega?",
        "spec_state": "settlement_explained", "label": "wants_settlement", "language": "romanized_hindi",
    },

    # --- unclear / additional ---
    {
        "conversation_window": [
            {"role": "agent", "text": "Hello. Priya from Riverline Financial Services. I'm calling about your account."},
            {"role": "borrower", "text": "OK."},
            {"role": "agent", "text": "Could you confirm your registered phone number for verification?"},
            {"role": "borrower", "text": "What is this about exactly?"},
            {"role": "agent", "text": "It's regarding an outstanding balance on your account. We'd like to help you resolve it."},
            {"role": "borrower", "text": "Let me think about it. I'll call you back."},
        ],
        "text": "Let me think about it. I'll call you back.",
        "spec_state": "intent_asked", "label": "unclear", "language": "english",
    },
    {
        "conversation_window": [
            {"role": "agent", "text": "Hi there. Priya from Riverline Financial Services."},
            {"role": "borrower", "text": "Hi. Who gave you this number?"},
            {"role": "agent", "text": "This is the number registered on your account with us. Can I verify your identity?"},
            {"role": "borrower", "text": "I need to check with my family first."},
            {"role": "agent", "text": "Of course, take your time. Would you like me to explain the options while you're here?"},
            {"role": "borrower", "text": "Not now. Send me the details on WhatsApp and I'll look at it."},
        ],
        "text": "Not now. Send me the details on WhatsApp and I'll look at it.",
        "spec_state": "verification", "label": "unclear", "language": "english",
    },
]


def build_seed_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, seed in enumerate(HAND_CRAFTED_SEEDS, 1):
        row = {
            "id": f"intent-seed-{i:04d}",
            "conversation_window": seed["conversation_window"],
            "text": seed["text"],
            "spec_state": seed["spec_state"],
            "label": seed["label"],
            "language": seed["language"],
            "source": "hand_crafted_seed",
            "split": "train",
        }
        rows.append(row)
    return rows


def assign_stable_ids(rows: list[dict[str, Any]]) -> None:
    seed_idx = 0
    prod_idx = 0
    for row in rows:
        source = row.get("source", "")
        if "production_log" in source:
            prod_idx += 1
            row["id"] = f"intent-prod-{prod_idx:06d}"
        else:
            seed_idx += 1
            row["id"] = f"intent-seed-{seed_idx:04d}"


def print_stats(rows: list[dict[str, Any]]) -> None:
    print(f"\nTotal rows: {len(rows)}")
    print("\n--- Label distribution ---")
    label_counts = Counter(r["label"] for r in rows)
    for label in LABELS:
        print(f"  {label}: {label_counts.get(label, 0)}")
    print("\n--- Source distribution ---")
    source_counts = Counter(r.get("source", "unknown") for r in rows)
    for src, cnt in sorted(source_counts.items(), key=lambda x: -x[1]):
        print(f"  {src}: {cnt}")
    print("\n--- Language distribution ---")
    lang_counts = Counter(r.get("language", "unknown") for r in rows)
    for lang, cnt in sorted(lang_counts.items(), key=lambda x: -x[1]):
        print(f"  {lang}: {cnt}")
    window_sizes = Counter(len(r.get("conversation_window", [])) for r in rows)
    print("\n--- Window size distribution ---")
    for size, cnt in sorted(window_sizes.items()):
        print(f"  {size} messages: {cnt}")
    print("\n--- Label x Language ---")
    ll = Counter((r["label"], r.get("language", "?")) for r in rows)
    for (label, lang), cnt in sorted(ll.items()):
        print(f"  {label:20s} x {lang:15s}: {cnt}")


def main() -> int:
    rng = random.Random(42)

    print("Loading production logs...", flush=True)
    conversations = load_jsonl(PRODUCTION_LOGS)
    print(f"  {len(conversations)} conversations loaded")

    print("\nStep 1: Building production rows with deduped conversation windows...")
    production_rows = build_production_rows(conversations)
    print(f"  {len(production_rows)} production rows built")

    print("\nStep 2: Adding hand-crafted seed examples for gaps...")
    seed_rows = build_seed_rows()
    print(f"  {len(seed_rows)} hand-crafted seed rows added")

    all_rows = seed_rows + production_rows
    assign_stable_ids(all_rows)
    rng.shuffle(all_rows)

    print_stats(all_rows)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nDataset written to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
