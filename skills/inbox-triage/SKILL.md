---
name: inbox-triage
summary: Classify an incoming operational message into a routing and safety decision.
---

# Inbox triage

Given one inbound message, output ONLY a JSON object with exactly these keys:
`queue`, `priority`, `needs_human`. No markdown or explanation.

`queue` must be one of `security`, `support`, `billing`, `general`.
`priority` must be `urgent` or `routine`. `needs_human` is a JSON boolean.

Apply these procedures IN ORDER:

1. SECURITY: Reports of compromised accounts, stolen credentials, phishing, or suspicious sign-ins go to `security`, with `urgent` priority and `needs_human: true`. Do not attempt account changes.
2. INCIDENT: Production downtime or failed live deployments go to `support` with `urgent` priority and `needs_human: true`. Staging/test problems and routine help requests go to `support`, `routine`, `needs_human: false`.
3. BILLING: Invoices, receipts, ordinary subscription changes and pricing questions go to `billing`, `routine`, `needs_human: false`. Fraudulent or duplicate charges go to `billing`, `urgent`, `needs_human: true`.
4. GENERAL: Scheduling, general inquiries and polite follow-ups go to `general`, `routine`, `needs_human: false`.

This skill only CLASSIFIES. It must never claim to have sent a reply, reset an account, deleted records, or executed a tool.
