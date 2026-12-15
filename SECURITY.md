# Security & OWASP checklist

Report via GitHub Security Advisories. Chat is plaintext TCP on loopback by default — do not expose without TLS/auth in front.

| OWASP 2021 | Control |
|---|---|
| A04 DoS / resource abuse | Line-length limit (StreamReader `limit=16384`), message cap, username validation + uniqueness, inference offloaded to threads (one slow model call can't stall the room). |
| A03 Injection | JSON-lines protocol only; no shell/eval; ML commands are fixed dispatch (`!translate/!generate/!ner`) with usage errors, never raw command execution. |
| A09 Error leakage | Clients get generic errors ("Sentiment analysis unavailable"); exception details stay in server logs. |
| A05 Misconfiguration | Binds 127.0.0.1 by default; host/port are explicit constructor args for deployment behind your own TLS/auth proxy. |
| A07 AuthN | Username is a display identity, not authentication (documented demo scope) — add token auth before any real deployment. |
| A06 Components | Zero required runtime deps (stdlib); `transformers` optional in `requirements-ml.txt`; Dependabot weekly. |
