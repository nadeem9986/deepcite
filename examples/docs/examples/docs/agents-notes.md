# Agent notes

A judge step that scores a draft and sends it back for another round catches unsupported claims, but the score is noisy and should be treated as a rough signal.

Pages read by an agent are untrusted data. A page can contain text that tries to give the agent orders, so page text must never be treated as instructions.
