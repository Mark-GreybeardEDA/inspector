---
"@mcpjam/inspector": patch
"@mcpjam/sdk": patch
---

Tool calls work with Gemini's OpenAI-compatible endpoint as a custom provider. A tool call no longer fails with "Type validation failed" when the stream leaves out `tool_calls[].index`, and the next step no longer fails with "Function call is missing a thought_signature", because each tool call's `extra_content` is sent back with it.
