# Web — end-user experience

Now: `index.html` is a dependency-free local UI for file/paste input and dry-run plan preview at `http://127.0.0.1:8000` (start via `python -m skill2lora.platform.cli serve`). A selected file is read locally into the text editor. The frontend sends only its contents to the local HTTP preview server.

Next: authoring and editing, human review of examples, progress/cancel, cost estimates, evaluation and artifact handoff. The server is **not authenticated**, so do not deploy it publicly. Use the shared [contract](../../docs/CONTRACTS.md) instead of inventing UI-only state transitions.
