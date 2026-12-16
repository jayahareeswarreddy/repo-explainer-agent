# Retrieval benchmark

Mode: **keyword-only (BM25; no embedding key)** · 24 questions · 3 repos pinned to commits · 5.8s

| Pipeline | hit@1 | hit@4 | MRR |
|---|---|---|---|
| v1-style (60-line windows, top-4) | 12% | 54% | 0.27 |
| v2 evidence pipeline | 83% | 96% | 0.89 |

| Repo | Question | v1 hit@4 | v2 hit@4 | v2 first source |
|---|---|---|---|---|
| flask | How does Flask.make_response convert view return values into a response? | ✓ | ✓ | `src/flask/app.py` |
| flask | Where is url_for implemented? | ✗ | ✓ | `src/flask/app.py` |
| flask | Where is the request context pushed and popped? | ✓ | ✓ | `src/flask/ctx.py` |
| flask | How are blueprints registered on the application? | ✓ | ✓ | `src/flask/sansio/blueprints.py` |
| flask | How is the session cookie signed and loaded? | ✓ | ✓ | `src/flask/sessions.py` |
| flask | Where is the default JSON provider that serializes responses? | ✓ | ✓ | `src/flask/json/provider.py` |
| flask | How does the flask command line find and load the app? | ✗ | ✓ | `src/flask/app.py` |
| flask | How are configuration values loaded from a Python file or environment variables? | ✓ | ✓ | `src/flask/config.py` |
| flask | How are Jinja templates rendered with the context? | ✓ | ✓ | `docs/tutorial/templates.rst` |
| flask | What does the test client do when sending a request? | ✗ | ✗ | `CHANGES.rst` |
| flask | How do class-based views dispatch to methods like get and post? | ✓ | ✓ | `src/flask/views.py` |
| flask | Which signals are sent during request handling? | ✗ | ✓ | `src/flask/signals.py` |
| click | Where is the command decorator defined? | ✗ | ✓ | `src/click/decorators.py` |
| click | How does click prompt the user for input and confirmation? | ✓ | ✓ | `src/click/termui.py` |
| click | How is shell completion implemented for bash and zsh? | ✓ | ✓ | `examples/completion/completion.py` |
| click | How are parameter types like IntRange and Choice converted and validated? | ✗ | ✓ | `src/click/types.py` |
| click | How is help text formatted and wrapped? | ✗ | ✓ | `src/click/formatting.py` |
| click | What happens when a Group invokes a subcommand? | ✗ | ✓ | `src/click/core.py` |
| click | How does CliRunner capture output in tests? | ✗ | ✓ | `src/click/testing.py` |
| click | What exception is raised for a bad parameter and how is it shown? | ✓ | ✓ | `src/click/exceptions.py` |
| express | How does res.send set the Content-Type and ETag? | ✗ | ✓ | `lib/response.js` |
| express | How does req.accepts do content negotiation? | ✗ | ✓ | `lib/request.js` |
| express | How is a view template looked up and rendered? | ✓ | ✓ | `lib/view.js` |
| express | Where is app.listen defined? | ✓ | ✓ | `lib/application.js` |
