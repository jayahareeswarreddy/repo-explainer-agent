"""
Repo Explainer: entry point.

The implementation lives in the `repo_explainer` package. This module stays so
existing deployments (`uvicorn app:app`, render.yaml) keep working unchanged.
"""

import os

from repo_explainer.api import create_app

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8050)))
