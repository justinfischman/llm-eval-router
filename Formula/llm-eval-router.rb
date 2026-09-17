class LlmEvalRouter < Formula
  desc "Local semantic-routing proxy that spreads prompts across multiple LLM backends, with automatic fallback on rate limits"
  homepage "https://github.com/justinfischman/llm-eval-router"
  url "https://github.com/justinfischman/llm-eval-router.git", branch: "main"
  version "0.1.0"
  license "MIT"

  # `uv` is the only real dependency: it resolves and installs the project's
  # Python dependencies (litellm, semantic-router, fastapi, etc.) as normal
  # prebuilt wheels, exactly the way `uv tool install --editable .` already
  # does for local development. Deliberately NOT using Homebrew's own
  # Python-packaging DSL (resource/go-resource blocks) here: that mechanism
  # requires every transitive dependency to be pinned to an exact source
  # URL + checksum, and falls back to compiling from source (pulling in a
  # Rust toolchain, for `tokenizers`) when a pinned wheel isn't available.
  # Routing everything through `uv` avoids that failure mode entirely.
  depends_on "uv"

  def install
    venv = libexec/"venv"
    # uv can fetch and manage its own Python interpreter, so this doesn't
    # need a separate `depends_on "python@3.12"` — matches the project's
    # pinned .python-version (3.12) without adding another Homebrew dep.
    system "uv", "venv", "--python", "3.12", venv
    system "uv", "pip", "install", "--python", venv/"bin/python", "."

    # Wrap the venv's entry point with Homebrew's standard helper so the
    # installed files stay properly tracked under this formula's prefix —
    # `brew uninstall`/`brew upgrade`/`brew list` all work correctly,
    # unlike shelling out to `uv tool install` directly (which installs
    # into uv's own tool directory, invisible to Homebrew's bookkeeping).
    (bin/"llm-eval-router").write_env_script venv/"bin/llm-eval-router", {}
  end

  test do
    system bin/"llm-eval-router", "--help"
  end
end
