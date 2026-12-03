# Security policy

## Reporting a vulnerability

Please report it privately, not in a public issue: open a
[security advisory](https://github.com/neuro-kitchen/kitchen-math/security/advisories/new) on this
repository (once private vulnerability reporting is available for it), or contact the
maintainer, jesusdpa1, through GitHub. Include what is affected (which module or backend), the version or
commit, and how to reproduce it.

You will get an answer within a week. Fixes are described in the advisory and the
[CHANGELOG](CHANGELOG.md).

## Supported versions

kitchen-math is in early development (0.0.x) and not released: only the latest commit on `main`
receives fixes.

## Scope

Of particular interest: the code that picks a backend and a device from environment variables
(`<PREFIX>_BACKEND`), and the compiled kernels and autotune decisions kept on disk
(`<PREFIX>_CACHE_DIR`).
