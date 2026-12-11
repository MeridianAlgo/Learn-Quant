# Security Policy

Learn-Quant is teaching material: runnable scripts, tests and a static
documentation site. It does not run a service or store user data. Security
issues are still possible, for example in the GitHub Actions workflows, in a
lesson that handles API keys or network data, or in a pinned dependency.

## Supported versions

Only the latest release on the `main` branch receives fixes.

| Version | Supported |
|---|---|
| 2.17.x | Yes |
| < 2.17 | No |

## Reporting a vulnerability

Please **do not open a public issue** for a security problem.

Report it privately through
[GitHub private vulnerability reporting](https://github.com/MeridianAlgo/Learn-Quant/security/advisories/new),
or email **meridianalgo@gmail.com** with "Learn-Quant security" in the
subject. Include:

* what the issue is and where it lives (file, workflow, lesson),
* steps to reproduce it,
* what an attacker could do with it.

You can expect an acknowledgement within a week. We will tell you whether the
report is accepted, keep you updated on the fix, and credit you in the
release notes unless you would rather stay anonymous.

## API keys and secrets

Some lessons (market data, news fetching, websockets) can talk to third party
APIs. They read keys from environment variables and never ship with real
keys. If you find a committed secret, report it privately as above.
