# Safe use

Only run this code and load pickle artifacts after verifying their source. Pickle deserialization can execute arbitrary code. Checksums can detect changed files when compared with an independently trusted copy. They cannot establish trust on their own.

For an unfamiliar distribution, review the source and use the from-source workflow in [RUN_GUIDE.md](RUN_GUIDE.md) in an isolated environment. Use only public or synthetic rows. Never commit identifiable health information, local environment exports, tokens or private paths. Keep private inputs outside the repository.

Report vulnerabilities privately to the maintainer. Exclude patient records and secrets from reports.
