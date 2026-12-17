# Coding standards

- Prefer descriptive names over short names when a reader would need to look
  elsewhere to understand what a value represents. In particular, give
  crucible and pot positions distinct names instead of unpacking several
  single-letter variables at once.
- Break up assignments and expressions when it makes the data flow easier to
  follow. Keep straightforward swaps and other familiar Python idioms where
  their meaning is clear.
- Keep imports at module scope unless a local import is technically necessary;
  explain the reason when one is needed.
