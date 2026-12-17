# Coding standards

## Readability and design

- Prefer descriptive names when a value would otherwise require looking elsewhere. Give crucible and pot positions distinct names instead of unpacking several single-letter variables at once.
- Break up assignments and expressions when it makes data flow easier to follow. Keep straightforward swaps and familiar Python idioms where their meaning is clear.
- Prefer simple implementations. Extract functions around clear responsibilities. Introduce abstractions and options for a present need.
- Keep imports at module scope. Use a local import only when technically necessary and explain why.
- Annotate and document public inputs, outputs, errors, and mutation. Preserve callers unless a change explicitly requires a contract change.
- Use domain terms consistently. Distinguish candidate evaluations, accepted moves, the best scored result, and the final accepted state.

## Test-driven development

- For a feature or bug fix, begin with one public behaviour and a focused failing test. Confirm the test fails for the intended reason, implement that behaviour, and refactor while tests pass. Repeat in small slices.
- Use proportionate verification for documentation, formatting, and mechanical changes.
- Test observable behaviour and domain invariants through public interfaces. Mock external boundaries where useful. Avoid tests that merely mirror internal implementation.
- Derive expected values from a specification, hand calculation, or independent reference. Check boundary values and cases on both sides of a threshold.

## Numerical work and reproducibility

- State units, percentage scales, thresholds, tolerance, rounding, and tie-breaking. Explain relevant assumptions where they affect results.
- Compare performance changes against a simple reference implementation and benchmark a representative workload.
- Record the input data, seed, budget, environment, and revision for experiments.

## Documentation and review

- Keep documentation and runnable examples aligned with behaviour. Run affected examples and the strict documentation build.
- Explain why in comments when the reason is not clear from the code. Record any necessary shortcut, its limit, and when to revisit it.
- Keep changes focused and reviewable. Describe the behaviour, validation, and relevant limitations.

The [development guide](docs/development.md) lists setup and verification commands. Ruff configuration and its version are defined by `pyproject.toml` and `poetry.lock`.
