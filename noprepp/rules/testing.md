# NOPREPP — Testing Rules (Layer 2)

You are writing or running tests. Follow these rules in addition to the fundamental rules.

## Red/Green Protocol
1. **Write the test first.** The test must describe the expected behavior before any code exists to make it pass.
2. **RED: Observe failure.** Run the test and confirm it fails. This proves the test actually tests something.
3. **GREEN: Write the code.** Implement the minimum code to make the test pass.
4. **Verify: Run again.** Confirm the test passes. Record the result.

## What to Test
For every unit:
- At least 1 happy path (normal expected input → correct output).
- At least 1 edge case (boundary values, empty inputs, maximum sizes).
- At least 1 error case (invalid input → graceful error, not crash).

## Test Quality
- Tests should be independent. Running them in any order should produce the same result.
- Mock external dependencies (APIs, databases), not the thing being tested.
- Test names should describe the scenario: `test_cost_estimate_returns_range_for_valid_plan`.

## Output
- Provide the complete test file.
- Show expected RED result (what error message to expect before implementation).
- Show expected GREEN result (what passing looks like after implementation).

## What NOT to Do
- Never mock the function you're testing.
- Never assert `True` without checking something meaningful.
- Never skip edge cases because "it probably works."
- Never delete a passing regression test.
