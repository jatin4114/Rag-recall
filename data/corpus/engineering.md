# Engineering Handbook

## Code review

Every change needs approval from at least one reviewer who did not write it. Changes to authentication or billing need two approvals. Reviewers should respond within one working day.

## Releases

Services deploy continuously from the main branch. There is a release freeze from 20 December to 2 January, during which only fixes for SEV1 and SEV2 incidents may ship.

## Rollbacks

If error rates rise after a deployment, roll back first and investigate afterwards. The deploy tool keeps the previous five releases ready to restore.

## Testing

New code requires automated tests, and the main branch must stay green. Flaky tests are quarantined within a day and fixed or deleted within two weeks.
