# VELOX

A simulator for traders doing a prop-firm challenge or running a funded account: it replays and resamples the trader's own trade history through a firm's rules and reports probabilities, not advice.

## Rule sets

**Rule set**:
One firm product's rules at one account size: its **Evaluation** phases, its optional **Funded stage**, and the trading-day calendar they use.
_Avoid_: Ruleset config, challenge config

**Preset**:
A **Rule set** shipped with VELOX (or written by a user) as a dated, sourced YAML file.
_Avoid_: Template, profile

**Evaluation**:
The ordered **Phases** a trader must pass before being funded. It can be empty.
_Avoid_: Challenge (when it means only the evaluation part), assessment

**Phase**:
One step of the **Evaluation**, with its own **Floors**, pass conditions and optional time limit in trading days.
_Avoid_: Step, stage (when it means one phase)

**Funded stage**:
The account a trader holds after passing the **Evaluation**, with its own **Floors** and **Payout policy**.
_Avoid_: Live account, XFA (Topstep's own name), master account

**Instant funding**:
A **Rule set** with an empty **Evaluation**: the trader is in the **Funded stage** from day 1, so the pass probability is 100%.
_Avoid_: Direct funding, no-challenge account

**Floor**:
A balance or equity level the account must not reach. Breaching it fails the **Phase**, breaches the **Funded stage**, or halts trading for the day.
_Avoid_: Drawdown limit (when meaning the level), stop-out

## Payouts

**Payout policy**:
When a trader in the **Funded stage** may withdraw, and how much: the profit split, a list of **Payout conditions**, and an optional limit on the number of payouts.
_Avoid_: Withdrawal rules, reward rules

**Payout condition**:
One rule of a **Payout policy** that either blocks a payout until it holds or limits its size. Failing one never breaches the account.
_Avoid_: Payout rule, eligibility check

**Profit buffer**:
Profit above the stage start that must be reached before any payout and that always stays in the account.
_Avoid_: Cushion, reserve

**Payout consistency**:
The **Payout condition** that the best single day is at most a set share of the profit, either over the account's life or since the last payout.
_Avoid_: Consistency rule (ambiguous with the **Phase** pass condition of the same shape)

**Lifetime profit**:
Profit over the account's life, counting payouts already withdrawn as profit made.
_Avoid_: Total profit (ambiguous: it can exclude withdrawals)

**Retired account**:
A **Funded stage** that ended intact because it took the last payout its **Payout policy** allows.
_Avoid_: Closed account, graduated account

## Simulation

**Stage lifecycle**:
The fixed order in which a simulated account moves: **Phase** to next **Phase**, then the **Funded stage**, then the end, through pass, fail, timeout, breach, survive or retire.
_Avoid_: State machine (when talking to users), flow

**Funded start state**:
Where a trader's existing funded account stands today (balance, peaks, payout progress), used to simulate only what comes next.
_Avoid_: Resume file, account snapshot

**Funded outlook**:
For a run that starts funded: the chance of reaching the next payout, of breaching before it, the time to that payout, breaches by rule, and the largest **Size multiplier** whose breach-before-payout risk stays under a level.
_Avoid_: Funded report, payout forecast

**Breach before payout**:
A funded account hitting a fail **Floor** before it takes a payout in the simulated horizon.
_Avoid_: Early breach, bust

**Lane**:
One simulated account path at one position size.
_Avoid_: Path (when it means a path at one size), run, simulation

**Size multiplier**:
The factor by which every trade in the history is scaled; 1 is the trader's current size.
_Avoid_: k, leverage, risk factor
