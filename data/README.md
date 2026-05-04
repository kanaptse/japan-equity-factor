# Data

This directory is reserved for raw and processed market data.

Large downloaded datasets should generally stay out of git.

## Sample Split

The project uses a pre-defined split before strategy selection:

| Sample | Period | Purpose |
|---|---|---|
| Development | 2016-01 to 2024-04 | Exploration, factor selection, strategy design |
| Out-of-sample | 2024-05 to 2026-04 | Locked-strategy validation only |

The out-of-sample period should not be used to choose factors, tune portfolio
rules, select windows, or revise transaction cost assumptions.

## Universe Limitation

The current universe uses current Nikkei 225 constituents, not historical
point-in-time index membership. This introduces survivorship bias and should be
treated as a key limitation in any final interpretation.
