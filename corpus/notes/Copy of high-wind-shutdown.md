# High wind shutdown and restart

_Runbook OPS-RB-07. Owner: control room. Reviewed 2025-04-18._

## When the turbine stops itself

- The controller stops a turbine automatically when the 10-minute average wind speed reaches **25 m/s** (cut-out).
- A gust of **34 m/s** or more stops it immediately, whatever the average.

## Restart

1. The controller restarts the turbine on its own once the 10-minute average has stayed **below 20 m/s for 10 minutes**.
2. If a turbine has made **3 automatic high-wind stops within 24 hours**, do not let it restart automatically: a manual restart needs the site lead's approval.
3. Log every manual restart in the shift handover notes.

## Who to call

| Situation | Contact |
|---|---|
| Turbine will not restart after wind drops | On-call technician, extension 4410 |
| Several turbines stopped, grid operator asking | Site lead, extension 4401 |
| Structural concern (noise, visible damage) | Stop the turbine and call the site lead |
