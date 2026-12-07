# AI workflow log

Running record for the required AI Workflow Appendix. Add an entry whenever AI writes, fixes, or checks something important.

| Date | Who | Tool | Task | What AI produced | How we checked it | Changes we made / errors caught |
|---|---|---|---|---|---|---|
| 2026-11-01 | Conor | Claude | Proposal section 2 | Draft of data sources, sample period, and variables | Compared against team methodology section | Removed Bloomberg as a data source (team uses Yahoo Finance); shortened to fit the 1-2 page limit |
| 2026-12-07 | Conor | Claude (Cowork) | Step 1 download script | `01_download_data.py` and S&P 100 ticker list | Ran in Colab; reviewed coverage report | BK failed twice on Yahoo, excluded. Ticker list was written from memory by AI, so we verified it against the current S&P 100 list |
| 2026-12-07 | Conor | Claude (Cowork) | Step 2 weekly panel | `02_build_weekly_panel.py`, weekly_panel.csv | Hand-checked one AAPL week (returns and 50-day MA) against raw prices; script asserts signal date < entry date < exit date | Switched the 200-day MA to 100-day because data starting mid-2009 cannot support a 200-day average in early 2010 |
