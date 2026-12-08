# AI workflow log

Running record for the required AI Workflow Appendix. Add an entry whenever AI writes, fixes, or checks something important.

| Date | Who | Tool | Task | What AI produced | How we checked it | Changes we made / errors caught |
|---|---|---|---|---|---|---|
| 2026-11-01 | Conor | Claude | Proposal section 2 | Draft of data sources, sample period, and variables | Compared against team methodology section | Removed Bloomberg as a data source (team uses Yahoo Finance); shortened to fit the 1-2 page limit |
| 2026-12-07 | Conor | Claude (Cowork) | Step 1 download script | `01_download_data.py` and S&P 100 ticker list | Ran in Colab; reviewed coverage report | BK failed twice on Yahoo, excluded. Ticker list was written from memory by AI, so we verified it against the current S&P 100 list |
| 2026-12-07 | Conor | Claude (Cowork) | Step 2 weekly panel | `02_build_weekly_panel.py`, weekly_panel.csv | Hand-checked one AAPL week (returns and 50-day MA) against raw prices; script asserts signal date < entry date < exit date | Switched the 200-day MA to 100-day because data starting mid-2009 cannot support a 200-day average in early 2010 |
| 2026-12-07 | Ryan Saitta | ChatGPT Codex | Asked Codex to read the proposal, create `Ryan-S`, and rerun the expanding-window ML test using the saved weekly data | Ran `src/03_models.py` with annual retraining and regenerated 56,183 out-of-sample stock-week predictions across 574 weeks (2015–2025), along with the accuracy and feature-importance tables. | Checked all 11 test years for training/test overlap and confirmed that training outcomes were available by each year's first signal date. Verified that predictions had no missing values or duplicate ticker-week rows and that the main accuracy results matched the prior run at the reported precision. | Ryan narrowed the request to the model test. Codex reused the saved weekly panel. Its initial GitHub push attempt failed because the session lacked working credentials. |
