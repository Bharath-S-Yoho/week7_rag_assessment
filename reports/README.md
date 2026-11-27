The assessment console output is saved in `assessment_run.txt`. `golden_results.json` contains one record per golden question. Run `python src/assessment.py` to regenerate both.
The offline score is a lightweight support-check proxy, not a RAGAS score. Use `python src/run_ragas.py` with configured model credentials to obtain the four requested RAGAS metrics.
