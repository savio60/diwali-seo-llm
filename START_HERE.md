# Start here (Windows)

1. Extract this zip to `C:\projects` so you have `C:\projects\diwali-seo\` with `setup.bat` inside it.
2. Double-click **setup.bat** (one time, 5-15 minutes).
3. Double-click **run_demo.bat**: the forecast dashboard opens in your browser. If it does, everything works.
4. For the LLM features (keyword labelling, page rewrites), set your API key once, then restart VS Code:
   `setx ANTHROPIC_API_KEY "sk-ant-your-key"`
5. Full instructions for every project and command: README.md

| What | Command (in VS Code terminal, after `.venv\Scripts\Activate.ps1`) |
|---|---|
| Audit sale pages | edit `competitors.txt`, then `run_audit.bat` |
| Optimise one page (LLM) | `python page_optimizer.py --url <url> --keyword "diwali sale" --brand "Brand"` |
| Collect keywords | `python keyword_map.py collect --seeds seeds.txt --out data/keywords.csv` |
| Build topical map (LLM) | `python keyword_map.py map --in data/keywords.csv --out-dir output --viz` |
| Forecast on real Trends data | put Trends CSVs in `data\trends_csv\`, then `python forecaster.py import-csv` and `python forecaster.py all` |
